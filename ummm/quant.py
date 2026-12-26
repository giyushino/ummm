"""
4-bit weights, so that a larger model fits on a small gpu and one sequence
decodes faster: a step then reads a third of the bytes.

uses the kernels torch ships (tinygemm's), nothing to install. each run of
`group` weights of a row has its own scale and minimum. activations, the cache,
embeddings and the lm head keep the engine's dtype.

for running a model, not for rl: the logprobs are the quantized model's.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchure.models.decode_state import KVSpec

GROUP = 32
_ROWS = 16      # the kernels take a multiple of this many output features


def _fits(linear: nn.Module, group: int) -> bool:
    return type(linear) is nn.Linear and linear.in_features % group == 0


def _targets(model: nn.Module, group: int):
    """(parent, name, linear) of every matrix to quantize."""
    if not all(isinstance(s, KVSpec) for visit in model.decode_plan() for s in visit.values()):
        # moe weights are grouped tensors, and some of kimi's layers read .weight themselves
        raise ValueError("4-bit weights are for dense models (qwen3, llama, olmo) for now")
    for parent in model.blocks.modules():
        for name, child in parent.named_children():
            if _fits(child, group):
                yield parent, name, child


def quantized_bytes(model: nn.Module, dtype: torch.dtype, group: int = GROUP) -> int:
    """what the parameters will take. works on a meta model."""
    inside = {id(linear.weight): linear.weight.numel() for _, _, linear in _targets(model, group)}
    rest = sum(p.numel() for p in model.parameters() if id(p) not in inside)
    return int(sum(inside.values()) * (0.5 + 4 / group)) + rest * dtype.itemsize


def _quantize(w: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(q in 0..15 (n, k), scale, low (n, k / group)): w is about q * scale + low."""
    n, k = w.shape
    w = w.float().view(n, -1, group)
    low, high = w.amin(-1).clamp(max=0), w.amax(-1).clamp(min=0)
    best = torch.full_like(low, float("inf"))
    keep_q, keep_s, keep_l = torch.zeros_like(w, dtype=torch.uint8), torch.ones_like(low), low.clone()
    # clipping the extremes a little often costs less than the coarser grid they force
    for shrink in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        s = ((high - low) * shrink / 15).clamp(min=1e-9)
        at = low * shrink
        q = ((w - at[..., None]) / s[..., None]).round().clamp(0, 15)
        error = (q * s[..., None] + at[..., None] - w).square().sum(-1)
        better = error < best
        best = torch.where(better, error, best)
        keep_q = torch.where(better[..., None], q.to(torch.uint8), keep_q)
        keep_s, keep_l = torch.where(better, s, keep_s), torch.where(better, at, keep_l)
    return keep_q.view(n, k), keep_s, keep_l


class Int4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, device: torch.device, dtype: torch.dtype, group: int = GROUP):
        super().__init__()
        self.in_features, self.out_features, self.group = linear.in_features, linear.out_features, group
        self.cuda_kernel = device.type == "cuda"
        self.kernel_dtype = torch.bfloat16 if self.cuda_kernel else dtype
        w = linear.weight.detach().to(device)
        w = F.pad(w, (0, 0, 0, -len(w) % _ROWS))
        q, scale, low = _quantize(w, group)
        if self.cuda_kernel:
            packed = torch._convert_weight_to_int4pack((q[:, ::2] << 4 | q[:, 1::2]).contiguous(), 2)
        else:
            packed = torch._convert_weight_to_int4pack_for_cpu(q.int(), 1)
        self.register_buffer("packed", packed)
        # the kernels compute (q - 8) * scale + zero
        self.register_buffer("scale_zero", torch.stack([scale, low + 8 * scale], -1)
                             .transpose(0, 1).contiguous().to(self.kernel_dtype))
        self.register_buffer("bias", None if linear.bias is None else
                             linear.bias.detach().to(device, dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.in_features).to(self.kernel_dtype)
        kernel = torch._weight_int4pack_mm if self.cuda_kernel else torch._weight_int4pack_mm_for_cpu
        out = kernel(flat, self.packed, self.group, self.scale_zero)
        out = out[:, : self.out_features].reshape(*x.shape[:-1], self.out_features).to(x.dtype)
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, group={self.group}"


@torch.no_grad()
def _check(linear: nn.Linear, small: Int4Linear, device: torch.device) -> None:
    """the kernels are not a public api of torch: see that they do what this file assumes."""
    w = linear.weight.detach().to(device).float()
    x = torch.randn(4, linear.in_features, device=device, dtype=small.kernel_dtype)
    q, scale, low = _quantize(w, small.group)
    n, g = len(w), small.group
    plain = (q.view(n, -1, g).float() * scale[..., None] + low[..., None]).view(n, -1)
    want = x.float() @ plain.T
    if small.bias is not None:
        want = want + small.bias.float()
    diff, denom = float((small(x).float() - want).norm()), float(want.norm())
    error = 0.0 if diff == 0 else diff / denom if denom else float("inf")
    if not error < 0.03:
        raise RuntimeError(f"torch {torch.__version__}'s 4-bit kernel is not what ummm expects "
                           f"(relative error {error:.2g}): load without quantize, and please report it")


@torch.no_grad()
def quantize_(model: nn.Module, device: torch.device, dtype: torch.dtype, group: int = GROUP) -> int:
    """
    replace the matrices of the layers, one at a time, so that the device never
    holds the full weights. returns how many. everything else is left where it is.
    """
    done: dict[int, Int4Linear] = {}
    for parent, name, linear in list(_targets(model, group)):
        if id(linear) not in done:      # a looped layer is one module, visited often
            done[id(linear)] = small = Int4Linear(linear, device, dtype, group)
            if len(done) == 1:
                _check(linear, small, device)
        setattr(parent, name, done[id(linear)])
    if not done:
        raise ValueError("this model has no layer that can take 4-bit weights")
    return len(done)
