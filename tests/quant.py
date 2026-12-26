"""
4-bit weights on tiny cpu models: the kernel does what its plain-math meaning
says, the engine decodes the quantized model exactly, and mistakes are refused.

run: python tests/quant.py [test names]
"""

import torch
import torch.nn as nn
from common import build, raises, run_all
from engine import engine, mixed_requests, same

import ummm.quant as quant
from ummm.quant import Int4Linear, _quantize, quantize_, quantized_bytes

CPU = torch.device("cpu")


def plain(w: torch.Tensor, group: int) -> torch.Tensor:
    q, scale, low = _quantize(w, group)
    return (q.view(len(w), -1, group) * scale[..., None] + low[..., None]).view(w.shape)


def test_kernel():
    torch.manual_seed(0)
    for n, k, group, bias in ((64, 256, 32, False), (100, 96, 32, True), (7, 64, 64, False)):
        linear = nn.Linear(k, n, bias=bias)
        small = Int4Linear(linear, CPU, torch.float32, group)
        x = torch.randn(2, 5, k)
        want = x @ plain(linear.weight.detach(), group).T
        want = want if linear.bias is None else want + linear.bias
        assert torch.allclose(small(x), want, atol=1e-4)
        error = (plain(linear.weight.detach(), group) - linear.weight).norm() / linear.weight.norm()
        assert error < 0.09, error
    # values it can hold exactly, and constant or zero groups, come back
    w = torch.arange(16.0).repeat(4, 2) - 3
    assert torch.allclose(plain(w, 32), w, atol=1e-5)
    assert plain(torch.zeros(16, 32), 32).abs().max() == 0
    assert torch.allclose(plain(torch.full((16, 32), 2.0), 32), torch.tensor(2.0), atol=1e-5)


def test_engine():
    """the engine's tokens are the reference decoder's on the same quantized model."""
    for name in ("qwen3", "llama3", "olmo3", "looped"):
        model, requests = build(name), mixed_requests()
        want = quantized_bytes(model, torch.float32)
        head = model.lm_head.weight.clone()
        assert quantize_(model, CPU, torch.float32)
        assert torch.equal(model.lm_head.weight, head)
        held = {id(t): t.numel() * t.itemsize for m in model.modules() if isinstance(m, Int4Linear)
                for t in (m.packed, m.scale_zero)}
        # (the scales are bf16 on a gpu, fp32 here)
        scales = {id(m.scale_zero): m.scale_zero.numel() * 2 for m in model.modules()
                  if isinstance(m, Int4Linear)}
        total = sum(held.values()) - sum(scales.values()) + sum(p.numel() * 4 for p in model.parameters())
        assert abs(total - want) / want < 0.02, (total, want)
        same(model, requests, engine(model, copy=False).generate(requests))


def test_refuses():
    # a zero-initialized linear layer must not trip _check with 0 / 0
    zeroed = build("qwen3")
    with torch.no_grad():
        zeroed.blocks[0].gqa.q_proj.weight.zero_()
    assert quantize_(zeroed, CPU, torch.float32)
    raises(ValueError, lambda: quantize_(build("kimi"), CPU, torch.float32), "dense models")
    raises(ValueError, lambda: quantize_(build("inkling2"), CPU, torch.float32), "dense models")
    # a kernel that means something else is noticed
    real = quant.Int4Linear.forward
    quant.Int4Linear.forward = lambda self, x: real(self, x) * 1.5
    try:
        raises(RuntimeError, lambda: quantize_(build("qwen3"), CPU, torch.float32), "4-bit kernel")
    finally:
        quant.Int4Linear.forward = real


if __name__ == "__main__":
    run_all(globals())
