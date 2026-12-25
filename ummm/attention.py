"""
attention over the slot cache. two situations, each with a fast and a plain way:

  prefill  every row starts from nothing, so this is ordinary causal attention
           on right-padded rows, run by the kernel training uses (sdpa's flash
           path) wherever that is possible
  decode   one query per row against that row's own past, every row at a
           different length. "flex": FlexAttention under a BlockMask that
           names the cache blocks each row has filled, so a step reads what is
           used and not what is reserved. "sdpa": a boolean mask over the
           cache; no compile, and the cpu path

both take the optional relative bias and sink of `VisitState.attend`.
"""

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention

from torchure.models.decode_state import attend_dense
from torchure.models.layers import causal_block_mask

BLOCK = 128

# outside a compiled block: eager flex attention builds the full score matrix
_flex_compiled = torch.compile(flex_attention, dynamic=False)


def _flex(q, k, v, mask, scale, score_mod=None, sink=None):
    fn = flex_attention if torch.compiler.is_compiling() else _flex_compiled
    gqa = q.size(1) != k.size(1)
    if sink is None:
        return fn(q, k, v, score_mod=score_mod, block_mask=mask, scale=scale, enable_gqa=gqa)
    # a sink with logit s takes exp(s) of the probability and returns nothing:
    # the output without it, times exp(lse) / (exp(lse) + exp(s))
    out, aux = fn(q, k, v, score_mod=score_mod, block_mask=mask, scale=scale, enable_gqa=gqa,
                  return_aux=AuxRequest(lse=True))
    return out * torch.sigmoid(aux.lse - sink.float()).to(out.dtype).unsqueeze(-1)


class DecodeMask:
    """
    which cache entries the query at `position` (n,) sees: its own and the
    window - 1 before it. the BlockMask object and its tensors are made once
    and refreshed in place, so compiled code is not guarded on a new mask
    every step and a recorded cuda graph finds them where it left them.
    """

    def __init__(self, n: int, capacity: int, window: int | None, device, flex: bool):
        self.capacity, self.window = capacity, window
        self.position = torch.zeros(n, dtype=torch.long, device=device)
        self.keys = torch.arange(capacity, device=device)
        self.block_mask = None
        if not flex:
            return
        # every visible block goes in the "partial" list, though most are fully
        # visible. flex would skip the mask on "full" ones, but given any, its
        # decode kernel splits the work over the reserved cache and not the
        # filled part, and half-empty caches land on a few overloaded splits
        blocks = -(-capacity // BLOCK)
        self.blocks = torch.arange(blocks, dtype=torch.int32, device=device)
        self.count = torch.ones(n, 1, 1, dtype=torch.int32, device=device)
        self.visible = torch.zeros(n, 1, 1, blocks, dtype=torch.int32, device=device)
        position = self.position
        if window is None:
            def mask_mod(b, h, q, kv):
                return kv <= position[b]
        else:
            def mask_mod(b, h, q, kv):
                back = position[b] - kv
                return (back >= 0) & (back < window)
        self.block_mask = BlockMask.from_kv_blocks(
            self.count, self.visible,
            BLOCK_SIZE=BLOCK, mask_mod=mask_mod, seq_lengths=(1, capacity),
            compute_q_blocks=False,
        )

    def refresh(self, position: torch.Tensor) -> None:
        self.position.copy_(position)
        if self.block_mask is None:
            return
        # the visible keys are one run, so the visible blocks are too
        last = position // BLOCK
        first = torch.zeros_like(last) if self.window is None else (
            (position - self.window + 1).clamp(min=0) // BLOCK
        )
        self.count.copy_((last - first + 1)[:, None, None])
        self.visible.copy_(
            (first[:, None] + self.blocks).clamp(max=len(self.blocks) - 1)[:, None, None]
        )


class PagedMask:
    """
    DecodeMask for a cache kept in pages (slots.PagedStore): every row reads
    one pool, through its own list of pages. only the first and last page a
    row sees can be partly visible, so the mask compares pages and never looks
    up a key's position, which made the kernel 15 to 30% slower.
    """

    def __init__(self, n: int, pages: int, per_slot: int, window: int | None, device):
        def ints(*shape):
            return torch.zeros(*shape, dtype=torch.int32, device=device)

        self.window, self.per_slot = window, per_slot
        self.nth = torch.arange(per_slot, device=device)
        self.count, self.visible = ints(n, 1, 1) + 1, ints(n, 1, 1, per_slot)
        self.last, self.end, self.first, self.start = ints(n), ints(n), ints(n), ints(n)
        last, end, first, start = self.last, self.end, self.first, self.start
        if window is None:
            def mask_mod(b, h, q, kv):
                return (kv // BLOCK != last[b]) | (kv % BLOCK <= end[b])
        else:
            def mask_mod(b, h, q, kv):
                page, at = kv // BLOCK, kv % BLOCK
                return ((page != last[b]) | (at <= end[b])) & ((page != first[b]) | (at >= start[b]))
        self.block_mask = BlockMask.from_kv_blocks(
            self.count, self.visible, BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
            seq_lengths=(1, pages * BLOCK), compute_q_blocks=False,
        )

    def refresh(self, position: torch.Tensor, table: torch.Tensor) -> None:
        """position (n,), table (n, per_slot): the pool page of each row's nth page."""
        oldest = torch.zeros_like(position) if self.window is None else (
            (position - self.window + 1).clamp(min=0))
        last, first = position // BLOCK, oldest // BLOCK
        self.count.copy_((last - first + 1)[:, None, None])
        pages = table.gather(1, (first[:, None] + self.nth).clamp(max=self.per_slot - 1))
        self.visible.copy_(pages[:, None, None])
        self.last.copy_(table.gather(1, last[:, None])[:, 0])
        self.end.copy_(position % BLOCK)
        self.first.copy_(pages[:, 0])
        self.start.copy_(oldest % BLOCK)


def attend_step(q, k, v, mask: DecodeMask, extent: int | None, *,
                scale=None, rel_logits=None, sink=None):
    """
    q (n, H, 1, d) against the cache k, v (n, K, capacity, d). extent: the
    longest any row can be, when the caller may change shapes between steps.
    """
    # (flex on cpu can't return the logsumexp a sink needs)
    if mask.block_mask is not None and (sink is None or q.is_cuda):
        score_mod = None
        if rel_logits is not None:
            position, R = mask.position, rel_logits.size(-1)

            def score_mod(score, b, h, q_idx, kv_idx):
                back = position[b] - kv_idx
                near = (back >= 0) & (back < R)
                bias = rel_logits[b, h, q_idx, torch.where(near, back, 0)]
                return score + torch.where(near, bias, 0.0)
        return _flex(q, k, v, mask.block_mask, scale, score_mod, sink)

    if extent is not None:
        k, v = k[:, :, :extent], v[:, :, :extent]
    back = mask.position[:, None] - mask.keys[: k.size(2)]                  # (n, T)
    allowed = back >= 0
    if mask.window is not None:
        allowed = allowed & (back < mask.window)
    if rel_logits is None and sink is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[:, None, None], scale=scale, enable_gqa=q.size(1) != k.size(1)
        )
    return attend_dense(q, k, v, back[:, None], allowed[:, None],
                        scale=scale, rel_logits=rel_logits, sink=sink)


def attend_prefill(q, k, v, window: int | None, *, scale=None, rel_logits=None, sink=None):
    """causal attention of right-padded rows; a padding query's output is unused."""
    S = q.size(2)
    if window is not None and S <= window:
        window = None
    if rel_logits is None and sink is None:
        gqa = q.size(1) != k.size(1)
        if window is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=gqa)
        at = torch.arange(S, device=q.device)
        back = at[:, None] - at
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=((back >= 0) & (back < window))[None, None], scale=scale, enable_gqa=gqa
        )
    if q.is_cuda and S >= BLOCK:
        score_mod = None
        if rel_logits is not None:
            R = rel_logits.size(-1)

            def score_mod(score, b, h, q_idx, kv_idx):
                back = q_idx - kv_idx
                near = (back >= 0) & (back < R)
                bias = rel_logits[b, h, q_idx, torch.where(near, back, 0)]
                return score + torch.where(near, bias, 0.0)
        return _flex(q, k, v, causal_block_mask(S, window, q.device), scale, score_mod, sink)
    at = torch.arange(S, device=q.device)
    back = (at[:, None] - at)[None].expand(q.size(0), S, S)
    allowed = back >= 0 if window is None else (back >= 0) & (back < window)
    return attend_dense(q, k, v, back, allowed, scale=scale, rel_logits=rel_logits, sink=sink)
