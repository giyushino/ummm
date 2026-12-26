"""
fixed-shape storage for every kind of state a model declares, one row per
slot, and the two ways a forward uses it (torchure/models/decode_state.py):

  Prefill   some rows, from nothing, each result written to several slots
  Decode    one token for each of the first n slots

a slot is never cleared: prefill overwrites its recurrent state and conv
tails, and its length hides the keys of whoever had it before.
"""

import math

import torch
import torch.nn.functional as F

from torchure.models.decode_state import ConvSpec, KVSpec, Plan, RecurrentSpec
from ummm.attention import (
    BLOCK,
    DecodeMask,
    PagedMask,
    attend_prefill,
    attend_step,
    read_pages,
)


def _shapes(spec, capacity: int, dtype: torch.dtype) -> list[tuple[tuple[int, ...], torch.dtype]]:
    """(shape, dtype) of each tensor a spec needs, per slot."""
    if isinstance(spec, KVSpec):
        return [((spec.heads, capacity, spec.key_dim), dtype),
                ((spec.heads, capacity, spec.value_dim), dtype)]
    if isinstance(spec, ConvSpec):
        return [((spec.kernel - 1, spec.width), dtype)]
    assert isinstance(spec, RecurrentSpec), f"unknown state {spec}"
    return [(spec.shape, spec.dtype)]


def slot_shapes(plan: Plan, tokens: int, dtype: torch.dtype) -> list[tuple[int, ...]]:
    """what SlotStore.save returns for a slot holding `tokens`."""
    return [shape for visit in plan for spec in visit.values()
            for shape, _ in _shapes(spec, tokens, dtype)]


def slot_bytes(plan: Plan, capacity: int, dtype: torch.dtype) -> int:
    """memory one slot takes."""
    return sum(
        math.prod(shape) * kind.itemsize
        for visit in plan for spec in visit.values() for shape, kind in _shapes(spec, capacity, dtype)
    )


class PagedStore:
    """
    kv in pages of BLOCK tokens, for models with no other state. each tensor is
    (1, heads, pages * BLOCK, dim), and `table` names the page behind each
    slot's nth BLOCK tokens, the same in every layer. a slot takes memory for
    what it holds, and samples of a prompt share its full pages. which pages
    are free is the engine's business. page 0 belongs to nobody: slots that are
    not running read and write there.
    """

    def __init__(self, plan: Plan, slots: int, capacity: int, pages: int, device, dtype):
        self.plan, self.slots, self.capacity, self.pages = plan, slots, capacity, pages
        self.data = [
            {name: tuple(torch.zeros(1, heads, pages * BLOCK, dim, dtype=kind, device=device)
                         for (heads, _, dim), kind in _shapes(spec, capacity, dtype))
             for name, spec in visit.items()}
            for visit in plan
        ]
        self.table = torch.zeros(slots, -(-capacity // BLOCK), dtype=torch.long, device=device)

    def _pools(self):
        """every tensor as (heads, pages, BLOCK, dim)."""
        for data in self.data:
            for tensors in data.values():
                for t in tensors:
                    yield t[0].unflatten(1, (self.pages, BLOCK))

    def move(self, src: torch.Tensor, dst: torch.Tensor, extent: int) -> None:
        self.table[dst] = self.table[src]

    def copy(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """pages src to pages dst."""
        for pool in self._pools():
            pool[:, dst] = pool[:, src]

    def load(self, state: list[torch.Tensor], pages: torch.Tensor) -> None:
        """a prompt in SlotStore.save's layout, (heads, tokens, dim), into `pages` in order."""
        for pool, x in zip(self._pools(), state, strict=True):
            x = F.pad(x, (0, 0, 0, -x.size(1) % BLOCK))
            pool[:, pages] = x.unflatten(1, (-1, BLOCK)).to(pool.dtype)

    def save(self, pages: torch.Tensor) -> list[torch.Tensor]:
        """the contents of some pages, in cpu memory."""
        out = []
        for pool in self._pools():
            held = pool[:, pages]
            # (pinned: several times faster, both ways)
            out.append(torch.empty(held.shape, dtype=held.dtype, pin_memory=held.is_cuda))
            out[-1].copy_(held, non_blocking=True)
        if out[0].is_pinned():
            torch.cuda.synchronize()
        return out

    def restore(self, saved: list[torch.Tensor], pages: torch.Tensor) -> None:
        for pool, value in zip(self._pools(), saved, strict=True):
            pool[:, pages] = value.to(pool.device)


class SlotStore:
    def __init__(self, plan: Plan, slots: int, capacity: int, device, dtype: torch.dtype):
        self.plan, self.slots, self.capacity = plan, slots, capacity
        # zeros, not empty: a masked key still multiplies its value by 0, and
        # 0 * nan is nan
        self.data: list[dict[str, tuple[torch.Tensor, ...]]] = [
            {name: tuple(torch.zeros(slots, *shape, dtype=kind, device=device)
                         for shape, kind in _shapes(spec, capacity, dtype))
             for name, spec in visit.items()}
            for visit in plan
        ]

    def _parts(self, extent: int):
        """every tensor, kv cut to its first `extent` tokens."""
        for visit, data in zip(self.plan, self.data, strict=True):
            for name, spec in visit.items():
                for tensor in data[name]:
                    yield tensor[:, :, :extent] if isinstance(spec, KVSpec) else tensor

    def move(self, src: torch.Tensor, dst: torch.Tensor, extent: int) -> None:
        """copy slots src to slots dst (disjoint), `extent` tokens of kv."""
        for part in self._parts(extent):
            part[dst] = part[src]

    def save(self, slot: int, extent: int) -> list[torch.Tensor]:
        """a private copy of one slot, for `restore`."""
        return [part[slot].clone() for part in self._parts(extent)]

    def restore(self, saved: list[torch.Tensor], dst: torch.Tensor, extent: int) -> None:
        for part, value in zip(self._parts(extent), saved, strict=True):
            part[dst] = value


class Prefill:
    """
    the state of one prefill: rows of `count` (P,) real tokens, right-padded
    to one width, starting from nothing. row src[i] is stored in slot dst[i],
    so a prompt computed once fills the slots of all its samples.

    past, prefix: a row need not start from nothing. its first past[row] tokens, full
    pages, are in the pool already, in pages prefix[row] (page 0 where a row has
    fewer than another); ids, count, width and nth are then about the rest.
    """

    def __init__(self, store: SlotStore, count: torch.Tensor, width: int,
                 src: torch.Tensor, dst: torch.Tensor, pages: torch.Tensor | None = None,
                 past: torch.Tensor | None = None, prefix: torch.Tensor | None = None):
        """pages (3, m), for a PagedStore: row, nth page of its prompt, page to write."""
        self.store, self.count, self.src, self.dst, self.pages = store, count, src, dst, pages
        at = torch.arange(width, device=count.device)
        self.position_ids = at.expand(len(count), width)
        self.prefix = prefix
        self.masks: dict[int | None, torch.Tensor] = {}
        if prefix is not None:
            self.position_ids = past[:, None] + at
            old = torch.arange(prefix.size(1) * BLOCK, device=count.device).expand(len(count), -1)
            keys = torch.cat([old, self.position_ids], 1)       # every key's position
            back = self.position_ids[:, :, None] - keys[:, None]
            seen = back >= 0
            seen[:, :, : old.size(1)] &= (old < past[:, None])[:, None]
            for window in {spec.window for visit in store.plan for spec in visit.values()}:
                self.masks[window] = (seen if window is None else seen & (back < window))[:, None]
        self.valid = at < count[:, None]
        self.biased = False     # whether any attention had a bias or a sink

    def visit(self, index: int) -> "_PrefillVisit":
        return _PrefillVisit(self, self.store.plan[index], self.store.data[index])


class _PrefillVisit:
    def __init__(self, state: Prefill, plan, data):
        self.state, self.plan, self.data = state, plan, data
        self.position_ids, self.valid = state.position_ids, state.valid

    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None):
        src, dst, S = self.state.src, self.state.dst, q.size(2)
        keys, values = self.data[name]
        q, k, v = q.to(keys.dtype), k.to(keys.dtype), v.to(values.dtype)
        # the padding's keys land past the row's length, where decode
        # overwrites each one before it becomes visible
        if self.state.pages is None:
            keys[dst, :, :S] = k[src]
            values[dst, :, :S] = v[src]
        else:
            row, nth, page = self.state.pages
            for pool, x in ((keys, k), (values, v)):
                x = F.pad(x, (0, 0, 0, -S % BLOCK)).unflatten(2, (-1, BLOCK))
                pool[0].unflatten(1, (-1, BLOCK))[:, page] = x[row, :, nth].transpose(0, 1)
        if self.state.prefix is not None:
            assert rel_logits is None and sink is None
            k = torch.cat([read_pages(keys, self.state.prefix), k], 2)
            v = torch.cat([read_pages(values, self.state.prefix), v], 2)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=self.state.masks[self.plan[name].window], scale=scale,
                enable_gqa=q.size(1) != k.size(1))
        self.state.biased |= rel_logits is not None or sink is not None
        return attend_prefill(q, k, v, self.plan[name].window,
                              scale=scale, rel_logits=rel_logits, sink=sink)

    def conv(self, name, x):
        (tail,) = self.data[name]
        n = tail.size(1)
        out = torch.cat([x.new_zeros(x.size(0), n, x.size(2)), x], dim=1)
        # the n inputs up to each row's last real token
        index = self.state.count[:, None] + torch.arange(n, device=x.device)
        last = out.gather(1, index[:, :, None].expand(-1, -1, x.size(2)))
        tail[self.state.dst] = last[self.state.src].to(tail.dtype)
        return out

    def read(self, name):
        (held,) = self.data[name]
        return held.new_zeros(len(self.state.count), *held.shape[1:])

    def write(self, name, value):
        (held,) = self.data[name]
        held[self.state.dst] = value[self.state.src].to(held.dtype)


class Decode:
    """
    the state of a one-token step of slots 0..n-1. made once per n and reused:
    everything in it keeps its address.
    """

    valid = None

    def __init__(self, store: SlotStore, n: int, flex: bool):
        self.table = store.table[:n] if isinstance(store, PagedStore) else None
        device = next(iter(store.data[0].values()))[0].device
        self.n = n
        self.position_ids = torch.zeros(n, 1, dtype=torch.long, device=device)
        self.rows = torch.arange(n, device=device)
        windows = {spec.window for visit in store.plan for spec in visit.values()
                   if isinstance(spec, KVSpec)}
        # a window the cache can't outgrow is no window
        real = {w: w if w and w < store.capacity else None for w in windows}
        if self.table is None:
            self.masks = {w: DecodeMask(n, store.capacity, real[w], device, flex) for w in windows}
        else:
            self.masks = {w: PagedMask(n, store.pages, self.table.size(1), real[w], device, flex)
                          for w in windows}
            self.at = torch.zeros(n, dtype=torch.long, device=device)   # where in the pool to write
            self.rows = torch.zeros_like(self.rows)     # the pool is one row
        self.visits = [_DecodeVisit(self, plan, data)
                       for plan, data in zip(store.plan, store.data, strict=True)]

    def begin(self, length: torch.Tensor, active: torch.Tensor, extent: int | None) -> None:
        """the token about to run goes at position `length` (n,) of its row."""
        pos = torch.where(active, length, 0)
        self.position_ids.copy_(pos[:, None])
        if self.table is None:
            for mask in self.masks.values():
                mask.refresh(pos)
        else:
            # a finished slot still runs, but its pages may be someone else's by now
            table = self.table * active[:, None]
            self.at.copy_(table.gather(1, pos[:, None] // BLOCK)[:, 0] * BLOCK + pos % BLOCK)
            for mask in self.masks.values():
                mask.refresh(pos, table)
        for visit in self.visits:
            visit.extent = extent

    def visit(self, index: int) -> "_DecodeVisit":
        return self.visits[index]


class _DecodeVisit:
    # only tensors and values equal across visits, so that every visit of one
    # block kind can run the same compiled graph
    valid = None

    def __init__(self, state: Decode, plan, data):
        n = state.n
        self.extent: int | None = None
        self.position_ids, self.rows = state.position_ids, state.rows
        self.at = None if state.table is None else state.at
        self.data = data if state.table is not None else {
            name: tuple(t[:n] for t in tensors) for name, tensors in data.items()}
        self.masks = {name: state.masks[spec.window] for name, spec in plan.items()
                      if isinstance(spec, KVSpec)}

    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None):
        keys, values = self.data[name]
        # index the cache itself: through a view of it, compiled code copies all of it
        at = self.position_ids[:, 0] if self.at is None else self.at
        keys[self.rows, :, at] = k[:, :, 0].to(keys.dtype)
        values[self.rows, :, at] = v[:, :, 0].to(values.dtype)
        return attend_step(q.to(keys.dtype), keys, values, self.masks[name], self.extent,
                           scale=scale, rel_logits=rel_logits, sink=sink)

    def conv(self, name, x):
        (tail,) = self.data[name]
        out = torch.cat([tail.to(x.dtype), x], dim=1)
        tail.copy_(out[:, 1:])
        return out

    def read(self, name):
        return self.data[name][0]

    def write(self, name, value):
        self.data[name][0].copy_(value)
