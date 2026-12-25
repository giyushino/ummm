"""
the public api and the main loop.

the loop admits prompts into free slots, runs one-token steps, and collects
slots that finished. it never waits for a step it just launched: it looks at
which slots were active a step or two ago. nothing can go wrong in between,
because a slot that finishes turns itself off on the device (runner.py).
"""

import time
import warnings
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch

from torchure.models.decode_state import KVSpec
from ummm.attention import BLOCK
from ummm.request import Request, Rollout, SamplingParams
from ummm.runner import MAX_STOPS, Runner
from ummm.sampler import stream_key
from ummm.slots import slot_bytes
from ummm.weights import inference_copy, refresh

GIB = 2**30
# tokens (rows x width) in one prefill batch, unless a single prompt is longer
PREFILL_TOKENS = 32_768
# steps the cpu runs ahead of what it has read back
MAX_IN_FLIGHT = 2
CPU_IN_FLIGHT = 0       # there is no queue to keep full


@dataclass
class _Job:
    """a request with samples still to place."""
    index: int
    request: Request
    placed: int = 0
    # the state and logits after the prompt, kept when its samples don't all
    # fit at once: a live slot can't be copied, its state has moved on
    # (paged: the pages of the prompt instead of a copy)
    saved: tuple[list, torch.Tensor] | None = None

    @property
    def waiting(self) -> int:
        return self.request.n - self.placed


@dataclass
class _Live:
    """what a busy slot is running."""
    job: _Job
    sample: int
    since: int      # steps run before it was admitted
    look: int       # the first flags that describe it in this slot (_Stats.looks)
    pages: list[int] = field(default_factory=list)      # of the pool, in order

    def held(self, steps: int) -> int:
        """tokens in its cache once `steps` steps have run."""
        return len(self.job.request.prompt_ids) + steps - self.since


@dataclass
class _Parked:
    """a rollout taken off the gpu for lack of pages. it holds none, so one can always return."""
    slot: _Live
    ran: int
    state: list[torch.Tensor]
    cache: list[torch.Tensor]


class _Pages:
    """who holds which page of a PagedStore. page 0 is nobody's."""

    def __init__(self, count: int):
        self.free = list(range(count - 1, 0, -1))
        self.holders = [0] * count
        self.count = count

    def take(self, n: int) -> list[int]:
        pages = [self.free.pop() for _ in range(n)]
        self.share(pages)
        return pages

    def share(self, pages: list[int]) -> list[int]:
        for p in pages:
            self.holders[p] += 1
        return pages

    def drop(self, pages: list[int]) -> None:
        for p in pages:
            self.holders[p] -= 1
            if not self.holders[p]:
                self.free.append(p)


@dataclass
class _Stats:
    parked: int = 0             # times a rollout had to wait for pages
    used_pages: int = 0         # summed over steps
    output_tokens: int = 0
    prefill_tokens: int = 0
    seconds: float = 0.0
    prefill_seconds: float = 0.0
    steps: int = 0
    looks: int = 0              # copies of the active flags taken
    live_steps: int = 0         # summed over steps: busy slots
    held_tokens: int = 0        # summed over steps: tokens in busy slots
    timers: list = field(default_factory=list)


class _HostCopy:
    """tensors on their way to the cpu; ready() without waiting, get() with."""

    def __init__(self, *tensors: torch.Tensor):
        self.event = None
        if tensors[0].is_cuda:
            self.tensors = [t.to("cpu", non_blocking=True) for t in tensors]
            self.event = torch.cuda.Event()
            self.event.record()
        else:
            self.tensors = [t.clone() for t in tensors]

    def ready(self) -> bool:
        return self.event is None or self.event.query()

    def get(self) -> list[torch.Tensor]:
        if self.event is not None:
            self.event.synchronize()
        return self.tensors


def _batch_sizes(slots: int, fixed: bool, factor: int = 2) -> tuple[int, ...]:
    """
    the batch sizes a step can have. idle slots are cheap but not free, so the
    last long rollouts move into a smaller batch. each size is compiled and
    recorded when `fixed`, so not the tiny ones.
    """
    floor = 8 if fixed else 1
    sizes = [slots]
    while sizes[-1] > floor:
        # (halving leaves a big gap at the top: 3/4 of a size is worth having there)
        if fixed and factor == 2 and sizes[-1] >= 128:
            sizes.append(sizes[-1] * 3 // 4)
            sizes.append(sizes[-2] // 2)
        else:
            sizes.append(max(floor, sizes[-1] // factor))
    return tuple(reversed(sizes))


class Engine:
    def __init__(
        self,
        model,
        *,
        max_slots: int | str = 256,
        max_len: int = 2048,
        dtype: torch.dtype | None = None,
        stop_ids: Sequence[int] = (),
        copy: bool = True,
        autocast: bool = False,
        attention: str | None = None,
        compile: bool = False,
        cuda_graphs: bool | None = None,
        paged: bool = False,
        expected_use: float = 0.5,
        verbose: bool = True,
    ):
        """
        model         a torchure causal lm, or the trainer's FSDP object
        max_slots     sequences decoded at once; "auto": what memory allows
        max_len       prompt + completion, per sequence
        dtype         of the parameters and caches. default: bf16 on cuda, the
                      model's own on cpu
        copy          keep a private inference copy (weights.py). False uses
                      the model you pass, and casts and compiles it in place
        autocast      keep fp32 parameters under bf16 autocast: what ddp and
                      one-gpu training compute, where fsdp computes in pure
                      bf16. match the trainer for the least drift
        attention     "flex" or "sdpa" (attention.py). default: flex when
                      compiling on cuda
        compile       torch.compile the decode step; the first generate (or
                      `warmup`) takes the time. off, everything works at once
        cuda_graphs   record the compiled step. default: when it can be, with a warning
                      if the model's can't; True: fail instead
        paged         give a sequence cache memory as it grows, and not max_len of it
                      up front, so that more fit: for rollouts that mostly end well
                      before their limit. max_slots may then be more than memory
                      holds at full length; if it runs out, the newest rollouts wait
                      in cpu memory. needs cuda, compile=True and a model whose only
                      state is a kv cache
        expected_use  (paged) the share of max_new_tokens a rollout is expected to
                      use, for deciding how many to start. 1.0 never runs out
        """
        fsdp = model if hasattr(model, "full_params") else None
        source = model
        if fsdp is not None:
            model = fsdp.model
            if not copy:
                raise ValueError("a model sharded by fsdp can only be copied")
        param = next(model.parameters())
        self.device = param.device
        cuda = self.device.type == "cuda"
        if dtype is None:
            dtype = torch.bfloat16 if cuda else param.dtype
        self.dtype = dtype
        param_dtype = torch.float32 if autocast else dtype
        plan = model.decode_plan()
        if not any(isinstance(s, KVSpec) for visit in plan for s in visit.values()):
            warnings.warn("this model declares no kv cache", stacklevel=2)
        if getattr(model, "loop_dist", None) is not None:
            warnings.warn(
                "this model trains at a random loop depth but samples at num_loops: its "
                "logprobs are not the trainer's, so don't use them for rl", stacklevel=2)
        if copy:
            shape_of = fsdp.full_shape_of if fsdp is not None else None
            self.model = inference_copy(model, param_dtype, self.device, shape_of)
            refresh(self.model, source, param_dtype)
        else:
            self.model = model.eval().requires_grad_(False)
            for p in model.parameters():
                p.data = p.data.to(param_dtype)
        self._param_dtype = param_dtype

        attention = attention or ("flex" if cuda and compile else "sdpa")
        if attention not in ("flex", "sdpa"):
            raise ValueError(f"attention {attention!r} is not 'flex' or 'sdpa'")
        if attention == "flex" and not compile:
            raise ValueError("flex attention needs compile=True: eager it scores the whole cache")
        need_graphs = bool(cuda_graphs)     # asked for, not just the default
        if cuda_graphs is None:
            cuda_graphs = cuda and compile and attention == "flex"
        if cuda_graphs and not (cuda and compile and attention == "flex"):
            raise ValueError("cuda graphs need cuda, compile=True and flex attention")
        self.stop_ids = self._stops(stop_ids)
        self.max_len = max_len
        self.weight_version = 0
        dense = all(isinstance(s, KVSpec) for visit in plan for s in visit.values())
        can_page = cuda and attention == "flex" and dense
        if paged and not can_page:
            raise ValueError("paged needs cuda, flex attention and a model with only a kv cache")
        if not 0 <= expected_use <= 1:
            raise ValueError(f"expected_use {expected_use} is not between 0 and 1")
        self.paged, self._expected_use = paged, expected_use
        self.max_slots, pages = self._plan_memory(plan, max_slots, verbose)
        self._pages = _Pages(pages) if self.paged else None
        self._parked: deque[_Parked] = deque()
        fixed = compile or cuda_graphs
        self.runner = Runner(
            self.model, plan, self.max_slots, max_len, self.device, dtype,
            autocast=autocast, flex=attention == "flex", compile=compile,
            cuda_graphs=cuda_graphs, need_graphs=need_graphs,
            # a size takes a second to compile for a dense model, a minute for
            # one with many kinds of layer; halving gained 5% on W1
            sizes=_batch_sizes(self.max_slots, fixed, 2 if dense or not fixed else 4),
            pages=pages,
        )
        self._compile = compile
        self._warmup_seconds = 0.0
        # torchure compiles parts of kimi's and inkling2's prefill for each shape
        # it meets, so give them few
        self._fixed_prefill = cuda and not dense
        self._running = False
        self._stats = _Stats()

    # setup

    def _plan_memory(self, plan, max_slots: int | str, verbose: bool) -> tuple[int, int | None]:
        """slots, and pages if paged, checked against free memory before allocating any."""
        vocab = self.model.lm_head.weight.shape[0]
        # cache, plus logits, sampler workspace and the recorded tokens
        per_slot = slot_bytes(plan, self.max_len, self.dtype) + vocab * 16 + self.max_len * 8
        auto = max_slots == "auto"
        if not auto and (not isinstance(max_slots, int) or max_slots < 1):
            raise ValueError(f"max_slots {max_slots!r} must be a positive int or 'auto'")
        if self.device.type != "cuda":
            slots = 16 if auto else max_slots
            if verbose:
                print(f"ummm: {slots} slots x {self.max_len} tokens, {per_slot * slots / GIB:.2f} GiB")
            return slots, None
        free, total = torch.cuda.mem_get_info(self.device)
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        # what prefill and the step allocate while running
        room = max(0, free - max(2 * GIB, total // 20))
        if self.paged:
            return self._plan_pages(plan, max_slots, room, vocab, verbose)
        fits = room // per_slot
        if fits < 1:
            raise ValueError(
                f"no slot fits: one of max_len={self.max_len} takes {per_slot / GIB:.2f} GiB and "
                f"{room / GIB:.2f} GiB is free. lower max_len or free gpu memory")
        slots = min(fits, 256) if auto else max_slots
        if auto and slots > 8:
            slots -= slots % 8
        if slots > fits:
            raise ValueError(
                f"max_slots={slots} needs {slots * per_slot / GIB:.1f} GiB and {room / GIB:.1f} GiB "
                f"is free: the largest that fits is max_slots={fits} at max_len={self.max_len}")
        if verbose:
            print(f"ummm: {slots} slots x {self.max_len} tokens, {per_slot / 2**20:.0f} MiB each, "
                  f"{per_slot * slots / GIB:.1f} of {free / GIB:.1f} GiB free")
        return slots, None

    def _plan_pages(self, plan, max_slots: int | str, room: int, vocab: int,
                    verbose: bool) -> tuple[int, int]:
        page = slot_bytes(plan, BLOCK, self.dtype)
        beside = vocab * 16 + self.max_len * 8      # per slot, not in pages
        per_slot = -(-self.max_len // BLOCK)
        # one sequence at full length, the prompt a second is waiting on, page 0
        least = 2 * per_slot + 2
        full = max(1, (room - page) // (per_slot * page + beside))
        # sequences rarely all reach max_len together
        slots = min(256, 4 * full) if max_slots == "auto" else max_slots
        if max_slots == "auto" and slots > 8:
            slots -= slots % 8
        fits = (room - slots * beside) // page
        if fits < least:
            raise ValueError(
                f"max_slots={slots} at max_len={self.max_len} needs at least "
                f"{(least * page + slots * beside) / GIB:.2f} GiB and {max(room, 0) / GIB:.2f} GiB is "
                "free: lower max_slots or max_len, or free gpu memory")
        pages = min(fits, max(least, (slots + 1) * per_slot + 1))
        if verbose:
            print(f"ummm: {slots} slots of up to {self.max_len} tokens, sharing {pages} pages of "
                  f"{BLOCK} ({pages * page / GIB:.1f} GiB, {(pages - 1) / (slots * per_slot):.0%} "
                  "of what all need at full length)")
        return slots, pages

    @staticmethod
    def _stops(stop_ids: Sequence[int]) -> tuple[int, ...]:
        stops = tuple(dict.fromkeys(int(i) for i in stop_ids))
        if len(stops) > MAX_STOPS or any(i < 0 for i in stops):
            raise ValueError(f"stop_ids {stops}: at most {MAX_STOPS} non-negative token ids")
        return stops

    def warmup(self) -> float:
        """compile and record now instead of in the first generate; returns seconds."""
        self._idle("warm up")
        if self._compile and not self.runner.warm:
            self._warmup_seconds = self.runner.warmup()
        return self._warmup_seconds

    def refresh_weights(self, source) -> None:
        """
        take new weights, after an optimizer step: from the live module, from
        the trainer's FSDP object (collective), or from (name, tensor) pairs.
        """
        self._idle("refresh weights")
        refresh(self.model, source, self._param_dtype)
        self.weight_version += 1

    def _idle(self, what: str) -> None:
        if self._running:
            raise RuntimeError(f"can't {what} while requests are running")

    # generation

    def generate(self, requests: Sequence[Request]) -> list[Rollout]:
        """every sample of every request, in request then sample order."""
        return sorted(self.stream(requests), key=lambda r: (r.request, r.sample))

    def stream(self, requests: Sequence[Request]) -> Iterator[Rollout]:
        """rollouts as they finish. stopping early drops what is unfinished."""
        requests = list(requests)
        for i, request in enumerate(requests):
            self._check(i, request)     # all of them, before any work
        self._idle("start another generate")
        return self._run(requests)

    def _check(self, i: int, r: Request) -> None:
        if not len(r.prompt_ids):
            raise ValueError(f"request {i}: empty prompt")
        limits = r.limits
        if r.n < 1 or min(limits, default=0) < 1:
            raise ValueError(f"request {i}: n and max_new_tokens must be at least 1")
        if len(limits) != r.n:
            raise ValueError(f"request {i}: {len(limits)} values of max_new_tokens for n={r.n}")
        total = len(r.prompt_ids) + max(limits)
        if total > self.max_len:
            raise ValueError(f"request {i}: prompt ({len(r.prompt_ids)}) + max_new_tokens "
                             f"({max(limits)}) = {total} exceeds max_len={self.max_len}")
        if min(r.prompt_ids) < 0 or max(r.prompt_ids) >= self.runner.vocab:
            raise ValueError(f"request {i}: a prompt id is outside the vocabulary")
        if r.stop_ids is not None:
            self._stops(r.stop_ids)

    def _run(self, requests: list[Request]) -> Iterator[Rollout]:
        self._idle("start another generate")
        self.warmup()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        stats = self._stats = _Stats()
        self._running = True
        began = time.perf_counter()
        jobs = deque(_Job(i, r) for i, r in enumerate(requests))
        live: dict[int, _Live] = {}
        flags: deque[tuple[int, _HostCopy]] = deque()       # (look, which slots were active)
        done: deque[tuple[list[_Live], _HostCopy]] = deque()
        enough = max(1, self.max_slots // 8)
        limit = MAX_IN_FLIGHT if self.device.type == "cuda" else CPU_IN_FLIGHT
        try:
            while jobs or live or self._parked:
                free = self.max_slots - len(live)
                if self._pages is not None:
                    self._unpark(live, stats)
                    free = self._room(jobs, live, stats)
                wanted = sum(job.waiting for job in jobs) if len(jobs) <= free else free
                # in groups: a prefill makes every live slot wait
                if jobs and free and (not live or free >= min(enough, wanted)):
                    self._admit(jobs, live, stats)
                else:
                    if self._pages is not None:
                        self._grow(live, stats)
                    if not jobs and not self._parked:
                        self._compact(live, stats)
                    self._step(live, stats)
                # (also after an admission: a rollout can end on its first token)
                flags.append((stats.looks, _HostCopy(self.runner.active)))
                stats.looks += 1
                # always `limit` looks late, also when the answer is already there:
                # then the same requests make the same batches, run after run
                while len(flags) > limit or (flags and not live):
                    look, copy = flags.popleft()
                    self._collect(look, copy.get()[0], live, done)
                while done and (done[0][1].ready() or not live):
                    yield from self._finish(*done.popleft(), stats)
            while done:
                yield from self._finish(*done.popleft(), stats)
        finally:
            # also when the caller abandons the iterator, or on an error
            self.runner.active.zero_()
            self.runner.length.zero_()
            if self._pages is not None:
                self._pages = _Pages(self._pages.count)
                self._parked.clear()
            self._running = False
            stats.seconds = time.perf_counter() - began
            stats.prefill_seconds = sum(
                t if isinstance(t, float) else _elapsed(*t) for t in stats.timers)

    def _step(self, live: dict[int, _Live], stats: _Stats) -> None:
        held = [s.held(stats.steps + 1) for s in live.values()]
        self.runner.step(self._size(max(live) + 1), min(max(held), self.max_len),
                         any(s.job.request.sampling.is_filtered for s in live.values()))
        stats.steps += 1
        stats.live_steps += len(live)
        stats.held_tokens += sum(held)
        if self._pages is not None:
            stats.used_pages += self._pages.count - 1 - len(self._pages.free)

    def _size(self, slots: int) -> int:
        """the smallest batch size with room for `slots`."""
        return next(size for size in self.runner.sizes if size >= slots)

    def _collect(self, look: int, active: torch.Tensor, live: dict[int, _Live], done) -> None:
        """free the slots that had finished at `look`, and start copying out their tokens."""
        active = active.tolist()
        slots = [i for i, s in live.items() if s.look <= look and not active[i]]
        if not slots:
            return
        index = torch.tensor(slots, device=self.device)
        r = self.runner
        if self._pages is not None:
            for i in slots:
                self._pages.drop(live[i].pages)
        # queued before any later prefill into these slots, so it reads theirs
        done.append(([live.pop(i) for i in slots],
                     _HostCopy(r.generated[index], r.tokens[index], r.logprobs[index])))

    def _finish(self, slots: list[_Live], copy: _HostCopy, stats: _Stats) -> Iterator[Rollout]:
        counts, tokens, logprobs = copy.get()
        for row, (slot, count) in enumerate(zip(slots, counts.tolist(), strict=True)):
            request = slot.job.request
            out = tokens[row, :count].tolist()
            stops = self.stop_ids if request.stop_ids is None else request.stop_ids
            stats.output_tokens += count
            yield Rollout(
                slot.job.index, slot.sample, list(request.prompt_ids), out,
                logprobs[row, :count].tolist(), "stop" if out[-1] in stops else "length",
                self.weight_version, request.sampling.temperature or 1.0,
            )

    def _compact(self, live: dict[int, _Live], stats: _Stats) -> None:
        """nothing left to admit: move the survivors into the smallest batch that holds them."""
        n = self._size(len(live))
        if n >= self._size(max(live) + 1):
            return
        high = [i for i in live if i >= n]
        low = [i for i in range(n) if i not in live][: len(high)]
        # (a row that ended but has not been seen yet may hold less)
        extent = min(max(live[i].held(stats.steps) for i in high), self.max_len)
        self.runner.move(torch.tensor(high, device=self.device),
                         torch.tensor(low, device=self.device), extent)
        for src, dst in zip(high, low, strict=True):
            live[dst] = live.pop(src)
            live[dst].look = stats.looks    # earlier flags are about dst's last occupant

    # pages

    def _expected(self, job: _Job, sample: int, tokens: int) -> int:
        """pages a sample holding `tokens` will likely end with."""
        left = len(job.request.prompt_ids) + job.request.limits[sample] - tokens
        return -(-(tokens + int(self._expected_use * max(0, left))) // BLOCK)

    def _spare(self, live: dict[int, _Live], stats: _Stats) -> int:
        """free pages, less what the live rollouts will likely grow into."""
        return len(self._pages.free) - sum(
            max(0, self._expected(s.job, s.sample, s.held(stats.steps)) - len(s.pages))
            for s in live.values())

    def _room(self, jobs: deque[_Job], live: dict[int, _Live], stats: _Stats) -> int:
        """how many samples from the queue there are slots and pages for."""
        slots, room = self.max_slots - len(live), 0
        if self._parked or not jobs or not slots:
            return 0        # (the parked were here first)
        spare = self._spare(live, stats)
        for job in jobs:
            tokens = len(job.request.prompt_ids)
            if job.saved is None:       # its full pages, and maybe a clean last one to copy
                spare -= tokens // BLOCK + 1
            n = 0
            while n < job.waiting and room < slots:
                need = self._expected(job, job.placed + n, tokens) - tokens // BLOCK
                if need > spare and (live or room):     # (_plan_pages made sure of one)
                    return room
                n, room, spare = n + 1, room + 1, spare - need
            if n < job.waiting:
                break
        return room

    def _grow(self, live: dict[int, _Live], stats: _Stats) -> None:
        """a page for every slot whose next token starts one. out of pages: park the newest."""
        entries = []
        for i in sorted(live, key=lambda i: (live[i].job.index, live[i].sample)):
            s = live.get(i)
            if s is None:
                continue            # parked for an older one
            r = s.job.request
            tokens = min(s.held(stats.steps + 1), len(r.prompt_ids) + r.limits[s.sample])
            if tokens <= len(s.pages) * BLOCK:
                continue
            while not self._pages.free:
                newest = max(live, key=lambda j: (live[j].job.index, live[j].sample))
                entries = [e for e in entries if e[0] != newest]
                self._park(newest, live, stats)
                if newest == i:
                    break
            else:
                entries.append((i, len(s.pages), self._pages.free[-1]))
                s.pages += self._pages.take(1)
        self._map(entries)

    def _map(self, entries: list[tuple[int, int, int]]) -> None:
        """(slot, nth, page): the slot's nth page is that one."""
        if entries:
            slot, nth, page = torch.tensor(entries, device=self.device).T
            self.runner.store.table[slot, nth] = page

    def _park(self, i: int, live: dict[int, _Live], stats: _Stats) -> None:
        s = live.pop(i)
        cache = self.runner.store.save(torch.tensor(s.pages, device=self.device))
        self._parked.append(_Parked(s, stats.steps - s.since, self.runner.save(i), cache))
        self._pages.drop(s.pages)
        stats.parked += 1

    def _unpark(self, live: dict[int, _Live], stats: _Stats) -> None:
        """bring back the oldest while there is room, with a page to grow into."""
        while self._parked and len(live) < self.max_slots:
            p = min(self._parked, key=lambda p: (p.slot.job.index, p.slot.sample))
            s = p.slot
            held = len(s.job.request.prompt_ids) + p.ran
            if live and self._spare(live, stats) < self._expected(s.job, s.sample, held):
                return
            self._parked.remove(p)
            i = next(i for i in range(self.max_slots) if i not in live)
            s.pages = self._pages.take(len(s.pages))
            self.runner.store.restore(p.cache, torch.tensor(s.pages, device=self.device))
            s.since, s.look = stats.steps - p.ran, stats.looks
            self.runner.restore(p.state, i)
            self._map([(i, nth, page) for nth, page in enumerate(s.pages)])
            live[i] = s

    def _place(self, job: _Job, prompt: list[int], slots: list[int],
               live: dict[int, _Live]) -> list[tuple[int, int]]:
        """share a prompt's full pages with `slots`; returns (nth, page) of their last ones."""
        full, rest = divmod(len(job.request.prompt_ids), BLOCK)
        own = []
        for slot in slots:
            s = live[slot]
            s.pages = list(self._pages.share(prompt[:full]))
            if rest:
                s.pages += self._pages.take(1)
                own.append((full, s.pages[-1]))
        self._map([(slot, nth, page) for slot in slots for nth, page in enumerate(live[slot].pages)])
        return own

    # admission

    def _admit(self, jobs: deque[_Job], live: dict[int, _Live], stats: _Stats) -> None:
        """fill the free slots, lowest first, in request order."""
        timer = _timer(self.device)
        free = [i for i in range(self.max_slots) if i not in live]
        if self._pages is not None:
            free = free[: self._room(jobs, live, stats)]
        fresh: list[tuple[_Job, list[int]]] = []
        while jobs and free:
            job = jobs[0]
            take = min(job.waiting, len(free))
            slots, free = free[:take], free[take:]
            for offset, slot in enumerate(slots):
                live[slot] = _Live(job, job.placed + offset, stats.steps, stats.looks)
            if job.saved is None:
                fresh.append((job, slots))
            else:
                self._resume(job, slots, live)
            job.placed += take
            if job.waiting:
                break
            if self._pages is not None and job.saved is not None:
                self._pages.drop(job.saved[0])
            job.saved = None
            jobs.popleft()

        # neighbours in length share a batch: less padding
        fresh.sort(key=lambda item: len(item[0].request.prompt_ids))
        while fresh:
            batch = [fresh.pop()]       # the longest sets the width
            width = self._width(len(batch[0][0].request.prompt_ids))
            while fresh and (len(batch) + 1) * width <= PREFILL_TOKENS:
                batch.append(fresh.pop())
            self._prefill(batch, width, live)
            stats.prefill_tokens += sum(len(job.request.prompt_ids) for job, _ in batch)
        stats.timers.append(timer())

    def _width(self, longest: int) -> int:
        if self._fixed_prefill:
            return min(max(128, 1 << (longest - 1).bit_length()), self.max_len)
        return min(-(-longest // 64) * 64, self.max_len)

    def _prefill(self, batch: list[tuple[_Job, list[int]]], width: int,
                 live: dict[int, _Live]) -> None:
        rows = len(batch)
        padded = 1 << (rows - 1).bit_length() if self._fixed_prefill else rows
        ids = torch.zeros(padded, width, dtype=torch.long)
        count = torch.ones(padded, dtype=torch.long)
        src, dst = [], []
        for row, (job, slots) in enumerate(batch):
            prompt = job.request.prompt_ids
            ids[row, : len(prompt)] = torch.as_tensor(prompt)
            count[row] = len(prompt)
            src += [row] * len(slots)
            dst += slots
        pages, kept = None, {}
        if self._pages is not None:
            writes = []
            for row, (job, slots) in enumerate(batch):
                full, rest = divmod(len(job.request.prompt_ids), BLOCK)
                prompt = self._pages.take(full + bool(rest and job.waiting))
                writes += [(row, *w) for w in (*enumerate(prompt),
                                               *self._place(job, prompt, slots, live))]
                if job.waiting:
                    kept[row] = prompt
                else:
                    self._pages.drop(prompt)    # the slots hold them now
            pages = torch.tensor(writes, device=self.device).T
        index = torch.tensor(dst, device=self.device)
        logits, biased = self.runner.prefill(
            ids.to(self.device), count.to(self.device), torch.tensor(src, device=self.device), index,
            pages)
        # attention with a bias compiles for each shape it meets: use few
        self._fixed_prefill |= biased and self.device.type == "cuda"
        for row, (job, slots) in enumerate(batch):
            if job.waiting:
                extent = len(job.request.prompt_ids)
                job.saved = (kept[row] if kept else self.runner.store.save(slots[0], extent),
                             logits[row].clone())
        self._start([(job, job.placed - len(slots) + k) for job, slots in batch
                     for k in range(len(slots))], index)

    def _resume(self, job: _Job, slots: list[int], live: dict[int, _Live]) -> None:
        """place more samples of a prompt that was computed earlier."""
        index = torch.tensor(slots, device=self.device)
        state, logits = job.saved
        extent = len(job.request.prompt_ids)
        if self._pages is None:
            self.runner.store.restore(state, index, extent)
        elif own := self._place(job, state, slots, live):
            self.runner.store.copy(torch.tensor([state[nth] for nth, _ in own], device=self.device),
                                   torch.tensor([page for _, page in own], device=self.device))
        self.runner.logits[index] = logits.to(self.runner.logits.dtype)
        self.runner.length[index] = extent
        self._start([(job, job.placed + k) for k in range(len(slots))], index)

    def _start(self, samples: list[tuple[_Job, int]], index: torch.Tensor) -> None:
        def column(values, dtype=torch.long):
            return torch.tensor(values, dtype=dtype).to(self.device)

        requests = [job.request for job, _ in samples]
        params: list[SamplingParams] = [r.sampling for r in requests]
        stops = [self.stop_ids if r.stop_ids is None else self._stops(r.stop_ids) for r in requests]
        self.runner.start(index, {
            "budget": column([r.limits[k] for r, (_, k) in zip(requests, samples, strict=True)]),
            "key": column([stream_key(r.seed, s) for r, (_, s) in zip(requests, samples, strict=True)]),
            "temperature": column([p.temperature for p in params], torch.float32),
            "top_k": column([p.top_k for p in params]),
            "top_p": column([p.top_p for p in params], torch.float32),
            "stops": column([[*s, *[-1] * (MAX_STOPS - len(s))] for s in stops]),
        }, any(p.is_filtered for p in params))

    # reporting

    @property
    def stats(self) -> dict:
        """of the last generate (or the last stream, once it ended)."""
        s = self._stats
        steps = max(s.steps, 1)
        cuda = self.device.type == "cuda"
        return {
            "output_tokens": s.output_tokens,
            "prefill_tokens": s.prefill_tokens,
            "seconds": s.seconds,
            "prefill_seconds": s.prefill_seconds,
            "output_tokens_per_second": s.output_tokens / s.seconds if s.seconds else 0.0,
            "steps": s.steps,
            # busy slots, and cache entries in use, as a share of all of them
            "occupancy": s.live_steps / (steps * self.max_slots),
            "kv_utilization": (s.held_tokens / (steps * self.max_slots * self.max_len)
                               if self._pages is None else
                               s.used_pages / (steps * (self._pages.count - 1))),
            "parked": s.parked,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else 0,
            "warmup_seconds": self._warmup_seconds,
        }


def _timer(device: torch.device):
    """call the result to stop: seconds on cpu, a pair of events on cuda (no waiting)."""
    if device.type != "cuda":
        began = time.perf_counter()
        return lambda: time.perf_counter() - began
    start = torch.cuda.Event(enable_timing=True)
    start.record()

    def stop():
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        return start, end
    return stop


def _elapsed(start, end) -> float:
    end.synchronize()
    return start.elapsed_time(end) / 1000
