"""
the public api, and the main loop that carries out what the scheduler decides.

each turn of the loop admits prompts into free slots or runs a one-token step,
then collects slots that finished. it never waits for a step it just launched:
it looks at which slots were active a step or two ago. nothing can go wrong in
between, because a slot that finishes turns itself off on the device (runner.py).
"""

import contextlib
import time
import warnings
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch

from torchure.models.decode_state import KVSpec
from ummm.attention import BLOCK
from ummm.handoff import Handoff
from ummm.pages import Pages, page_keys
from ummm.request import Request, Rollout, SamplingParams
from ummm.runner import MAX_STOPS, Runner
from ummm.sampler import stream_key
from ummm.scheduler import Entry, Job, Live, Parked, Scheduler
from ummm.slots import slot_bytes, slot_shapes
from ummm.speculate import WORTH
from ummm.weights import inference_copy, realias, refresh

GIB = 2**30
# tokens (rows x width) in one prefill batch, unless a single prompt is longer
PREFILL_TOKENS = 32_768
# steps the cpu runs ahead of what it has read back
MAX_IN_FLIGHT = 2
CPU_IN_FLIGHT = 0       # there is no queue to keep full


@dataclass
class _Stats:
    output_tokens: int = 0
    prefill_tokens: int = 0
    cached_tokens: int = 0      # of prompts, that the prefix cache had
    seconds: float = 0.0
    prefill_seconds: float = 0.0
    steps: int = 0
    wide_steps: int = 0         # those that checked guesses
    live_steps: int = 0         # summed over steps: busy slots
    held_tokens: int = 0        # summed over steps: tokens in busy slots
    used_pages: int = 0         # summed over steps
    parked: int = 0             # times a rollout had to wait for pages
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


def _batch_sizes(slots: int, fixed: bool, factor: int | None = None) -> tuple[int, ...]:
    """
    the batch sizes a step can have. idle slots are cheap but not free, so the
    last long rollouts move into a smaller batch. each size is compiled and
    recorded when `fixed`: every sixteenth of the slots, or, for a model that
    takes long to compile, each a `factor` smaller than the last.
    """
    if not fixed:
        factor = 2
    floor = 8 if fixed else 1
    if factor is None:
        step = max(8, -(-slots // 16 // 8) * 8)
        return tuple(sorted({min(floor, slots), *range(step, slots, step), slots}))
    sizes = [slots]
    while sizes[-1] > floor:
        sizes.append(max(floor, sizes[-1] // factor))
    return tuple(reversed(sizes))


def _reserve(total: int, tokens: int) -> int:
    """
    bytes kept free for what prefill and the step allocate while running.
    tokens: the most prompt tokens the slots hold. a small gpu keeps less if
    they are few: prefill's memory grows with its batch (8b shape: about half
    a GiB for 3,500 tokens), and 2 GiB is most of what 8 GB has left.
    """
    if total >= 16 * GIB:
        return max(2 * GIB, total // 20)
    return min(2 * GIB, GIB + tokens * GIB // 16_384)


def _few_slots(free: int, total: int, per_slot: int, max_len: int) -> int:
    """the most slots that fit with the smaller reserve that so few need; 0 if none do."""
    slots = 0
    while (slots + 1) * per_slot + _reserve(total, (slots + 1) * max_len) <= free:
        slots += 1
    return slots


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
        share: bool = False,
        device: torch.device | str | None = None,
        spare: int = 0,
        autocast: bool = False,
        attention: str | None = None,
        compile: bool = False,
        cuda_graphs: bool | None = None,
        paged: bool = False,
        prefix_cache: bool = False,
        expected_use: float = 0.5,
        speculate: int | None = None,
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
        share         read the trainer's own tensors instead of a copy of them: no
                      second set of weights, and an optimizer step is visible at
                      once. the trainer's modules are left alone. for one gpu or
                      ddp, with the trainer's dtype (fp32 weights: autocast=True).
                      don't train while requests are running
        device        where to run; needs copy=True. default: where the model is
        spare         bytes of the gpu to leave to others, which they have not taken yet:
                      an optimizer's state, say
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
                      in cpu memory. needs a model whose only state is a kv cache, and on cuda
                      compile=True (on a cpu it works, slowly: for tests)
        prefix_cache  (paged) keep what finished requests leave in memory nobody needs,
                      and don't compute a prompt's beginning again if it is there, in
                      steps of 128 tokens: for chats, tools and long system prompts.
                      emptied by `refresh_weights` and `sleep`. what is found depends on
                      what ran before, so logits can differ in the last bits
        expected_use  (paged) the share of max_new_tokens a rollout is expected to
                      use, for deciding how many to start. 1.0 never runs out
        speculate     guess this many tokens ahead (8 is a good number) while guesses
                      prove right: speculate.py. for a few sequences at a time, with
                      a model whose only state is a kv cache. the same tokens, up to rounding
        """
        fsdp = model if hasattr(model, "full_params") else None
        source = model
        if fsdp is not None:
            model = fsdp.model
            if not copy:
                raise ValueError("a model sharded by fsdp can only be copied")
        if share and (fsdp is not None or not copy):
            raise ValueError("share=True needs a whole model: fsdp's parameters are shards, and "
                             "copy=False already uses the model itself")
        param = next(model.parameters())
        self.device = param.device if device is None else torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # as tensors name it: "cuda" and "cuda:0" are not equal
            self.device = torch.device("cuda", torch.cuda.current_device())
        if not copy and self.device != param.device:
            raise ValueError("copy=False uses the model where it is: it can't take a device")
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
        self._shared = model if share else None
        if share:
            self.model = inference_copy(model, param_dtype, self.device, share=True)
        elif copy:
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
        can_page = dense and cuda == (attention == "flex")
        if paged and not can_page:
            raise ValueError("paged needs a model with only a kv cache, and on cuda flex attention (compile=True)")
        if not 0 <= expected_use <= 1:
            raise ValueError(f"expected_use {expected_use} is not between 0 and 1")
        if prefix_cache and not paged:
            raise ValueError("prefix_cache needs paged=True")
        self.paged, self._expected_use = paged, expected_use
        self._pages: Pages | None = None        # the prefix cache's, from one request to the next
        self._plan = plan
        if speculate is not None and (speculate < 1 or not dense or paged):
            raise ValueError("speculate needs a number from 1, a model with only a kv cache, and paged=False")
        self._guesses, self._hot = speculate or 0, False
        # (a wide step also writes the keys of guesses that turn out wrong)
        self._capacity = max_len + self._guesses
        self._spare = spare
        self.max_slots, self._page_count = self._plan_memory(plan, max_slots, verbose)
        if prefix_cache:
            self._pages = Pages(self._page_count)
        fixed = compile or cuda_graphs
        self.runner = Runner(
            self.model, plan, self.max_slots, self._capacity, self.device, dtype,
            autocast=autocast, flex=attention == "flex", compile=compile,
            cuda_graphs=cuda_graphs, need_graphs=need_graphs,
            # a size takes a second to compile for a dense model, a minute for
            # one with many kinds of layer
            sizes=_batch_sizes(self.max_slots, fixed, None if dense else 4),
            pages=self._page_count, guesses=speculate,
        )
        self._compile = compile
        self._warmup_seconds = 0.0
        self._asleep = False
        self._own_weights, self._weights_gone = copy and not share, False
        # torchure compiles parts of kimi's and inkling2's prefill for each shape
        # it meets, so give them few
        self._fixed_prefill = cuda and not dense
        # called with (request, sample, token) for every token, in order and before
        # its rollout is returned; from `step`, so it should be quick
        self.on_token: Callable[[int, int, int], None] | None = None
        self._running = False       # from the first request until the last has finished
        self._streaming = False     # and they came from generate or stream, not submit
        self._next = 0
        self._stats = _Stats()
        self._reset()

    # setup

    def _plan_memory(self, plan, max_slots: int | str, verbose: bool) -> tuple[int, int | None]:
        """slots, and pages if paged, checked against free memory before allocating any."""
        vocab = self.model.lm_head.weight.shape[0]
        # cache, plus logits, sampler workspace and the recorded tokens
        per_slot = slot_bytes(plan, self._capacity, self.dtype) + vocab * 16 + self.max_len * 8
        auto = max_slots == "auto"
        if not auto and (not isinstance(max_slots, int) or max_slots < 1):
            raise ValueError(f"max_slots {max_slots!r} must be a positive int or 'auto'")
        if self.device.type != "cuda":
            slots = 16 if auto else max_slots
            if verbose:
                print(f"ummm: {slots} slots x {self.max_len} tokens, {per_slot * slots / GIB:.2f} GiB")
            per_slot = -(-self.max_len // BLOCK)
            return slots, (slots + 1) * per_slot + 1 if self.paged else None
        free, total = torch.cuda.mem_get_info(self.device)
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        tokens = PREFILL_TOKENS if auto else max_slots * self.max_len
        room = max(0, free - self._spare - _reserve(total, tokens))
        if self.paged:
            return self._plan_pages(plan, max_slots, room, vocab, verbose)
        fits = room // per_slot
        if auto and fits < 1:
            fits = _few_slots(free - self._spare, total, per_slot, self.max_len)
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
        if max_slots == "auto":
            slots = min(slots, max(1, (room - least * page) // beside))
            if slots > 8:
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
        self._rouse()
        self._follow()
        if self._compile and not self.runner.warm:
            with self._on_device():
                self._warmup_seconds = self.runner.warmup()
        return self._warmup_seconds

    def sleep(self, weights: bool = False) -> None:
        """
        give the cache's memory back, for training between two batches of rollouts.
        `wake`, or the next request, takes it again and records the cuda graphs anew.

        weights: give the engine's copy of the weights back too. they are not saved:
        `refresh_weights` has to bring new ones before anything runs.
        """
        self._idle("sleep")
        if weights and not self._own_weights:
            raise ValueError("these weights are not the engine's own copy, so it can't drop them")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if not self._asleep:
            self._forget_prefixes()
            self.runner.free()
            self._asleep = True
        if weights:
            self._weights_gone = True
            for p in self.model.parameters():
                p.data.untyped_storage().resize_(0)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def wake(self) -> float:
        """after `sleep`: ready to generate again; returns seconds. free the memory first."""
        self._idle("wake")
        began = time.perf_counter()
        self.warmup()
        return time.perf_counter() - began

    def _rouse(self) -> None:
        if self._weights_gone:
            raise RuntimeError("the engine gave its weights back in sleep(weights=True): "
                               "refresh_weights first")
        if self._asleep:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()    # what training left in pieces
            self.runner.allocate()
            self._asleep = False

    def refresh_weights(self, source=None, live: bool = False) -> None:
        """
        take new weights, after an optimizer step: from the live module, from
        the trainer's FSDP object (collective), or from (name, tensor) pairs.
        an engine that shares its weights has them already: this only counts
        the version that rollouts carry.

        live: also while requests run. they go on from the cache the old weights left,
        and carry the version they end with; each logprob is still the one its token was
        drawn with.
        """
        if not live:
            self._idle("refresh weights")
        self._forget_prefixes()
        if self._shared is not None:
            if source is not None and source is not self._shared:
                raise ValueError("this engine shares another model's weights: writing new ones "
                                 "would change the trainer's")
            self._follow()
        elif source is None:
            raise ValueError("refresh_weights needs a source, unless the engine was made with share=True")
        else:
            if self._weights_gone:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()    # or they pin the large blocks training left
                try:
                    for p in self.model.parameters():
                        p.data.untyped_storage().resize_(p.numel() * p.element_size())
                    refresh(self.model, source, self._param_dtype)
                except BaseException:
                    for p in self.model.parameters():
                        p.data.untyped_storage().resize_(0)
                    raise
                self._weights_gone = False
            else:
                refresh(self.model, source, self._param_dtype)
        self.weight_version += 1

    def _forget_prefixes(self) -> None:
        if self._pages is not None:
            self._pages.forget()

    def _follow(self) -> None:
        if self._shared is not None and realias(self.model, self._shared):
            # recorded graphs hold addresses: record them again
            self.runner.forget()

    def _idle(self, what: str) -> None:
        if self._running:
            raise RuntimeError(f"can't {what} while requests are running")

    # generation, for a known list of requests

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

    def _run(self, requests: list[Request]) -> Iterator[Rollout]:
        self._idle("start another generate")
        self._begin()
        self._streaming = True
        try:
            self._scheduler.jobs.extend(Job(i, r) for i, r in enumerate(requests))
            while self.busy:
                yield from self._tick()
        finally:
            # also when the caller abandons the iterator, or on an error
            self._end()

    # generation, for requests that come and go

    def submit(self, request: Request | Handoff) -> int:
        """
        queue a request, also while others are running; returns its id, which
        its rollouts carry as `request`. nothing runs until `step`:

            engine.submit(request)
            while engine.busy:
                for rollout in engine.step(): ...

        or a prompt another engine has computed (`prefill`). the tokens of a
        request don't depend on when it came, up to rounding in the logits. an
        engine belongs to one thread: submit from the one that calls step.
        """
        handoff = request if isinstance(request, Handoff) else None
        if handoff is not None:
            request = handoff.request
        index = self._next
        self._check(index, request)
        if handoff is not None:
            self._check_handoff(index, handoff)
        if self._streaming:
            raise RuntimeError("can't submit while generate or stream is running")
        if not self._running:
            self._begin()
        self._next += 1
        self._scheduler.jobs.append(Job(index, request, handoff=handoff))
        return index

    def step(self) -> list[Rollout]:
        """
        one turn of the loop: a prefill or one token for every busy slot.
        returns the rollouts found to have finished, a step or two late.
        """
        if self._streaming:
            raise RuntimeError("can't step while generate or stream is running")
        if not self._running:
            return []
        try:
            out = self._tick()
        except BaseException:
            self._end()
            raise
        if not self.busy:
            self._end()
        return out

    def cancel(self, request: int) -> None:
        """drop a submitted request: no more rollouts of it are returned."""
        if self._streaming or not self._running:
            return
        for slots, *_ in self._done:
            for s in slots:
                s.job.cancelled |= s.job.index == request
        if slots := self._scheduler.cancel(request):
            self.runner.active[torch.tensor(slots, device=self.device)] = False
        if not self.busy:
            self._end()

    @property
    def busy(self) -> bool:
        """whether there is anything for `step` to do."""
        return self._running and (self._scheduler.busy or bool(self._done))

    @property
    def waiting(self) -> int:
        """samples that have no slot yet."""
        s = self._scheduler
        return sum(job.waiting for job in tuple(s.jobs)) + len(s.parked)

    @property
    def running(self) -> int:
        """samples that have one."""
        return len(self._scheduler.live)

    def prefill(self, requests: Sequence[Request]) -> list[Handoff]:
        """
        only compute the prompts, for another engine to `submit`. the prompt has
        to fit in max_len here, prompt + completion there. on cuda the results
        may still be being computed: synchronize before using another gpu.
        """
        if self.paged:
            raise ValueError("a paged engine can't prefill for others: use a plain one")
        for i, request in enumerate(requests):
            self._check(i, request, prompt_only=True)
        self._idle("prefill for another engine")
        self._rouse()
        self._follow()
        out: dict[int, Handoff] = {}
        order = [(i, r) for i, r in enumerate(requests)]
        with self._on_device():
            for batch, width in self._batches(order, lambda item: len(item[1].prompt_ids)):
                rows = torch.arange(len(batch), device=self.device)
                logits = self._compute([r.prompt_ids for _, r in batch], width, rows, rows)
                for row, (i, r) in enumerate(batch):
                    out[i] = Handoff(r, self.runner.store.save(row, len(r.prompt_ids)),
                                     logits[row].clone(), self.weight_version)
            self.runner.length.zero_()
        return [out[i] for i in range(len(requests))]

    def _check(self, i: int, r: Request, prompt_only: bool = False) -> None:
        if not len(r.prompt_ids):
            raise ValueError(f"request {i}: empty prompt")
        limits = r.limits
        if r.n < 1 or min(limits, default=0) < 1:
            raise ValueError(f"request {i}: n and max_new_tokens must be at least 1")
        if len(limits) != r.n:
            raise ValueError(f"request {i}: {len(limits)} values of max_new_tokens for n={r.n}")
        total = len(r.prompt_ids) + (0 if prompt_only else max(limits))
        if total > self.max_len:
            what = f"prompt ({len(r.prompt_ids)})" + (
                "" if prompt_only else f" + max_new_tokens ({max(limits)}) = {total}")
            raise ValueError(f"request {i}: {what} exceeds max_len={self.max_len}")
        if min(r.prompt_ids) < 0 or max(r.prompt_ids) >= self.runner.vocab:
            raise ValueError(f"request {i}: a prompt id is outside the vocabulary")
        if r.stop_ids is not None:
            self._stops(r.stop_ids)

    def _check_handoff(self, i: int, h: Handoff) -> None:
        if h.weight_version != self.weight_version:
            raise ValueError(f"request {i}: its prompt was computed with weights {h.weight_version}, "
                             f"this engine has {self.weight_version}")
        want = [*slot_shapes(self._plan, len(h.request.prompt_ids), self.dtype), (self.runner.vocab,)]
        if [tuple(t.shape) for t in h.tensors] != want:
            raise ValueError(f"request {i}: its prompt was computed by a different model")

    # the loop

    def _on_device(self):
        """events and streams belong to the current gpu, which may not be this engine's."""
        cuda = self.device.type == "cuda"
        return torch.cuda.device(self.device) if cuda else contextlib.nullcontext()

    def _reset(self) -> None:
        pages = self._pages
        if pages is not None:
            pages.release()
        elif self.paged:
            pages = Pages(self._page_count)
        self._scheduler = Scheduler(self.max_slots, self.runner.sizes, self.max_len, pages,
                                    self._expected_use)
        # (look, which slots were active; for on_token also who had them, and their last tokens)
        self._flags: deque[tuple[int, dict[int, Live], int, _HostCopy]] = deque()
        self._hot = False
        # (who finished, their tokens; for the prefix cache also Pages.taken of their pages)
        self._done: deque[tuple[list[Live], _HostCopy, list[list[int]]]] = deque()

    def _begin(self) -> None:
        self.warmup()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._reset()
        self._stats = _Stats()
        self._began = time.perf_counter()
        self._running = True

    def _end(self) -> None:
        self.runner.active.zero_()
        self.runner.length.zero_()
        self._reset()
        self._running = self._streaming = False
        stats = self._stats
        stats.seconds = time.perf_counter() - self._began
        stats.prefill_seconds = sum(
            t if isinstance(t, float) else _elapsed(*t) for t in stats.timers)
        stats.timers.clear()

    def _tick(self) -> list[Rollout]:
        s, flags, done, out = self._scheduler, self._flags, self._done, []
        limit = MAX_IN_FLIGHT if self.device.type == "cuda" else CPU_IN_FLIGHT
        with self._on_device():
            if s.busy:
                while found := s.unpark():
                    self._unpark(*found)
                if s.should_admit():
                    self._admit()
                else:
                    if s.pages is not None:
                        self._grow()
                    if moves := s.compact():
                        src, dst, extent = moves
                        self.runner.move(torch.tensor(src, device=self.device),
                                         torch.tensor(dst, device=self.device), extent)
                    self._step()
                # (also after an admission: a rollout can end on its first token)
                r, tell = self.runner, self.on_token is not None or self._guesses > 0
                more = () if not tell else (r.generated, r.pending) if not self._guesses else (
                    r.generated, r.speculator.recent, r.speculator.score)
                flags.append((s.looks, dict(s.live) if tell else {}, s.steps,
                              _HostCopy(r.active, *more)))
                s.looks += 1
            # always `limit` looks late, also when the answer is already there:
            # then the same requests make the same batches, run after run
            while len(flags) > limit or (flags and not s.live):
                look, held, steps, copy = flags.popleft()
                active, *last = copy.get()
                if self._guesses:
                    self._tell_wide(held, steps, *last)
                elif last:
                    self._tell(held, *last)
                self._collect(look, active)
            while done and (done[0][1].ready() or not s.live):
                out += self._finish(*done.popleft())
        return out

    def _step(self) -> None:
        s, stats = self._scheduler, self._stats
        n = s.size(max(s.live) + 1)
        wide = self._hot and self.runner.speculator.can(n)
        width = self._guesses + 1 if wide else 1
        held = [slot.held(s.steps + width) for slot in s.live.values()]
        params = {slot.job.request.sampling for slot in s.live.values()}
        filters = None if not any(p.is_filtered for p in params) else (
            "short" if all(p.is_short for p in params) else "full")
        if wide:
            self.runner.speculator.step(n, max(held), filters)
            stats.wide_steps += 1
        else:
            self.runner.step(n, min(max(held), self.max_len), filters)
            if self._guesses:
                self.runner.speculator.observed(n)
        s.steps += width
        stats.steps += 1
        stats.live_steps += len(s.live)
        stats.held_tokens += sum(held)
        if s.pages is not None:
            stats.used_pages += s.pages.used

    def _tell(self, held: dict[int, Live], generated: torch.Tensor, pending: torch.Tensor) -> None:
        """every look is at most one token after the one before, so none is missed."""
        generated, pending = generated.tolist(), pending.tolist()
        for i, slot in held.items():
            if generated[i] > slot.told and not slot.job.cancelled:
                assert generated[i] == slot.told + 1, "a token was never reported"
                slot.told += 1
                if self.on_token is not None:
                    self.on_token(slot.job.index, slot.sample, pending[i])

    def _tell_wide(self, held: dict[int, Live], steps: int, generated: torch.Tensor,
                   recent: torch.Tensor, score: torch.Tensor) -> None:
        """`_tell` when a step can be several tokens, and what follows from how many it was."""
        generated, recent, score = generated.tolist(), recent.tolist(), score.tolist()
        for i, slot in held.items():
            new = generated[i] - slot.told
            assert 0 <= new <= len(recent[i]), "a token was never reported"
            slot.told += new
            # the scheduler counted the most tokens it could have been
            slot.since = steps - (generated[i] - 1)
            if self.on_token is not None and not slot.job.cancelled:
                for token in recent[i][:new]:
                    self.on_token(slot.job.index, slot.sample, token)
        if held:
            self._hot = sum(score[i] for i in held) / len(held) >= WORTH

    def _collect(self, look: int, active: torch.Tensor) -> None:
        """free the slots that had finished at `look`, and start copying out their tokens."""
        slots, ended = self._scheduler.collect(look, active.tolist())
        if slots:
            index, r = torch.tensor(slots, device=self.device), self.runner
            # queued before any later prefill into these slots, so it reads theirs
            taken = [] if self._pages is None else [
                [self._pages.taken[p] for p in s.pages] for s in ended]
            self._done.append(
                (ended, _HostCopy(r.generated[index], r.tokens[index], r.logprobs[index]), taken))

    def _finish(self, slots: list[Live], copy: _HostCopy, taken: list[list[int]]) -> Iterator[Rollout]:
        counts, tokens, logprobs = copy.get()
        for row, (slot, count) in enumerate(zip(slots, counts.tolist(), strict=True)):
            self._stats.output_tokens += count
            if slot.job.cancelled:
                continue
            request = slot.job.request
            out = tokens[row, :count].tolist()
            if self._pages is not None and slot.job.version == self.weight_version:
                # (the last token was never an input: it is not in the cache)
                self._pages.remember(page_keys([*request.prompt_ids, *out[:-1]], BLOCK),
                                     slot.pages, taken[row])
            stops = self.stop_ids if request.stop_ids is None else request.stop_ids
            yield Rollout(
                slot.job.index, slot.sample, list(request.prompt_ids), out,
                logprobs[row, :count].tolist(), "stop" if out[-1] in stops else "length",
                self.weight_version, request.sampling.temperature or 1.0,
            )

    # pages

    def _map(self, entries: list[Entry]) -> None:
        if entries:
            slot, nth, page = torch.tensor(entries, device=self.device).T
            self.runner.store.table[slot, nth] = page

    def _grow(self) -> None:
        s = self._scheduler
        leaving, entries = s.grow()
        for i, slot in leaving:
            cache = self.runner.store.save(torch.tensor(slot.pages, device=self.device))
            s.parked.append(Parked(slot, s.steps - slot.since, self.runner.save(i), cache))
            self._stats.parked += 1
        self._map(entries)

    def _unpark(self, p: Parked, i: int, entries: list[Entry]) -> None:
        self.runner.store.restore(p.cache, torch.tensor(p.slot.pages, device=self.device))
        self.runner.restore(p.state, i)
        self._map(entries)

    # admission

    def _admit(self) -> None:
        timer = _timer(self.device)
        fresh = []
        for job, slots in self._scheduler.place():
            if job.handoff is not None and job.saved is None:
                self._load(job)
            if job.saved is not None:
                self._resume(job, slots)
            else:
                fresh.append((job, slots))
        if self._pages is not None:
            for job, _ in fresh:
                job.keys = page_keys(job.request.prompt_ids, BLOCK)
                # (one token at least has to be computed, for its logits)
                job.cached = self._pages.find(job.keys[: (job.tokens - 1) // BLOCK])
                self._stats.cached_tokens += job.past
        # apart: a prefill where nothing is cached has the faster attention
        for some in ([i for i in fresh if not i[0].cached], [i for i in fresh if i[0].cached]):
            for batch, width in self._batches(some, lambda item: item[0].tokens - item[0].past,
                                              lambda item: item[0].past):
                self._prefill(batch, width)
                self._stats.prefill_tokens += sum(job.tokens - job.past for job, _ in batch)
        self._stats.timers.append(timer())

    def _batches(self, items: list, length, past=lambda item: 0) -> Iterator[tuple[list, int]]:
        """
        (items that share a prefill, its width): neighbours in length, for less padding.
        past: tokens of an item that are cached, which its prefill still has to read.
        """
        items = sorted(items, key=length)
        while items:
            batch = [items.pop()]       # the longest sets the width
            width = self._width(length(batch[0]))
            most = past(batch[0])
            while items and self._fits_batch(len(batch) + 1, length(items[-1]), length(batch[0])):
                most = max(most, past(items[-1]))
                if most and (len(batch) + 1) * (most + width) > PREFILL_TOKENS:
                    break
                batch.append(items.pop())
            yield batch, width

    def _fits_batch(self, rows: int, shortest: int, longest: int) -> bool:
        """
        whether prompts of these lengths should share a prefill: at most half of a
        row is padding, unless the batch has the least width there is anyway.
        """
        width = self._width(longest)
        return (rows <= self.max_slots and rows * width <= PREFILL_TOKENS
                and width <= max(self._width(1), 2 * shortest))

    def _width(self, longest: int) -> int:
        if self._fixed_prefill:
            return min(max(128, 1 << (longest - 1).bit_length()), self.max_len)
        return min(-(-longest // 64) * 64, self.max_len)

    def _compute(self, prompts: list[Sequence[int]], width: int, src: torch.Tensor,
                 dst: torch.Tensor, pages: torch.Tensor | None = None,
                 cached: Sequence[list[int]] = ()) -> torch.Tensor:
        """
        run prompts, row src[i] into slot dst[i]; returns each row's last logits.
        cached: the pages of what comes before each prompt here, if any has some.
        """
        rows = len(prompts)
        padded = 1 << (rows - 1).bit_length() if self._fixed_prefill else rows
        ids = torch.zeros(padded, width, dtype=torch.long)
        count = torch.ones(padded, dtype=torch.long)
        for row, prompt in enumerate(prompts):
            ids[row, : len(prompt)] = torch.as_tensor(prompt)
            count[row] = len(prompt)
        past = prefix = None
        if any(cached):
            most = max(map(len, cached))
            past = torch.tensor([len(c) * BLOCK for c in cached], device=self.device)
            prefix = torch.tensor([[*c, *[0] * (most - len(c))] for c in cached], device=self.device)
        logits, biased = self.runner.prefill(
            ids.to(self.device), count.to(self.device), src, dst, pages, past, prefix)
        # attention with a bias compiles for each shape it meets: use few
        self._fixed_prefill |= biased and self.device.type == "cuda"
        return logits

    def _prefill(self, batch: list[tuple[Job, list[int]]], width: int) -> None:
        s = self._scheduler
        src = [row for row, (_, slots) in enumerate(batch) for _ in slots]
        dst = [slot for _, slots in batch for slot in slots]
        pages, kept = None, {}
        if s.pages is not None:
            writes, table = [], []
            for row, (job, slots) in enumerate(batch):
                full, rest = divmod(job.tokens, BLOCK)
                have = len(job.cached)
                prompt = job.cached + s.pages.take(full + bool(rest and job.waiting) - have)
                entries, own = s.share_prompt(job, prompt, slots)
                table += entries
                writes += [(row, nth - have, page) for nth, page in (*enumerate(prompt), *own)
                           if nth >= have]
                if job.waiting:
                    kept[row] = prompt
                else:
                    s.pages.drop(prompt)    # the slots hold them now
            self._map(table)
            pages = torch.tensor(writes, device=self.device).T
        index = torch.tensor(dst, device=self.device)
        logits = self._compute([job.request.prompt_ids[job.past :] for job, _ in batch], width,
                               torch.tensor(src, device=self.device), index, pages,
                               [job.cached for job, _ in batch])
        if self._pages is not None:
            for job, slots in batch:
                self._pages.remember(job.keys, s.live[slots[0]].pages)
        for row, (job, slots) in enumerate(batch):
            job.version = self.weight_version
            if job.waiting:
                job.saved = (kept[row] if s.pages is not None else
                             self.runner.store.save(slots[0], job.tokens), logits[row].clone())
        self._start([(job, job.placed - len(slots) + k) for job, slots in batch
                     for k in range(len(slots))], index)

    def _load(self, job: Job) -> None:
        """bring in a prompt that another engine computed."""
        s, h = self._scheduler, job.handoff.to(self.device)
        state = h.state
        if s.pages is not None:
            state = s.pages.take(-(-job.tokens // BLOCK))
            self.runner.store.load(h.state, torch.tensor(state, device=self.device))
        job.saved, job.handoff, job.version = (state, h.logits), None, h.weight_version

    def _resume(self, job: Job, slots: list[int]) -> None:
        """place more samples of a prompt that is already computed."""
        s = self._scheduler
        index = torch.tensor(slots, device=self.device)
        state, logits = job.saved
        if s.pages is None:
            self.runner.store.restore(state, index, job.tokens)
        else:
            entries, own = s.share_prompt(job, state, slots)
            self._map(entries)
            if own:
                self.runner.store.copy(
                    torch.tensor([state[nth] for nth, _ in own], device=self.device),
                    torch.tensor([page for _, page in own], device=self.device))
        self.runner.logits[index] = logits.to(self.runner.logits.dtype)
        self.runner.length[index] = job.tokens
        self._start([(job, job.placed - len(slots) + k) for k in range(len(slots))], index)
        if not job.waiting:
            s.release(job)

    def _start(self, samples: list[tuple[Job, int]], index: torch.Tensor) -> None:
        def column(values, dtype=torch.long):
            return torch.tensor(values, dtype=dtype).to(self.device)

        requests = [job.request for job, _ in samples]
        params: list[SamplingParams] = [r.sampling for r in requests]
        stops = [self.stop_ids if r.stop_ids is None else self._stops(r.stop_ids) for r in requests]
        if self._guesses:
            self.runner.speculator.begin(index, [r.prompt_ids for r in requests])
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
        """of the last generate or stream, or since the engine last went from idle to busy."""
        s = self._stats
        steps = max(s.steps, 1)
        cuda = self.device.type == "cuda"
        return {
            "output_tokens": s.output_tokens,
            "prefill_tokens": s.prefill_tokens,
            "cached_tokens": s.cached_tokens,
            "seconds": s.seconds,
            "prefill_seconds": s.prefill_seconds,
            "output_tokens_per_second": s.output_tokens / s.seconds if s.seconds else 0.0,
            "steps": s.steps,
            "wide_steps": s.wide_steps,
            # busy slots, and cache entries in use, as a share of all of them
            "occupancy": s.live_steps / (steps * self.max_slots),
            "kv_utilization": (s.held_tokens / (steps * self.max_slots * self.max_len)
                               if self._page_count is None else
                               s.used_pages / (steps * (self._page_count - 1))),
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
