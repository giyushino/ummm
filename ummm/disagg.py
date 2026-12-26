"""
prefill on some gpus, decode on others: a long prompt then never makes running
rollouts wait. one process, one thread per engine.

    requests -> prefill engines -> Handoff -> decode engine with the least to do

for live traffic with long prompts. for a batch that is all there from the
start (grpo) one full engine per gpu is simpler, and nothing sits idle when
prompts and completions don't cost the same.
"""

import contextvars
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Self

import torch

from ummm.engine import Engine
from ummm.handoff import Handoff, _copy_stream
from ummm.request import Request, Rollout

# batches a prefill gpu has queued: with one, it would idle while the cpu
# hands the last one over
PREFILL_IN_FLIGHT = 2


@dataclass(eq=False)
class _Decoder:
    engine: Engine
    # (id, prompt), or (id, None) to cancel
    inbox: deque[tuple[int, Handoff | None]] = field(default_factory=deque)
    waiting: int = 0        # as the engine last said
    running: int = 0
    idle: bool = True

    @property
    def queued(self) -> int:
        """samples without a slot."""
        return self.waiting + sum(h.request.n for _, h in self.inbox if h is not None)


class Disaggregated:
    """the interface of Engine. unlike an Engine it can be used from any thread."""

    def __init__(self, prefill: Sequence[Engine], decode: Sequence[Engine],
                 max_waiting: int | None = None):
        """
        prefill      plain engines, compile=False. max_slots is the most prompts
                     in one batch, max_len the longest prompt
        decode       engines of the same model and dtype, paged or not
        max_waiting  samples that may wait for a decode slot with their prompt
                     computed, before prefill pauses: they take memory on the
                     prefill gpu. default: a quarter of the decode slots
        """
        if not prefill or not decode:
            raise ValueError("needs at least one prefill and one decode engine")
        engines = [*prefill, *decode]
        if len({id(e) for e in engines}) < len(engines):
            raise ValueError("an engine is listed twice")
        if any(e.paged for e in prefill):
            raise ValueError("a prefill engine can't be paged")
        if len({e.weight_version for e in engines}) > 1:
            raise ValueError("the engines have refreshed their weights a different number of times")
        self._engines = engines
        self._shortest = (min(prefill, key=lambda e: e.max_len), min(decode, key=lambda e: e.max_len))
        self._decoders = [_Decoder(e) for e in decode]
        self._max_waiting = max_waiting or max(1, sum(e.max_slots for e in decode) // 4)
        self._changed = threading.Condition()       # guards everything below, and the decoders
        self._queue: deque[tuple[int, Request]] = deque()
        self._left: dict[int, int] = {}             # id -> samples not returned yet
        self._out: deque[Rollout] = deque()
        self._next = 0
        self._prefilling = 0                        # prefill threads with work
        self._short_skips = 0
        self._streaming = False
        self._error: BaseException | None = None
        self._closed = False
        self.warmup()
        # in a copy of our context: torch.compile's settings are part of it, and
        # a new thread would start from the defaults
        self._threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(self._guard, run, e),
                             daemon=True)
            for run, engines in ((self._run_prefill, prefill), (self._run_decode, self._decoders))
            for e in engines
        ]
        for thread in self._threads:
            thread.start()

    # the interface

    def warmup(self) -> float:
        return sum(d.engine.warmup() for d in self._decoders)

    def generate(self, requests: Sequence[Request]) -> list[Rollout]:
        """every sample of every request, in request then sample order."""
        return sorted(self.stream(requests), key=lambda r: (r.request, r.sample))

    def stream(self, requests: Sequence[Request]) -> Iterator[Rollout]:
        """rollouts as they finish. stopping early drops what is unfinished."""
        requests = list(requests)
        for i, request in enumerate(requests):
            self._check(i, request)
        return self._stream(requests)

    def _stream(self, requests: list[Request]) -> Iterator[Rollout]:
        with self._changed:
            if self._left or self._streaming:
                raise RuntimeError("can't start another generate while requests are running")
            self._streaming = True
        ids: dict[int, int] = {}
        try:
            for i, request in enumerate(requests):
                ids[self._submit(request)] = i
            while self.busy:
                for r in self._take(None):
                    yield replace(r, request=ids[r.request])
        finally:
            for i in ids:
                self.cancel(i)
            with self._changed:
                self._streaming = False

    def submit(self, request: Request) -> int:
        """queue a request; returns the id its rollouts carry as `request`."""
        with self._changed:
            if self._streaming:
                raise RuntimeError("can't submit while generate or stream is running")
            self._check(self._next, request)
            return self._submit_locked(request)

    def step(self, timeout: float | None = 0.05) -> list[Rollout]:
        """
        the rollouts that finished, waiting up to `timeout` seconds for one
        (None: as long as it takes). the engines run whether or not it is called.
        """
        if self._streaming:
            raise RuntimeError("can't step while generate or stream is running")
        return self._take(timeout)

    def cancel(self, request: int) -> None:
        """drop a request: no more rollouts of it are returned."""
        with self._changed:
            if self._left.pop(request, None) is None:
                return
            self._queue = deque(item for item in self._queue if item[0] != request)
            self._out = deque(r for r in self._out if r.request != request)
            for d in self._decoders:    # (whichever has it)
                d.inbox.append((request, None))
            self._changed.notify_all()

    @property
    def busy(self) -> bool:
        """whether there are rollouts still to come."""
        return bool(self._left)

    def refresh_weights(self, source) -> None:
        """new weights for every engine (Engine.refresh_weights)."""
        with self._changed:
            self._raise()
            if self._left or self._streaming:
                raise RuntimeError("can't refresh weights while requests are running")
        source = source if hasattr(source, "named_parameters") or hasattr(source, "full_params") \
            else dict(source)       # it is read once per engine
        with self._changed:
            self._raise()
            if self._left or self._streaming:
                raise RuntimeError("can't refresh weights while requests are running")
            # what was cancelled may still be on its way out
            self._changed.wait_for(lambda: self._error or self._closed or not self._working())
            self._raise()
            for e in self._engines:
                e.refresh_weights(source)

    def close(self) -> None:
        """stop the threads. the engines can be used on their own again."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        for thread in self._threads:
            thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # inside

    def _check(self, i: int, request: Request) -> None:
        prefill, decode = self._shortest
        decode._check(i, request)
        prefill._check(i, request, prompt_only=True)

    def _raise(self) -> None:
        if self._error is not None:
            raise RuntimeError("an engine failed, so none of them run any more") from self._error
        if self._closed:
            raise RuntimeError("closed")

    def _submit(self, request: Request) -> int:
        with self._changed:
            return self._submit_locked(request)

    def _submit_locked(self, request: Request) -> int:
        self._raise()
        index = self._next
        self._next += 1
        self._left[index] = request.n
        self._queue.append((index, request))
        self._changed.notify_all()
        return index

    def _take(self, timeout: float | None) -> list[Rollout]:
        with self._changed:
            self._changed.wait_for(
                lambda: self._out or self._error or self._closed or not self._left, timeout)
            self._raise()
            out, self._out = list(self._out), deque()
            for r in out:
                self._left[r.request] -= 1
                if not self._left[r.request]:
                    del self._left[r.request]
        return out

    def _working(self) -> bool:
        return bool(self._queue or self._prefilling
                    or any(d.inbox or not d.idle for d in self._decoders))

    def _guard(self, run, engine) -> None:
        try:
            run(engine)
        except BaseException as error:      # noqa: BLE001 (raised again in the caller's thread)
            with self._changed:
                self._error = self._error or error
                self._changed.notify_all()

    def _run_prefill(self, engine: Engine) -> None:
        if engine.device.type == 'cuda':
            torch.cuda.set_device(engine.device)
        in_flight: deque[torch.cuda.Event] = deque()

        def ready() -> bool:
            return bool(self._queue) and sum(d.queued for d in self._decoders) < self._max_waiting

        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._error or ready())
                if self._closed or self._error:
                    return
                batch = self._next_batch(engine) if ready() else []
                if batch:
                    self._prefilling += 1
            if not batch:
                continue
            # bound prefill GPU queue depth without stalling transfer of completed batches
            if len(in_flight) >= PREFILL_IN_FLIGHT:
                in_flight.popleft().synchronize()
            made = engine.prefill([r for _, r in batch])
            if engine.device.type == "cuda":
                # Handoff.to copies on this stream: only once the prompts are computed
                computed = torch.cuda.current_stream(engine.device).record_event()
                _copy_stream(engine.device).wait_event(computed)
                in_flight.append(computed)
            # queue handoffs immediately on prefill GPU (keeps paged decode GPU VRAM free)
            with self._changed:
                for (index, _), handoff in zip(batch, made, strict=True):
                    if index in self._left:
                        target = min(
                            self._decoders,
                            key=lambda d: (d.queued + d.running) / d.engine.max_slots,
                        )
                        target.inbox.append((index, handoff))
                self._prefilling -= 1
                self._changed.notify_all()
            del made

    def _next_batch(self, engine: Engine) -> list[tuple[int, Request]]:
        """
        group queued prompts of similar length (Engine._fits_batch) so short
        prompts never get padded to a long prompt's width. if shorter prompts wait
        behind a long one, let up to 2 short batches go first (bounded fairness).
        """
        if not self._queue:
            return []
        first_len = len(self._queue[0][1].prompt_ids)
        pick = 0
        if first_len > 1024 and self._short_skips < 2:
            for idx, (_, req) in enumerate(self._queue):
                if len(req.prompt_ids) * 2 < first_len:
                    pick = idx
                    self._short_skips += 1
                    break
            else:
                self._short_skips = 0
        else:
            self._short_skips = 0

        items = list(self._queue)
        anchor = items.pop(pick)
        batch = [anchor]
        lo = hi = len(anchor[1].prompt_ids)
        rest = []
        for item in items:
            n = len(item[1].prompt_ids)
            if engine._fits_batch(len(batch) + 1, min(lo, n), max(hi, n)):
                batch.append(item)
                lo, hi = min(lo, n), max(hi, n)
            else:
                rest.append(item)
        self._queue = deque(rest)
        return batch

    def _run_decode(self, d: _Decoder) -> None:
        engine, ids = d.engine, {}      # the engine's id -> [ours, samples left]
        if engine.device.type == 'cuda':
            torch.cuda.set_device(engine.device)
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._closed or self._error or d.inbox or engine.busy)
                if self._closed or self._error:
                    break
                items = list(d.inbox)
                d.inbox.clear()
                d.idle = False
                # counted until the engine has them
                d.waiting += sum(h.request.n for _, h in items if h is not None)
            for index, handoff in items:
                if handoff is not None:
                    ids[engine.submit(handoff)] = [index, handoff.request.n]
                else:
                    for e in [e for e, entry in ids.items() if entry[0] == index]:
                        engine.cancel(e)
                        del ids[e]
            items = handoff = None      # (or the last prompts' memory stays taken)
            out = engine.step()
            with self._changed:
                before = d.waiting, d.idle
                d.waiting, d.running, d.idle = engine.waiting, engine.running, not engine.busy
                for r in out:
                    entry = ids.get(r.request)
                    if entry is None:
                        continue
                    if entry[0] in self._left:
                        self._out.append(replace(r, request=entry[0]))
                    entry[1] -= 1
                    if entry[1] <= 0:
                        del ids[r.request]
                if d.idle:
                    ids.clear()
                if out or (d.waiting, d.idle) != before:
                    self._changed.notify_all()
        for e in ids:
            engine.cancel(e)
