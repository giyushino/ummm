"""
who runs where: the queue, the busy slots and, if the cache is paged, its pages.

this only decides. it holds no model and touches no gpu; the engine carries out
what it returns, in the order it returns it. the same requests, submitted at
the same steps, always get the same decisions.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from ummm.attention import BLOCK
from ummm.handoff import Handoff
from ummm.pages import Pages
from ummm.request import Request


@dataclass(eq=False)
class Job:
    """a request with samples still to place."""
    index: int
    request: Request
    placed: int = 0
    # the prompt's state, computed by another engine
    handoff: Handoff | None = None
    # the state and logits after the prompt, kept when its samples don't all
    # fit at once: a live slot can't be copied, its state has moved on
    # (paged: the pages of the prompt instead of a copy)
    saved: tuple[list, torch.Tensor] | None = None
    cancelled: bool = False
    version: int = -1                                   # weights the prompt was computed with
    keys: list[bytes] = field(default_factory=list)     # (prefix cache) names of its full pages
    cached: list[int] = field(default_factory=list)     # and the pages that were there already

    @property
    def tokens(self) -> int:
        return len(self.request.prompt_ids)

    @property
    def past(self) -> int:
        """tokens that need no prefill."""
        return len(self.cached) * BLOCK

    @property
    def waiting(self) -> int:
        return self.request.n - self.placed


@dataclass(eq=False)
class Live:
    """what a busy slot is running."""
    job: Job
    sample: int
    since: int      # steps run before it was admitted
    look: int       # the first look at the active flags that is about it
    pages: list[int] = field(default_factory=list)
    told: int = 0   # tokens reported to Engine.on_token

    @property
    def age(self) -> tuple[int, int]:
        """smaller is older: first come, first served."""
        return self.job.index, self.sample

    def held(self, steps: int) -> int:
        """tokens in its cache once `steps` steps have run."""
        return self.job.tokens + steps - self.since


@dataclass(eq=False)
class Parked:
    """a rollout taken off the gpu for lack of pages. it holds none, so one can always return."""
    slot: Live
    ran: int
    state: list[torch.Tensor]
    cache: list[torch.Tensor]


# (slot, nth, page): the slot's nth page is that one
Entry = tuple[int, int, int]


class Scheduler:
    def __init__(self, slots: int, sizes: Sequence[int], max_len: int,
                 pages: Pages | None = None, expected_use: float = 0.5):
        self.slots, self.sizes, self.max_len = slots, sizes, max_len
        self.pages = pages
        self.expected_use = expected_use
        self.jobs: deque[Job] = deque()
        self.live: dict[int, Live] = {}
        self.parked: list[Parked] = []
        self.steps = 0      # decode steps launched
        self.looks = 0      # copies of the active flags taken

    # requests

    @property
    def busy(self) -> bool:
        return bool(self.jobs or self.live or self.parked)

    def cancel(self, index: int) -> list[int]:
        """forget a request; returns the slots it was running in."""
        for job in [j for j in self.jobs if j.index == index]:
            job.cancelled = True
            self.jobs.remove(job)
            self.release(job)
        for p in [p for p in self.parked if p.slot.job.index == index]:
            p.slot.job.cancelled = True
            self.parked.remove(p)
        slots = [i for i, s in self.live.items() if s.job.index == index]
        for i in slots:
            self._free(i).job.cancelled = True
        return slots

    def release(self, job: Job) -> None:
        """nothing more will start from this prompt."""
        if self.pages is not None and job.saved is not None:
            self.pages.drop(job.saved[0])
        job.saved = job.handoff = None

    def _free(self, i: int) -> Live:
        s = self.live.pop(i)
        if self.pages is not None:
            self.pages.drop(s.pages)
        return s

    # admission

    def should_admit(self) -> bool:
        """in groups: a prefill makes every live slot wait."""
        if not self.jobs:
            return False
        free = self._room()
        if not free:
            return False
        wanted = sum(job.waiting for job in self.jobs) if len(self.jobs) <= free else free
        return not self.live or free >= min(max(1, self.slots // 8), wanted)

    def place(self) -> list[tuple[Job, list[int]]]:
        """fill the free slots, lowest first, in request order: (job, its new slots)."""
        free = [i for i in range(self.slots) if i not in self.live][: self._room()]
        out = []
        while self.jobs and free:
            job = self.jobs[0]
            take = min(job.waiting, len(free))
            slots, free = free[:take], free[take:]
            for offset, slot in enumerate(slots):
                self.live[slot] = Live(job, job.placed + offset, self.steps, self.looks)
            job.placed += take
            out.append((job, slots))
            if job.waiting:
                break
            self.jobs.popleft()
        return out

    def share_prompt(self, job: Job, prompt: list[int],
                     slots: list[int]) -> tuple[list[Entry], list[tuple[int, int]]]:
        """
        give `slots` a prompt's full pages, and each its own copy of a last one
        that isn't full: (table entries, (nth, page) of those own pages).
        """
        full, rest = divmod(job.tokens, BLOCK)
        own = []
        for slot in slots:
            s = self.live[slot]
            s.pages = list(self.pages.share(prompt[:full]))
            if rest:
                s.pages += self.pages.take(1)
                own.append((full, s.pages[-1]))
        return self._entries(slots), own

    def _entries(self, slots: list[int]) -> list[Entry]:
        return [(slot, nth, page) for slot in slots for nth, page in enumerate(self.live[slot].pages)]

    def _expected(self, job: Job, sample: int, tokens: int) -> int:
        """pages a sample holding `tokens` will likely end with."""
        left = job.tokens + job.request.limits[sample] - tokens
        return -(-(tokens + int(self.expected_use * max(0, left))) // BLOCK)

    def _spare(self) -> int:
        """free pages, less what the live rollouts will likely grow into."""
        return self.pages.available - sum(
            max(0, self._expected(s.job, s.sample, s.held(self.steps)) - len(s.pages))
            for s in self.live.values())

    def _room(self) -> int:
        """how many samples from the queue there are slots (and pages) for."""
        slots, room = self.slots - len(self.live), 0
        if self.pages is None:
            return slots
        if self.parked or not slots:
            return 0        # (the parked were here first)
        spare = self._spare()
        for job in self.jobs:
            if job.saved is None:       # its full pages, and maybe a clean last one to copy
                spare -= job.tokens // BLOCK + 1
            n = 0
            while n < job.waiting and room < slots:
                need = self._expected(job, job.placed + n, job.tokens) - job.tokens // BLOCK
                if need > spare and (self.live or room):    # (the engine made sure of one)
                    return room
                n, room, spare = n + 1, room + 1, spare - need
            if n < job.waiting:
                break
        return room

    # running

    def size(self, slots: int) -> int:
        """the smallest batch size with room for `slots`."""
        return next(size for size in self.sizes if size >= slots)

    def collect(self, look: int, active: list[bool]) -> tuple[list[int], list[Live]]:
        """free the slots that had finished at `look`."""
        slots = [i for i, s in self.live.items() if s.look <= look and not active[i]]
        return slots, [self._free(i) for i in slots]

    def compact(self) -> tuple[list[int], list[int], int] | None:
        """
        with nothing left to admit, move the survivors into the smallest batch
        that holds them: (from, to, tokens to copy).
        """
        live = self.live
        if self.jobs or self.parked or not live:
            return None
        n = self.size(len(live))
        if n >= self.size(max(live) + 1):
            return None
        high = [i for i in live if i >= n]
        low = [i for i in range(n) if i not in live][: len(high)]
        # (a row that ended but has not been seen yet may hold less)
        extent = min(max(live[i].held(self.steps) for i in high), self.max_len)
        for src, dst in zip(high, low, strict=True):
            live[dst] = live.pop(src)
            live[dst].look = self.looks     # earlier flags are about dst's last occupant
        return high, low, extent

    def grow(self) -> tuple[list[tuple[int, Live]], list[Entry]]:
        """
        a page for every slot whose next token starts one; out of pages, the
        newest rollouts leave: (those to park, new table entries). their pages
        are free now but keep their contents until something new is launched.
        """
        out, entries = [], []
        for i in sorted(self.live, key=lambda i: self.live[i].age):
            s = self.live.get(i)
            if s is None:
                continue            # parked for an older one
            tokens = min(s.held(self.steps + 1), s.job.tokens + s.job.request.limits[s.sample])
            if tokens <= len(s.pages) * BLOCK:
                continue
            while not self.pages.available:
                newest = max(self.live, key=lambda j: self.live[j].age)
                entries = [e for e in entries if e[0] != newest]
                out.append((newest, self._free(newest)))
                if newest == i:
                    break
            else:
                s.pages += self.pages.take(1)
                entries.append((i, len(s.pages) - 1, s.pages[-1]))
        return out, entries

    def unpark(self) -> tuple[Parked, int, list[Entry]] | None:
        """the oldest parked rollout, the slot it returns to and its new pages, if there is room."""
        if not self.parked or len(self.live) == self.slots:
            return None
        p = min(self.parked, key=lambda p: p.slot.age)
        s = p.slot
        if self.live and self._spare() < self._expected(s.job, s.sample, s.job.tokens + p.ran):
            return None
        self.parked.remove(p)
        i = next(i for i in range(self.slots) if i not in self.live)
        s.pages = self.pages.take(len(s.pages))
        s.since, s.look = self.steps - p.ran, self.looks
        self.live[i] = s
        return p, i, self._entries([i])
