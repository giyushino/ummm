"""
the device side of the engine: prefill, the decode step, and everything the
step needs, kept in tensors that never move.

a slot's whole life is on the device: its pending token, length, budget, stop
ids, random stream, and the tokens it has produced. a step reads and writes
only those, so it takes no inputs and returns nothing. that is what makes one
recorded cuda graph per batch size enough, and it leaves the cpu nothing to do
between steps but ask, a little late, which slots have finished.
"""

import time
import warnings
from contextlib import nullcontext

import torch

from torchure.models.decode_state import KVSpec
from torchure.models.moe import allow_compiled_graphs
from ummm.sampler import sample, sample_short, uniform
from ummm.slots import Decode, PagedStore, Prefill, SlotStore
from ummm.speculate import Speculator

MAX_STOPS = 8
FILTERS = {"short": sample_short, "full": sample}
# (rows, width) pairs that a prefill compiled for each shape may meet: both are powers of 2
PREFILL_SHAPES = 32
# compiled graphs that all the engines of this process may need. they share the
# models' code, and torch's limit is per piece of code
_graphs = 0


def _allow_graphs(more: int) -> None:
    global _graphs
    _graphs += more
    allow_compiled_graphs(_graphs)


class Runner:
    def __init__(self, model, plan, slots: int, capacity: int, device: torch.device,
                 dtype: torch.dtype, *, autocast: bool, flex: bool, compile: bool,
                 cuda_graphs: bool, need_graphs: bool, sizes: tuple[int, ...],
                 pages: int | None = None, guesses: int | None = None):
        self.model, self.device = model, device
        self.slots, self.capacity = slots, capacity
        self.autocast, self.flex = autocast, flex
        self.compile, self.cuda_graphs, self.need_graphs = compile, cuda_graphs, need_graphs
        self.sizes = sizes              # batch sizes a step can have, ascending
        self.store = (SlotStore(plan, slots, capacity, device, dtype) if pages is None
                      else PagedStore(plan, slots, capacity, pages, device, dtype))
        self.vocab = model.lm_head.weight.shape[0]

        def zeros(*shape, dtype=torch.long):
            return torch.zeros(slots, *shape, dtype=dtype, device=device)

        self.pending = zeros()          # sampled, not in the cache yet
        self.length = zeros()           # tokens in the cache
        self.active = zeros(dtype=torch.bool)
        self.generated = zeros()
        self.budget = zeros()
        self.key = zeros()
        self.temperature = zeros(dtype=torch.float32)
        self.top_k = zeros()
        self.top_p = zeros(dtype=torch.float32)
        self.stops = zeros(MAX_STOPS)
        self.tokens = zeros(capacity, dtype=torch.int32)
        self.logprobs = zeros(capacity, dtype=torch.float32)
        self.logits = zeros(self.vocab, dtype=dtype if model.logit_softcap is None else torch.float32)
        self._per_slot = [
            self.pending, self.length, self.active, self.generated, self.budget, self.key,
            self.temperature, self.top_k, self.top_p, self.stops, self.tokens, self.logprobs,
            self.logits,
        ]
        self.rows = torch.arange(slots, device=device)
        self.steps: dict[int, Decode] = {}
        self.graphs: dict[int, tuple] = {}
        self.filter_graphs: dict[tuple[int, str], torch.cuda.CUDAGraph] = {}
        self._pool = None
        # what graphs are recorded on. warmup runs steps on it first, so that cublas is set
        # up there: on a gpu other than the first, recording fails on a fresh stream
        self._stream = torch.cuda.Stream(device) if cuda_graphs else None
        self.warm = False
        self._compiled = False          # inside a step that should run compiled blocks
        self._sample = sample
        if device.type == "cuda" and not all(
                isinstance(spec, KVSpec) for visit in plan for spec in visit.values()):
            _allow_graphs(PREFILL_SHAPES)       # torchure compiles parts of these also when we don't
        self.speculator = None if guesses is None else Speculator(self, guesses)
        if compile:
            self._compile_blocks()
            self._sample = torch.compile(sample, dynamic=False)

    # compile

    def _units(self) -> list:
        """what to compile: single layers, also inside a looped core."""
        units = []
        for block in self.model.blocks:
            units += block.compile_units(True) if hasattr(block, "compile_units") else [block]
        return units

    def _compile_blocks(self) -> None:
        """
        compile each layer, not the whole step: the layers share graphs, so a
        48-visit model compiles a few kinds and not 48 copies, and the calls
        between them cost nothing once the step is a recorded cuda graph.
        prefill stays eager: its shapes vary, and big matmuls dominate it.
        """
        units = self._units()
        wide = 0 if self.speculator is None else (
            len(self.speculator.sizes) * len(self.speculator.extents))
        _allow_graphs(len(units) * (len(self.sizes) + wide))
        for unit in units:
            eager = unit.forward
            compiled = torch.compile(eager, dynamic=False)

            def forward(*args, _eager=eager, _compiled=compiled, **kwargs):
                return (_compiled if self._compiled else _eager)(*args, **kwargs)

            unit.forward = forward

    def _context(self):
        if not self.autocast:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=torch.bfloat16)

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.model.lm_head(hidden)
        cap = self.model.logit_softcap
        return logits if cap is None else cap * torch.tanh(logits.float() / cap)

    # prefill

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, count: torch.Tensor, src: torch.Tensor,
                dst: torch.Tensor, pages: torch.Tensor | None = None, past: torch.Tensor | None = None,
                prefix: torch.Tensor | None = None) -> tuple[torch.Tensor, bool]:
        """
        run right-padded prompts ids (P, W) of `count` tokens; row src[i] goes
        to slot dst[i]. returns the logits after each row's last token, and
        whether the model's attention needs fixed shapes (see Prefill.biased).
        past, prefix: the tokens before ids that are cached already (see Prefill).
        """
        state = Prefill(self.store, count, ids.size(1), src, dst, pages, past, prefix)
        with self._context():
            hidden = self.model(ids, state=state, return_final_hidden=True)
            logits = self._head(hidden[torch.arange(len(count), device=self.device), count - 1])
        self.logits[dst] = logits[src].to(self.logits.dtype)
        self.length[dst] = count[src] if past is None else (past + count)[src]
        return logits, state.biased

    @torch.no_grad()
    def start(self, dst: torch.Tensor, fields: dict[str, torch.Tensor], filtered: bool) -> None:
        """begin sampling in slots dst, whose cache and logits are in place: their first token."""
        for name, value in fields.items():
            getattr(self, name)[dst] = value
        self.generated[dst] = 0
        self.active[dst] = True
        self._advance(dst, self.logits[dst], filtered, sample)
        if self.speculator is not None:
            self.speculator.observe(dst)

    # decode

    def _forward(self, n: int, extent: int | None) -> None:
        """the pending tokens of slots 0..n-1 go in, the next logits come out."""
        state = self.steps.get(n)
        if state is None:
            state = self.steps[n] = Decode(self.store, n, self.flex)
        length, active = self.length[:n], self.active[:n]
        state.begin(length, active, extent)
        with self._context():
            hidden = self.model(self.pending[:n, None], state=state, return_final_hidden=True)
            logits = self._head(hidden[:, -1])
        self.logits[:n].copy_(logits)
        # a finished slot goes back to length 0: it still runs, but reads one
        # block of cache instead of everything it had
        length.copy_(torch.where(active, length + 1, 0))

    def _advance(self, rows: torch.Tensor, logits: torch.Tensor, filtered: bool, fn) -> None:
        """sample one token for each of `rows` and record it where the slot is active."""
        active, at = self.active[rows], self.generated[rows]
        token, logprob = fn(
            logits, self.temperature[rows], uniform(self.key[rows], at),
            *((self.top_k[rows], self.top_p[rows]) if filtered else ()),
        )
        slot = at.clamp(max=self.capacity - 1)
        self.tokens[rows, slot] = torch.where(active, token.int(), self.tokens[rows, slot])
        self.logprobs[rows, slot] = torch.where(active, logprob, self.logprobs[rows, slot])
        self.pending[rows] = torch.where(active, token, self.pending[rows])
        count = at + active
        self.generated[rows] = count
        stopped = (self.stops[rows] == token[:, None]).any(-1)
        self.active[rows] = active & ~stopped & (count < self.budget[rows])

    @torch.no_grad()
    def step(self, n: int, extent: int, filters: str | None) -> None:
        """
        one token for slots 0..n-1. extent: a bound on the longest live row.
        filters: None if no live row has any, "short" if sample_short can do
        them, else "full"
        """
        graphs = self.graphs.get(n)
        self._compiled = True
        try:
            if graphs is not None:
                with torch.cuda.device(self.device):
                    graphs[0].replay()
                    (graphs[1] if filters is None else self._filter_graph(n, filters)).replay()
                return
            else:
                # compiled code needs fixed shapes; eager can skip the unused cache
                self._forward(n, None if self.compile else extent)
            self._advance(self.rows[:n], self.logits[:n], filters is not None,
                          self._sample if filters is None else FILTERS[filters])
        finally:
            self._compiled = False

    def _filter_graph(self, n: int, filters: str) -> torch.cuda.CUDAGraph:
        """recorded when first needed: most runs use one kind, or none."""
        if (n, filters) not in self.filter_graphs:
            self.filter_graphs[n, filters] = self._record(
                lambda: self._advance(self.rows[:n], self.logits[:n], True, FILTERS[filters]))
        return self.filter_graphs[n, filters]

    def forget(self) -> None:
        """tensors that recorded graphs read have moved: `warmup` has to record again."""
        self.graphs.clear()
        self.filter_graphs.clear()
        if self.speculator is not None:
            self.speculator.graphs.clear()
        self.warm = False

    # giving the cache's memory away

    def _storages(self) -> list[torch.UntypedStorage]:
        return [t.untyped_storage() for data in self.store.data for tensors in data.values()
                for t in tensors]

    def free(self) -> None:
        """
        the cache's memory, not its tensors: views of them and compiled code stay
        good. recorded graphs don't, they hold addresses.
        """
        self.forget()
        self._cache_bytes = [s.nbytes() for s in self._storages()]
        for storage in self._storages():
            storage.resize_(0)

    @torch.no_grad()
    def allocate(self) -> None:
        """undo `free`, with an empty cache. if memory runs out, nothing is taken."""
        try:
            for storage, size in zip(self._storages(), self._cache_bytes, strict=True):
                storage.resize_(size)
        except BaseException:
            for storage in self._storages():
                storage.resize_(0)
            raise
        for data in self.store.data:
            for tensors in data.values():
                for t in tensors:
                    t.zero_()       # (see SlotStore: never nan)

    # moving slots

    @torch.no_grad()
    def move(self, src: torch.Tensor, dst: torch.Tensor, extent: int) -> None:
        self.store.move(src, dst, extent)
        for tensor in self._per_slot:
            tensor[dst] = tensor[src]
        self.active[src] = False

    @torch.no_grad()
    def save(self, slot: int) -> list[torch.Tensor]:
        """what a slot has besides its cache; it stops running."""
        saved = [tensor[slot].clone() for tensor in self._per_slot]
        self.active[slot] = False
        return saved

    @torch.no_grad()
    def restore(self, saved: list[torch.Tensor], slot: int) -> None:
        for tensor, value in zip(self._per_slot, saved, strict=True):
            tensor[slot] = value

    # warmup

    @torch.no_grad()
    def warmup(self) -> float:
        """
        compile, and record a cuda graph, for every batch size. only when no
        slot is live: warmup steps run on real storage, which is harmless for
        idle slots because prefill overwrites everything they touch.
        """
        assert not self.active.any(), "warmup needs an idle engine"
        began = time.perf_counter()
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with ctx:
            return self._warmup_body(began)

    def _warmup_body(self, began: float) -> float:
        # largest first: smaller graphs then fit in the memory it reserved
        for n in reversed(self.sizes):
            with nullcontext() if self._stream is None else torch.cuda.stream(self._stream):
                for _ in range(3):
                    self.step(n, 1, None)
            if self.cuda_graphs:
                try:
                    self.graphs[n] = (self._record_forward(lambda n=n: self._forward(n, None)),
                                      self._record(lambda n=n: self._advance(
                                          self.rows[:n], self.logits[:n], False, self._sample)))
                except RuntimeError as error:
                    if self.need_graphs:
                        raise
                    # an op that reads back from the gpu can't be recorded. the
                    # compiled step still works, at some cpu time per layer
                    warnings.warn(f"this model's step can't be a cuda graph, so it runs "
                                  f"without one: {error}", stacklevel=2)
                    self.cuda_graphs = False
                    self.graphs.clear()
                else:
                    self.step(n, 1, None)
        if self.speculator is not None:
            self.speculator.warmup()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.warm = True
        return time.perf_counter() - began

    def _record_forward(self, forward) -> torch.cuda.CUDAGraph:
        """
        cublas keeps one scratch buffer per stream, and all recording is on the
        same stream. left there, a buffer from this engine's graph memory would
        be used by the next engine's graphs, also after this engine is gone:
        an illegal memory access. so every recording makes its own.
        """
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            torch._C._cuda_clearCublasWorkspaces()
            try:
                return self._record(forward)
            finally:
                torch._C._cuda_clearCublasWorkspaces()

    def _record(self, fn) -> torch.cuda.CUDAGraph:
        """record fn's kernels. it runs nothing now and touches no python on replay."""
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            self._compiled = True
            try:
                # (thread_local: filters are recorded while other engines' threads run, and
                # by default their allocations would fail until this is done)
                with torch.cuda.graph(graph, pool=self._pool, stream=self._stream,
                                      capture_error_mode="thread_local"):
                    fn()
            finally:
                self._compiled = False
            return graph
