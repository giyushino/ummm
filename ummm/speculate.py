"""
prompt lookup: guess the next K tokens by finding where the last few occurred
before, in the prompt or the output, and check all of them in one forward.

a guess is kept while it equals the token that is drawn at its position anyway,
from the same logits and the same random number. so the tokens are those of
one-token steps, sampled or greedy, up to rounding in the logits.

it pays when a model copies (editing code, quoting) and costs when it doesn't.
so each slot follows its guesses during ordinary steps too, which is nearly
free, and keeps a score of how often they were right; the engine takes wide
steps only while the score is high.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from torchure.models.decode_state import KVSpec
from ummm.sampler import sample, sample_short, uniform

MAX_ROWS = 8            # batch sizes above this never speculate: a full batch gains little
WORTH = 0.6             # the mean score from which a wide step beats a plain one
KEEP = 0.7              # the score is a running mean: what one more token leaves of it
SMALLEST = 512          # cache lengths a recorded wide step can read: this, doubled, ...
SAMPLERS = {None: sample, "short": sample_short, "full": sample}


class _Visit:
    """a layer's state for S tokens in each row. see slots._DecodeVisit."""
    valid = None

    def __init__(self, state: "_Wide", plan, data):
        n = state.n
        self.position_ids, self.rows, self.extent = state.position_ids, state.rows, state.extent
        self.data = {name: tuple(t[:n] for t in tensors) for name, tensors in data.items()}
        self.masks = {name: state.masks[spec.window] for name, spec in plan.items()}

    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None):
        assert rel_logits is None and sink is None
        keys, values = self.data[name]
        keys[self.rows, :, self.position_ids] = k.transpose(1, 2).to(keys.dtype)
        values[self.rows, :, self.position_ids] = v.transpose(1, 2).to(values.dtype)
        T = self.extent
        return F.scaled_dot_product_attention(
            q.to(keys.dtype), keys[:, :, :T], values[:, :, :T], attn_mask=self.masks[name],
            scale=scale, enable_gqa=q.size(1) != k.size(1))


class _Wide:
    """the state of a wide step of slots 0..n-1 that reads `extent` cache entries."""
    valid = None

    def __init__(self, store, n: int, width: int, extent: int, device):
        self.n, self.extent = n, extent
        self.rows = torch.arange(n, device=device)[:, None]
        self.offsets = torch.arange(width, device=device)
        self.keys = torch.arange(extent, device=device)
        self.position_ids = torch.zeros(n, width, dtype=torch.long, device=device)
        windows = {spec.window for visit in store.plan for spec in visit.values()}
        self.masks = {w: torch.zeros(n, 1, width, extent, dtype=torch.bool, device=device)
                      for w in windows}
        self.visits = [_Visit(self, plan, data)
                       for plan, data in zip(store.plan, store.data, strict=True)]

    def begin(self, length: torch.Tensor, active: torch.Tensor) -> None:
        pos = torch.where(active, length, 0)
        self.position_ids.copy_(pos[:, None] + self.offsets)
        back = self.position_ids[:, :, None] - self.keys
        for window, mask in self.masks.items():
            seen = back >= 0 if window is None else (back >= 0) & (back < window)
            mask.copy_(seen[:, None])

    def visit(self, index: int) -> _Visit:
        return self.visits[index]


class Speculator:
    def __init__(self, runner, guesses: int):
        """runner.capacity must have `guesses` positions more than a sequence can use."""
        assert all(isinstance(s, KVSpec) for visit in runner.store.plan for s in visit.values())
        self.r, self.guesses, self.width = runner, guesses, guesses + 1
        slots, device = runner.slots, runner.device

        def zeros(*shape, dtype=torch.long):
            return torch.zeros(slots, *shape, dtype=dtype, device=device)

        # prompt and output by position. the pending token is at runner.length
        self.history = zeros(runner.capacity + 1)
        self.follow = zeros()           # where in history the guess for the next token is; 0: none
        self.score = zeros(dtype=torch.float32)
        self.recent = zeros(self.width, dtype=torch.int32)      # the tokens of the last step
        runner._per_slot += [self.history, self.follow, self.score]
        self.at = torch.arange(runner.capacity + 1, device=device)
        rows = min(slots, MAX_ROWS)
        self.guessed = torch.zeros(rows, guesses, dtype=torch.long, device=device)
        self.logits = torch.zeros(rows, self.width, runner.vocab, dtype=runner.logits.dtype,
                                  device=device)
        self.sizes = [n for n in runner.sizes if n <= MAX_ROWS]
        self.extents = [runner.capacity]
        if runner.compile:
            size = SMALLEST
            while size < runner.capacity:
                self.extents.insert(-1, size)
                size *= 2
        self.states: dict[tuple[int, int], _Wide] = {}
        self.graphs: dict[tuple, torch.cuda.CUDAGraph] = {}

    def can(self, n: int) -> bool:
        return n <= MAX_ROWS

    # following the guesses

    def begin(self, dst: torch.Tensor, prompts: list) -> None:
        """before the first token of slots dst."""
        ids = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.long)
        for row, prompt in enumerate(prompts):
            ids[row, : len(prompt)] = torch.as_tensor(prompt)
        self.history[dst, : ids.size(1)] = ids.to(self.history.device)
        self.follow[dst] = 0
        self.score[dst] = 0

    def _lookup(self, h: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        one past the latest j < p where h[j - 1 : j + 1] equals h[p - 1 : p + 1],
        a j where three tokens agree before any other; 0 if there is none.
        """
        def last(back):
            return h.gather(1, (p - back).clamp(min=0)[:, None])

        two = (h[:, 2:] == last(0)) & (h[:, 1:-1] == last(1)) & (self.at[2:] < p[:, None])
        three = two & (h[:, :-2] == last(2))
        size = h.size(1)
        best = torch.where(two, self.at[2:] + size * three, 0).amax(1)
        return torch.where(best > 0, best % size + 1, 0)

    def observe(self, rows: torch.Tensor) -> None:
        """after an ordinary step, or the first token: was the guess right?"""
        r = self.r
        token, p, follow = r.pending[rows], r.length[rows], self.follow[rows]
        hit = (self.history[rows, follow] == token) & (follow > 0)
        self.history[rows, p] = token
        follow = torch.where(hit, follow + 1, self._lookup(self.history[rows], p))
        # (a finished slot still runs: it would follow on past the end of its history)
        self.follow[rows] = torch.where(r.active[rows], follow, 0)
        self.score[rows] = self.score[rows] * KEEP + (1 - KEEP) * hit
        self.recent[rows, 0] = token.int()

    # a wide step

    def _guess(self, n: int, count: int) -> torch.Tensor:
        """(n, count) tokens from `follow` on. where they run into the present, they repeat."""
        follow, p = self.follow[:n, None], self.r.length[:n, None]
        period = (p + 1 - follow).clamp(min=1)
        return self.history[:n].gather(1, follow + self.at[:count] % period)

    def _forward(self, n: int, extent: int) -> None:
        r = self.r
        state = self.states.get((n, extent))
        if state is None:
            state = self.states[n, extent] = _Wide(r.store, n, self.width, extent, r.device)
        self.guessed[:n] = self._guess(n, self.guesses)
        state.begin(r.length[:n], r.active[:n])
        ids = torch.cat([r.pending[:n, None], self.guessed[:n]], 1)
        with r._context():
            self.logits[:n].copy_(r._head(r.model(ids, state=state, return_final_hidden=True)))

    def _accept(self, n: int, filters: str | None) -> None:
        r, S, K = self.r, self.width, self.guesses
        rows, active, length, guessed = r.rows[:n, None], r.active[:n], r.length[:n], self.guessed[:n]
        at = r.generated[:n, None] + self.at[:S]

        def each(x):        # a slot's setting, for each of its positions
            return x[:n, None].expand(n, S).reshape(-1)

        token, logprob = SAMPLERS[filters](
            self.logits[:n].flatten(0, 1), each(r.temperature), uniform(each(r.key), at.reshape(-1)),
            *(() if filters is None else (each(r.top_k), each(r.top_p))))
        token, logprob = token.view(n, S), logprob.view(n, S)
        # a token counts if every guess before it was right and none of them ended the rollout
        right = (token[:, :K] == guessed).long().cumprod(1)
        ends = (r.stops[:n, None] == token[..., None]).any(-1) | (at + 1 >= r.budget[:n, None])
        open_ = 1 - ends[:, :K].long().cummax(1).values
        first = active[:, None].long()
        live = torch.cat([first, first * right * open_], 1).bool()
        count = live.sum(1)

        r.tokens[rows, at] = torch.where(live, token.int(), r.tokens[rows, at])
        r.logprobs[rows, at] = torch.where(live, logprob, r.logprobs[rows, at])
        self.recent[:n] = token.int()
        old = self._guess(n, S)[:, -1]      # what would have been guessed after the last guess
        place = length[:, None] + 1 + self.at[:S]
        self.history[rows, place] = torch.where(live, token, self.history[rows, place])
        last = token.gather(1, (count - 1).clamp(min=0)[:, None])[:, 0]
        r.pending[:n] = torch.where(active, last, r.pending[:n])
        all_right = (count == S) & (old == last)
        length.copy_(torch.where(active, length + count, 0))
        r.generated[:n] += count
        active.copy_(active & ~(live & ends).any(1))
        self.follow[:n] = torch.where(all_right, self.follow[:n] + S,
                                      self._lookup(self.history[:n], length))
        hits = (count - 1).clamp(min=0)
        score = 1 - (1 - self.score[:n]) * KEEP ** hits
        self.score[:n] = torch.where(count == S, score, score * KEEP)

    @torch.no_grad()
    def step(self, n: int, extent: int, filters: str | None) -> None:
        """1 to K + 1 tokens for slots 0..n-1. extent: a bound on the longest row after it."""
        r = self.r
        extent = min(extent, r.capacity)
        if r.compile:       # few shapes
            extent = next(e for e in self.extents if e >= extent)
        r._compiled = True
        try:
            if r.graphs:
                self.graphs[n, extent].replay()
                self._graph((n, filters), lambda: self._accept(n, filters)).replay()
            else:
                self._forward(n, extent)
                self._accept(n, filters)
        finally:
            r._compiled = False

    def observed(self, n: int) -> None:
        """`observe` for an ordinary step."""
        if self.r.graphs:
            self._graph((n, "observe"), lambda: self.observe(self.r.rows[:n])).replay()
        else:
            self.observe(self.r.rows[:n])

    def _graph(self, key: tuple, fn):
        if key not in self.graphs:
            self.graphs[key] = self.r._record(fn)
        return self.graphs[key]

    def warmup(self) -> None:
        for n in reversed(self.sizes):
            for extent in reversed(self.extents):
                self.r._compiled = True
                try:
                    with (nullcontext() if self.r._stream is None
                          else torch.cuda.stream(self.r._stream)):
                        for _ in range(3):
                            self._forward(n, extent)
                finally:
                    self.r._compiled = False
                if self.r.graphs:
                    self.graphs[n, extent] = self.r._record_forward(
                        lambda n=n, extent=extent: self._forward(n, extent))
