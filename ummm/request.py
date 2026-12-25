"""what goes into the engine and what comes out: token ids, never text."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from ummm.sampler import SHORT


@dataclass(frozen=True)
class SamplingParams:
    """
    temperature 0 is greedy. top_k (0: off) is applied first, then top_p (1:
    off) over what is left. the recorded logprob is always the UNFILTERED one,
    so rl needs `is_exact`: with a filter the logprob is not the probability
    the token was sampled with.
    """
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature {self.temperature} must be >= 0")
        if self.top_k < 0:
            raise ValueError(f"top_k {self.top_k} must be >= 0 (0 turns it off)")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p {self.top_p} must be in (0, 1]")

    @property
    def is_filtered(self) -> bool:
        return self.temperature > 0 and (self.top_k > 0 or self.top_p < 1)

    @property
    def is_short(self) -> bool:
        """sampler.sample_short can draw it."""
        return self.temperature == 0 or 0 < self.top_k < SHORT

    @property
    def is_exact(self) -> bool:
        """tokens are drawn from exactly the distribution `logprobs` describes."""
        return self.temperature > 0 and not self.is_filtered


@dataclass(frozen=True)
class Request:
    """
    n samples of one prompt, which is computed once. sample i of a request
    draws from (seed, i, position) alone, so it gives the same tokens whatever
    else is in the batch, up to rounding in the logits.

    max_new_tokens  one limit, or one for each of the n samples
    stop_ids        None = the engine's; () = never stop early
    """
    prompt_ids: Sequence[int]
    n: int = 1
    max_new_tokens: int | Sequence[int] = 256
    sampling: SamplingParams = field(default_factory=SamplingParams)
    seed: int = 0
    stop_ids: tuple[int, ...] | None = None

    @property
    def limits(self) -> tuple[int, ...]:
        """max_new_tokens of each sample."""
        limit = self.max_new_tokens
        return (limit,) * self.n if isinstance(limit, int) else tuple(limit)


@dataclass(frozen=True)
class Rollout:
    request: int                # index into the list passed to generate
    sample: int                 # 0 .. n - 1
    prompt_ids: list[int]
    tokens: list[int]           # includes the stop token, if there was one
    # log_softmax(logits / temperature)[token] in fp32, before any top-k/top-p;
    # greedy reports temperature 1
    logprobs: list[float]
    finish_reason: str          # "stop" | "length"
    weight_version: int
    temperature: float = 1.0    # what `logprobs` are at (so 1 for greedy)
