"""
logits -> a token and its logprob, on the device.

randomness belongs to the request: one uniform number per token, hashed from
(seed, sample, position), turned into a token by the inverse cdf. a request
gives the same tokens whatever it is batched with, and resizing or reordering
the batch cannot shift anyone's random stream.
"""

import torch

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_M1, _M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
# tokens per bucket of the two-level cdf
_BUCKET = 512
# the largest top_k that sample_short takes
SHORT = 128


def _signed(x: int) -> int:
    x &= _MASK
    return x - (1 << 64) if x >> 63 else x


def _mix(z: int) -> int:
    """splitmix64's finalizer, on python ints."""
    z &= _MASK
    z = ((z ^ (z >> 30)) * _M1) & _MASK
    z = ((z ^ (z >> 27)) * _M2) & _MASK
    return z ^ (z >> 31)


def stream_key(seed: int, sample: int) -> int:
    """the int64 key of one sample's random stream."""
    return _signed(_mix(_mix(seed + _GOLDEN) + (sample + 1) * _GOLDEN))


def uniform(key: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """fp64 in [0, 1), a hash of int64 (key, position). int64 products wrap."""
    def shifted(z, bits):     # a logical right shift; torch's is arithmetic
        return (z >> bits) & ((1 << (64 - bits)) - 1)

    z = key + (position + 1) * _signed(_GOLDEN)
    z = (z ^ shifted(z, 30)) * _signed(_M1)
    z = (z ^ shifted(z, 27)) * _signed(_M2)
    z = z ^ shifted(z, 31)
    return shifted(z, 11).double() * 2.0**-53


def _pick(weights: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (the first index whose running sum passes target (B,), the sum before it)
    for fp64 weights (B, N). never an index of weight 0, however the sums round.
    """
    total = weights.cumsum(-1)
    last = weights.size(-1) - 1 - (weights > 0).flip(-1).int().argmax(-1)
    index = torch.minimum((total <= target[:, None]).sum(-1), last)
    return index, (total - weights).gather(-1, index[:, None])[:, 0]


def inverse_cdf(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """
    the token at quantile u (B,) of fp32 probs (B, V). in two levels, sums
    over buckets and then one bucket: a running fp32 sum over 150k tokens
    is too coarse in the tail, and an fp64 one over all of them is slow.
    """
    B, V = probs.shape
    probs = torch.nn.functional.pad(probs, (0, -V % _BUCKET)).view(B, -1, _BUCKET)
    buckets = probs.sum(-1, dtype=torch.float64)
    target = u * buckets.sum(-1)
    bucket, before = _pick(buckets, target)
    inside = probs[torch.arange(B, device=probs.device), bucket].double()
    index, _ = _pick(inside, target - before)
    return bucket * _BUCKET + index


def filtered(logits: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """
    logits (B, V) with what each row's top_k (0: off), then top_p (1: off),
    drops at -inf. the sets torchure.inference.chat.filter_logits keeps, with
    a different setting per row.
    """
    ordered, order = logits.sort(dim=-1, descending=True, stable=True)
    kth = torch.where(top_k > 0, top_k.clamp(max=logits.size(-1)), logits.size(-1)) - 1
    ordered = ordered.masked_fill(ordered < ordered.gather(-1, kth[:, None]), float("-inf"))
    probs = ordered.softmax(-1)
    ahead = probs.cumsum(-1) - probs
    drop = (ahead >= top_p[:, None]) & (top_p[:, None] < 1)
    drop[:, 0] = False
    ordered = ordered.masked_fill(drop, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, order, ordered)


def sample(logits: torch.Tensor, temperature: torch.Tensor, u: torch.Tensor,
           top_k: torch.Tensor | None = None, top_p: torch.Tensor | None = None):
    """
    (token, logprob) per row. temperature 0 is argmax with the temperature-1
    logprob. top_k / top_p None: no row filters, which skips a sort of the
    vocabulary. the logprob is before filtering either way.
    """
    greedy = temperature <= 0
    scaled = logits.float() / torch.where(greedy, 1.0, temperature)[:, None]
    norm = scaled.logsumexp(-1, keepdim=True)
    if top_k is None:
        probs = (scaled - norm).exp()
    else:
        probs = filtered(scaled, top_k, top_p).softmax(-1)
    token = torch.where(greedy, scaled.argmax(-1), inverse_cdf(probs, u))
    return token, (scaled.gather(-1, token[:, None]) - norm)[:, 0]


def sample_short(logits: torch.Tensor, temperature: torch.Tensor, u: torch.Tensor,
                 top_k: torch.Tensor, top_p: torch.Tensor):
    """
    `sample` with filters, for rows that all have 1 <= top_k < SHORT or temperature 0:
    it sorts the SHORT best tokens and not the vocabulary. the same tokens, unless
    more than SHORT are tied for a place in the top k.
    """
    greedy = temperature <= 0
    scaled = logits.float() / torch.where(greedy, 1.0, temperature)[:, None]
    norm = scaled.logsumexp(-1, keepdim=True)
    # in order of token id, so that ties fall as they do in the full sort
    # (of the logits as they come: the temperature keeps their order, and bf16 is faster)
    index = logits.topk(min(SHORT, logits.size(-1)), sorted=False).indices.sort(-1).values
    probs = filtered(scaled.gather(-1, index), top_k, top_p).softmax(-1)
    token = index.gather(-1, inverse_cdf(probs, u)[:, None])[:, 0]
    token = torch.where(greedy, scaled.argmax(-1), token)
    return token, (scaled.gather(-1, token[:, None]) - norm)[:, 0]
