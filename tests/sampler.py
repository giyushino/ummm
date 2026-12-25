"""
the sampler: distribution, logprobs, filters, determinism.

run: python tests/sampler.py [test names]
"""

import torch
from common import raises, run_all  # noqa: F401

from torchure.inference.chat import filter_logits
from ummm.sampler import filtered, inverse_cdf, sample, stream_key, uniform


def draws(n, seed=0):
    keys = torch.tensor([stream_key(seed, i) for i in range(n)])
    return uniform(keys, torch.zeros(n, dtype=torch.long))


def test_uniform():
    u = draws(100_000)
    assert u.dtype == torch.float64 and (u >= 0).all() and (u < 1).all()
    assert abs(u.mean() - 0.5) < 0.005 and abs(u.var() - 1 / 12) < 0.002
    counts = torch.histc(u.float(), 100, 0, 1)
    assert ((counts - 1000) ** 2 / 1000).sum() < 160        # chi^2, 99 dof
    # along one stream, and streams of neighbouring seeds and samples, are unrelated
    along = uniform(torch.full((50_000,), stream_key(3, 1)), torch.arange(50_000))
    assert abs(torch.corrcoef(torch.stack([along[1:], along[:-1]]))[0, 1]) < 0.02
    assert abs(torch.corrcoef(torch.stack([draws(50_000, 1), draws(50_000, 2)]))[0, 1]) < 0.02
    # pinned: a rollout must be reproducible in the next version too
    assert stream_key(0, 0) == stream_key(0, 0) != stream_key(0, 1) != stream_key(1, 0)


def test_frequencies():
    """sampled frequencies are the softmax's, over more than one cdf bucket."""
    torch.manual_seed(0)
    logits = torch.randn(1300) * 2
    n = 400_000
    token = inverse_cdf(logits.softmax(-1).expand(1000, -1).float(), draws(1000))
    assert token.min() >= 0 and token.max() < 1300
    u = draws(n)
    token = torch.cat([inverse_cdf(logits.softmax(-1).expand(len(c), -1), c) for c in u.split(5000)])
    want = logits.softmax(-1).double() * n
    got = torch.bincount(token, minlength=1300).double()
    keep = want > 20
    chi = ((got - want)[keep] ** 2 / want[keep]).sum()
    dof = int(keep.sum())
    assert chi < dof + 5 * (2 * dof) ** 0.5, (chi, dof)


def test_cdf_edges():
    """the quantile rule itself, against a plain fp64 cdf, at a real vocabulary size."""
    V = 151_936
    torch.manual_seed(1)
    probs = (torch.randn(8, V) * 3).softmax(-1)
    u = torch.tensor([0.0, 1e-12, 0.1, 0.5, 0.9, 0.999999, 1 - 1e-9, 1 - 2.0**-53], dtype=torch.float64)
    cdf = probs.double().cumsum(-1)
    want = (cdf <= (u * cdf[:, -1])[:, None]).sum(-1).clamp(max=V - 1)
    got = inverse_cdf(probs, u)
    # equal up to where two sums of the same numbers can round apart
    at = lambda i: cdf.gather(-1, i[:, None])[:, 0]     # noqa: E731
    assert ((got == want) | ((at(got) - at(want)).abs() < 1e-9)).all(), (got, want)
    # never a token of probability zero, at either end
    probs = torch.zeros(2, V)
    probs[:, 700], probs[:, 90_000] = 0.25, 0.75
    assert inverse_cdf(probs, torch.tensor([0.0, 1 - 2.0**-53]).double()).tolist() == [700, 90_000]


def test_filters():
    """each row's own top-k / top-p keeps what torchure's filter keeps."""
    torch.manual_seed(2)
    logits = torch.randn(6, 200) * 3
    logits[0, 5] = logits[0, 6]
    ks, ps = [0, 1, 7, 0, 50, 500], [1.0, 1.0, 1.0, 0.3, 0.8, 1e-6]
    got = filtered(logits, torch.tensor(ks), torch.tensor(ps))
    for row, (k, p) in enumerate(zip(ks, ps, strict=True)):
        assert torch.equal(got[row], filter_logits(logits[row], k, p)), (k, p)
    token, logprob = sample(logits, torch.ones(6), draws(6), torch.tensor(ks), torch.tensor(ps))
    assert got[torch.arange(6), token].isfinite().all()
    # the logprob is the unfiltered one
    want = logits.log_softmax(-1)[torch.arange(6), token]
    assert torch.allclose(logprob, want, atol=1e-5)


def test_temperature():
    torch.manual_seed(3)
    logits = torch.randn(3, 700)
    t = torch.tensor([0.0, 1.0, 0.25])
    token, logprob = sample(logits, t, draws(3))
    assert token[0] == logits[0].argmax()
    for row, scale in enumerate((1.0, 1.0, 0.25)):
        want = (logits[row] / scale).log_softmax(-1)[token[row]]
        assert abs(want - logprob[row]) < 1e-5


def test_short():
    """the bounded sort draws the full sort's tokens, also with bf16's many ties."""
    from ummm.sampler import SHORT, sample_short
    g = torch.Generator().manual_seed(0)
    for vocab in (97, 5000):
        logits = (torch.randn(4000, vocab, generator=g) * 2.5).to(torch.bfloat16)
        temperature = torch.rand(4000, generator=g) * 1.5
        temperature[:100] = 0
        u = torch.rand(4000, generator=g, dtype=torch.float64)
        top_k = torch.randint(1, min(SHORT, vocab) // 2, (4000,), generator=g)
        top_p = torch.rand(4000, generator=g) * 0.9 + 0.1
        want = sample(logits, temperature, u, top_k, top_p)
        got = sample_short(logits, temperature, u, top_k, top_p)
        assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])


if __name__ == "__main__":
    run_all(globals())
