"""
speculation gives the tokens of one-token steps, on tiny cpu models in fp32:
whether guesses are right or wrong, sampled or greedy, whoever shares the batch.

run: python tests/speculate.py [test names]
"""

import functools

import torch
from common import VOCAB, build, prompts, raises, reference, run_all
from engine import GREEDY, engine, late, mixed_requests, same

import ummm.engine as module
from ummm import Request, SamplingParams


def repeats(seed=3):
    """prompts that repeat themselves, and long greedy answers, which on these models soon loop."""
    out = []
    for i, p in enumerate(prompts((5, 9, 3, 14), seed)):
        out.append(Request(p * 3, max_new_tokens=(60, 33, 47, 8)[i], sampling=GREEDY, seed=i))
        out.append(Request(p * 2, n=2, max_new_tokens=(20, 41), seed=i,
                           sampling=SamplingParams(0.3, top_k=4) if i % 2 else SamplingParams(0.2)))
    return out


def check(name: str):
    model = build(name)
    worth = module.WORTH
    used = 0
    for bar in (0.0, worth, 2.0):       # always (once told), when it seems good, never
        module.WORTH = bar
        for slots, lag, guesses in ((1, 0, 8), (3, 2, 4), (8, 2, 1), (16, 1, 8)):
            for requests in (mixed_requests(), repeats()):
                e = engine(model, max_slots=slots, max_len=112, speculate=guesses)
                heard = {}
                e.on_token = lambda r, s, t, heard=heard: heard.setdefault((r, s), []).append(t)
                with late(lag):
                    got = e.generate(requests)
                same(model, requests, got)
                assert heard == {(r.request, r.sample): r.tokens for r in got}
                assert (e.stats["wide_steps"] == 0) == (bar == 2.0) or bar == worth
                if bar == worth and slots < 16:
                    used += e.stats["wide_steps"]
    module.WORTH = worth
    # (the tiny olmo3 never repeats itself, so only the forced wide steps test it)
    assert used or name == "olmo3", "never speculated"


for _name in ("qwen3", "llama3", "olmo3", "looped"):
    globals()[f"test_same_{_name}"] = functools.partial(check, _name)


def test_fewer_steps():
    """a loop is guessed right, and the longest sequence that fits is not overrun."""
    model = build("qwen3")
    (p,) = prompts((6,))
    request = Request(p, max_new_tokens=250, sampling=GREEDY)
    e = engine(model, max_slots=1, max_len=256, speculate=8)
    same(model, [request], e.generate([request]))
    assert e.stats["steps"] < 120, e.stats["steps"]


def test_stop_inside():
    """a rollout ends at its stop token also when that was one of several accepted."""
    model = build("qwen3")
    (p,) = prompts((6,))
    tokens, _ = reference(model, Request(p, max_new_tokens=80, sampling=GREEDY), 0)
    e = engine(model, max_slots=2, max_len=128, speculate=8)
    for stop in set(tokens):
        request = Request(p, max_new_tokens=80, sampling=GREEDY, stop_ids=(stop,))
        same(model, [request], e.generate([request]))


def test_finished_beside_live():
    """a finished slot keeps running: its guesses must stay inside the history."""
    model = build("qwen3")
    with torch.no_grad():
        model.lm_head.weight.zero_()        # greedy is always token 0, which empty history is too
    a, b = prompts((60, 6))
    requests = [Request(a, max_new_tokens=6, sampling=GREEDY),
                Request(b, n=5, max_new_tokens=100, sampling=GREEDY)]
    worth, module.WORTH = module.WORTH, 2.0     # (wide steps would reset it)
    try:
        e = engine(model, max_slots=8, max_len=112, speculate=4)
        assert 5 not in e.runner.sizes, "the finished slot would leave the batch"
        assert [r.tokens for r in e.generate(requests)] == [[0] * 6] + [[0] * 100] * 5
    finally:
        module.WORTH = worth


def test_compiled():
    """wide steps compile in warmup and not after."""
    from torch._dynamo.utils import counters
    model, requests = build("qwen3"), [*repeats(), *mixed_requests()]
    e = engine(model, max_slots=2, max_len=112, speculate=4, compile=True, attention="sdpa")
    e.warmup()
    graphs = counters["stats"]["unique_graphs"]
    same(model, requests, e.generate(requests), tol=2e-4)
    assert e.stats["wide_steps"] and counters["stats"]["unique_graphs"] == graphs


def test_refuses():
    raises(ValueError, lambda: engine(build("kimi"), speculate=4), "kv cache")
    raises(ValueError, lambda: engine(build("qwen3"), speculate=0), "from 1")
    assert VOCAB and torch.is_grad_enabled()


if __name__ == "__main__":
    run_all(globals())
