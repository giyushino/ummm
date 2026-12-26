"""
engine logprobs against the training forward, every model, fp32 on cpu.

run: python tests/drift.py [test names]
"""

import torch
from common import MODELS, build, prompts, raises, run_all

from ummm import Engine, Request, SamplingParams
from ummm.drift import batches, compare, score


def rollouts(model, temperature=1.0):
    engine = Engine(model, max_slots=5, max_len=64, verbose=False)
    return engine.generate([
        Request(p, n=1 + i % 3, max_new_tokens=(5, 20, 1)[i % 3], seed=i,
                sampling=SamplingParams(temperature)) for i, p in enumerate(prompts((1, 30, 9, 17, 4)))])


def test_every_model():
    for name in MODELS:
        model = build(name)
        got = rollouts(model)
        report = compare(got, score(model, got))
        print(f"    {name}: max {report['max_abs']:.1e}, mean {report['mean']:+.1e}")
        assert report["tokens"] == sum(len(r.tokens) for r in got)
        assert report["max_abs"] < 1e-4, (name, report)


def test_batching_and_temperature():
    model = build("qwen3").train()
    got = rollouts(model, 0.6)
    got += rollouts(model, 0.0) + rollouts(model)        # greedy reports temperature 1
    whole, single = score(model, got), score(model, got, batch_tokens=1)
    assert compare(got, whole)["max_abs"] < 1e-4 and compare(got, single)["max_abs"] < 1e-4
    assert compare(got, score(model, got, 1.0))["max_abs"] > 0.1, "the temperature must matter"
    assert model.training, "score must leave the mode alone"
    assert sorted(i for g in batches([3, 9, 1, 9], 18) for i in g) == [0, 1, 2, 3]
    raises(ValueError, lambda: score(model, got, 0.0), "temperature 1")
    raises(ValueError, lambda: score(build("inkling2"), got, 0.5), "softcap")


def test_detects_a_changed_weight():
    model = build("qwen3")
    got = rollouts(model)
    with torch.no_grad():
        # (not k_proj: the qk-norm after it cancels a scale)
        model.blocks[1].gqa.v_proj.weight.mul_(1.01)
    report = compare(got, score(model, got))
    assert report["max_abs"] > 1e-3, report
    # compare must not touch the global rng
    torch.manual_seed(7)
    want = torch.rand(1).item()
    torch.manual_seed(7)
    compare(got, score(model, got))
    assert torch.rand(1).item() == want


if __name__ == "__main__":
    run_all(globals())
