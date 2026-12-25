"""
the grpo example on a tiny cpu model.

run: python tests/grpo.py [test names]
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from common import MODELS, build, raises, run_all

from torchure.models.builder import build_model
from ummm import SamplingParams

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from grpo import LowTokens, advantages, policy_loss, tiny_model, train, update  # noqa: E402


def test_negative_weights():
    """the fused loss with signed weights has plain autograd's value and gradients."""
    for name in ("qwen3", "inkling2"):      # inkling2: with a logit softcap
        model = build(name)
        torch.manual_seed(0)
        ids, labels = torch.randint(0, 97, (3, 12)), torch.randint(0, 97, (3, 12))
        labels[0, :5] = labels[2, 7:] = -100
        weights = torch.randn(3, 12)
        assert (weights < 0).any()
        loss = policy_loss(model, ids, labels, weights)
        loss.backward()
        got = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        plain = F.cross_entropy(model(ids).flatten(0, 1).float(), labels.flatten(), reduction="none")
        want = (plain * weights.flatten()).sum() / (labels != -100).sum()
        want.backward()
        assert abs(loss.item() - want.item()) < 1e-5
        for k, p in model.named_parameters():
            if p.grad is not None:
                assert torch.allclose(got[k], p.grad, atol=2e-5, rtol=1e-3), (name, k)


def test_micro_batches():
    """splitting the update does not change it."""
    from types import SimpleNamespace

    after = []
    for batch_tokens in (10_000, 1):
        model = tiny_model()
        rolls = [SimpleNamespace(prompt_ids=[1, 2, 3], tokens=list(range(4, 6 + i))) for i in range(4)]
        update(model, torch.optim.SGD(model.parameters(), lr=1.0), rolls, [1.0, -1.0, 0.5, -0.5],
               batch_tokens=batch_tokens, autocast=False)
        after.append([p.detach().clone() for p in model.parameters()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*after, strict=True))


def test_advantages():
    out = advantages([1, 0, 0, 1, 5, 5, 5, 5], 4)
    assert all(abs(a - b) < 1e-4 for a, b in zip(out, [1, -1, -1, 1, 0, 0, 0, 0], strict=True))


def test_learns():
    """reward rises on three seeds, and is flat when nothing is learned."""
    def run(seed, lr):
        history = train(tiny_model(seed), LowTokens(64), steps=30, lr=lr, seed=seed, max_new_tokens=8,
                        max_len=32, log=None, verbose=False)
        return sum(history[:5]) / 5, sum(history[-5:]) / 5

    for seed in range(3):
        first, last = run(seed, 3e-3)
        print(f"    seed {seed}: {first:.3f} -> {last:.3f}")
        assert last > first + 0.2
        first, last = run(seed, 0.0)
        print(f"    seed {seed}, lr 0: {first:.3f} -> {last:.3f}")
        assert abs(last - first) < 0.08


def test_refuses():
    task = LowTokens(64)
    for sampling in (SamplingParams(0), SamplingParams(1.0, top_k=5), SamplingParams(0.7)):
        raises(ValueError, lambda s=sampling: train(tiny_model(), task, steps=1, lr=0, sampling=s),
               "temperature 1")
    kind, config = MODELS["looped"]
    raises(ValueError, lambda: train(build_model(kind, {**config, "loop_dist": "uniform"}), task,
                                     steps=1, lr=0), "random-depth")


if __name__ == "__main__":
    run_all(globals())
