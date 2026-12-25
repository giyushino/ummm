"""
an engine that reads the trainer's own weights: it samples what the trainer's
model would, before and after optimizer steps, and never writes to it.

run: python tests/share.py [test names]
"""

import functools

import torch
from common import MODELS, VOCAB, build, raises, run_all
from engine import engine, mixed_requests, same


def step(model) -> None:
    """one real optimizer step, large enough to change what is sampled."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
    ids = torch.randint(0, VOCAB, (2, 12), generator=torch.Generator().manual_seed(0))
    model.train()
    model(ids).float().logsumexp(-1).mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def check_share(name: str):
    model, requests = build(name), mixed_requests()
    e = engine(model, share=True)
    mine, theirs = dict(e.model.named_parameters()), dict(model.named_parameters())
    assert mine.keys() == theirs.keys()
    assert all(mine[k].data_ptr() == theirs[k].data_ptr() for k in mine), "a copy was made"
    assert not any(p.requires_grad for p in mine.values())
    before = e.generate(requests)
    same(model.eval(), requests, before)
    kept = {k: p.detach().clone() for k, p in theirs.items()}
    assert all(p.requires_grad for p in theirs.values())
    step(model)
    assert any(not torch.equal(kept[k], theirs[k]) for k in kept)
    e.refresh_weights()
    after = e.generate(requests)
    same(model.eval(), requests, after)
    assert [r.tokens for r in after] != [r.tokens for r in before]
    assert {r.weight_version for r in after} == {1}


for _name in MODELS:
    globals()[f"test_share_{_name}"] = functools.partial(check_share, _name)


def test_replaced_tensors():
    """a trainer that puts new tensors in place of the old is followed too."""
    model, other, requests = build("qwen3"), build("qwen3", seed=5), mixed_requests()
    e = engine(model, share=True)
    e.generate(requests)
    for p, new in zip(model.parameters(), other.parameters(), strict=True):
        p.data = new.data.clone()
    e.runner.warm = True
    e.runner.graphs[1] = None
    e._follow()
    assert not e.runner.graphs and not e.runner.warm, "graphs hold the old addresses"
    same(other, requests, e.generate(requests))
    model.to(torch.float64)
    raises(ValueError, lambda: e.generate(requests), "make a new engine")


def test_refuses():
    model, other = build("qwen3"), build("qwen3", seed=5)
    raises(ValueError, lambda: engine(model, share=True, dtype=torch.bfloat16), "autocast=True")
    raises(ValueError, lambda: engine(model, share=True, copy=False), "share=True")
    raises(ValueError, lambda: engine(model, share=True).refresh_weights(other), "trainer's")
    raises(ValueError, lambda: engine(model).refresh_weights(), "needs a source")


if __name__ == "__main__":
    run_all(globals())
