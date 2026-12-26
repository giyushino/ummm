"""
the grpo example with fsdp: the same update as one process makes, whichever rank
sampled what, and every rank sees the same rollouts.

run (gloo/cpu, 2 and 3 ranks): python tests/grpo_fsdp.py
    (nccl): python tests/grpo_fsdp.py --gpus 0,1
"""

import argparse
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from common import on_ranks

from ummm import Engine, Request

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from grpo import LowTokens, collect, shard, shares, tiny_model, train, update  # noqa: E402


def same_everywhere(value) -> None:
    every = [None] * dist.get_world_size()
    dist.all_gather_object(every, value)
    assert all(v == every[0] for v in every), "the ranks disagree"


def check_shares() -> None:
    for world in (1, 2, 3, 4):
        for widths in ([5], [9, 3, 30, 4, 4, 12, 7], [10] * 40):
            for tokens in (1, 25, 10_000):
                parts = shares(widths, tokens, world)
                assert len({len(p) for p in parts}) == 1, "not equally many"
                assert sorted(i for p in parts for b, real in p if real for i in b) == list(range(len(widths)))


def check_update(device) -> None:
    """one step equals a single process's. (fp32: bf16 gathers would round.)"""
    rolls = [SimpleNamespace(prompt_ids=[1, 2, 3], tokens=list(range(4, 6 + 3 * i))) for i in range(5)]
    adv = [1.0, -1.0, 0.5, -0.5, 2.0]
    for batch_tokens in (10_000, 20, 1):
        want = tiny_model().to(device)
        norm = update(want, torch.optim.SGD(want.parameters(), lr=1.0), rolls, adv,
                      batch_tokens=batch_tokens, autocast=False)
        model = tiny_model().to(device)
        fsdp = shard(model, dtype=None)
        got = update(model, torch.optim.SGD(model.parameters(), lr=1.0), rolls, adv,
                     batch_tokens=batch_tokens, autocast=False, fsdp=fsdp)
        assert abs(got - norm) < 1e-4 * norm, (got, norm)
        full = dict(fsdp.full_params())
        for name, p in want.named_parameters():
            assert torch.allclose(full[name], p, atol=1e-5), (batch_tokens, name)


def check_collect(device) -> None:
    """few slots, and a slow rank: the others take its prompts, and nothing else changes."""
    model = tiny_model().to(device)
    requests = [Request([1 + i, 2, 3], n=2, max_new_tokens=(3, 20)[i % 2], seed=i) for i in range(16)]

    def engine():
        return Engine(model, max_slots=4, max_len=32, dtype=torch.float32, verbose=False)

    want = [r.tokens for r in engine().generate(requests)]
    e, step = engine(), Engine.step
    took = []
    if dist.get_rank() == 0:
        e.step = lambda: (time.sleep(0.05), step(e))[1]
    e.submit, submit = lambda r: (took.append(r), submit(r))[1], e.submit
    with ThreadPoolExecutor(2) as pool:
        rollouts, rewards, seconds = collect(e, requests, lambda r: len(r.tokens) + r.request, pool)
    assert [r.tokens for r in rollouts] == want
    assert rewards == [len(r.tokens) + r.request for r in rollouts]
    assert len(seconds) == dist.get_world_size()
    same_everywhere((want, rewards))
    counts = [None] * dist.get_world_size()
    dist.all_gather_object(counts, len(took))
    assert sum(counts) == 16 and counts[0] == min(counts) and counts[0] < max(counts), counts


def check_learns(device) -> None:
    model = tiny_model().to(device)
    history = train(model, LowTokens(64), steps=30, lr=3e-3, max_new_tokens=8, max_len=32, log=None,
                    fsdp=shard(model), sleep="weights", max_slots=16, verbose=False)
    same_everywhere(history)
    first, last = sum(history[:5]) / 5, sum(history[-5:]) / 5
    assert last > first + 0.2, (first, last)


def check_resume(device) -> None:
    """stopped after 3 steps and started again from the files: the run that wasn't stopped."""
    def run(steps, path):
        model = tiny_model().to(device)
        fsdp = shard(model)
        history = train(model, LowTokens(64), steps=steps, lr=3e-3, max_new_tokens=8, max_len=32, log=None,
                        fsdp=fsdp, sleep="weights", verbose=False, save=path, save_every=2)
        return history, dict(fsdp.full_params())

    path = [tempfile.mkdtemp() if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(path)
    want, weights = run(6, None)
    assert run(3, path[0])[0] == want[:3]
    got, resumed = run(6, path[0])
    assert got == want, (got, want)
    for name, p in weights.items():
        assert torch.equal(p, resumed[name]), name
    dist.barrier()
    if dist.get_rank() == 0:
        shutil.rmtree(path[0])


def worker(device) -> None:
    check_shares()
    for check in (check_update, check_collect, check_learns, check_resume):
        check(device)
        if dist.get_rank() == 0:
            print(f"ok  {check.__name__[6:]} on {dist.get_world_size()} ranks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", help="for example 0,1: nccl instead of gloo")
    on_ranks(worker, parser.parse_args().gpus)
