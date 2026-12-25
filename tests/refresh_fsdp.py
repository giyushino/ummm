"""
rollouts from a model sharded by fsdp: after optimizer steps, every rank's
inference copy equals the gathered training weights exactly, and every rank
samples what one process with those weights would.

run (gloo/cpu, 2 and 3 ranks): python tests/refresh_fsdp.py
"""

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from common import MODELS, VOCAB, build, prompts, raises, reference

from torchure.core.mesh import Mesh
from torchure.parallelism.fsdp2 import FSDP
from ummm import Engine, Request

# widths that 2 and 3 ranks don't divide
MODELS["qwen3"][1]["ffn_dim"] = 131
MODELS["llama3"][1]["ffn_dim"] = 131


def train_step(model, fsdp, optimizer, step):
    g = torch.Generator().manual_seed(100 * step + dist.get_rank())
    ids = torch.randint(0, VOCAB, (2, 12), generator=g)
    logits = model(ids).float()
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)).backward()
    fsdp.sync()
    optimizer.step()
    optimizer.zero_grad()


def check(name: str, mesh):
    model = build(name).train()
    fsdp = FSDP(model, mesh, model.blocks, shard_dim="dp", replicate_dim=None,
                param_dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # fp32 rollouts, so that they can be compared token by token
    e = Engine(fsdp, max_slots=3, max_len=48, verbose=False)
    half = Engine(fsdp, max_slots=1, max_len=48, dtype=torch.bfloat16, verbose=False)
    # each rank its own prompts
    requests = [Request(p, n=2, max_new_tokens=9, seed=i)
                for i, p in enumerate(prompts((5, 21, 13), seed=dist.get_rank()))]
    seen = []
    for step in range(3):
        if step:
            train_step(model, fsdp, optimizer, step)
            e.refresh_weights(fsdp)
            half.refresh_weights(fsdp)
        full = dict(fsdp.full_params())
        for n, p in e.model.named_parameters():
            assert torch.equal(p, full[n]), f"{name} {n}: not the training weight"
        for n, p in half.model.named_parameters():
            assert torch.equal(p, full[n].bfloat16()), f"{name} {n}: not its bf16 cast"
        rollouts = e.generate(requests)
        seen.append([r.tokens for r in rollouts])
        plain = build(name)
        plain.load_state_dict(full, strict=False)
        for r in rollouts:
            assert r.tokens == reference(plain, requests[r.request], r.sample)[0], (name, step)
    assert seen[0] != seen[1] != seen[2], "training changed nothing"
    # a shard is not a weight
    raises(ValueError, lambda: e.refresh_weights(model), "FSDP object")


def worker(rank: int, world_size: int, port: int):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=120))
    mesh = Mesh({"dp": world_size})
    for name in ("qwen3", "llama3"):    # tied and untied
        check(name, mesh)
        if rank == 0:
            print(f"ok  {name} on {world_size} ranks", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for world_size in (2, 3):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(worker, (world_size, port), nprocs=world_size)
