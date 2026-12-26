"""
rollouts from a model sharded by fsdp: after optimizer steps, every rank's
inference copy equals the gathered training weights exactly, and every rank
samples what one process with those weights would.

run (gloo/cpu, 2 and 3 ranks): python tests/refresh_fsdp.py
    (nccl): python tests/refresh_fsdp.py --gpus 0,1
"""

import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F
from common import MODELS, VOCAB, build, on_ranks, prompts, raises, reference

from torchure.core.mesh import Mesh
from torchure.parallelism.fsdp2 import FSDP
from ummm import Engine, Request

# widths that 2 and 3 ranks don't divide
MODELS["qwen3"][1]["ffn_dim"] = 131
MODELS["llama3"][1]["ffn_dim"] = 131


def train_step(model, fsdp, optimizer, step):
    g = torch.Generator().manual_seed(100 * step + dist.get_rank())
    ids = torch.randint(0, VOCAB, (2, 12), generator=g, device="cpu").to(next(model.parameters()).device)
    logits = model(ids).float()
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)).backward()
    fsdp.sync()
    optimizer.step()
    optimizer.zero_grad()


def on(device, name: str):
    """the same weights everywhere: made on the cpu."""
    with torch.device("cpu"):
        model = build(name)
    model.to(device)
    for m in model.modules():
        if hasattr(m, "init_buffers"):
            m.init_buffers()
    return model


def check(name: str, mesh, device):
    model = on(device, name).train()
    fsdp = FSDP(model, mesh, model.blocks, shard_dim="dp", replicate_dim=None,
                param_dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # fp32 rollouts, so that they can be compared token by token
    e = Engine(fsdp, max_slots=3, max_len=48, dtype=torch.float32, verbose=False)
    half = Engine(fsdp, max_slots=1, max_len=48, dtype=torch.bfloat16, verbose=False)
    # each rank its own prompts
    requests = [Request(p, n=2, max_new_tokens=9, seed=i)
                for i, p in enumerate(prompts((5, 21, 13), seed=dist.get_rank()))]
    seen = []
    for step in range(3):
        if step:
            train_step(model, fsdp, optimizer, step)
            if step == 2:
                e.sleep(weights=True)       # from nothing
            e.refresh_weights(fsdp)
            half.refresh_weights(fsdp)
        full = dict(fsdp.full_params())
        for n, p in e.model.named_parameters():
            assert torch.equal(p, full[n]), f"{name} {n}: not the training weight"
        for n, p in half.model.named_parameters():
            assert torch.equal(p, full[n].bfloat16()), f"{name} {n}: not its bf16 cast"
        rollouts = e.generate(requests)
        seen.append([r.tokens for r in rollouts])
        plain = on(device, name)
        plain.load_state_dict(full, strict=False)
        for r in rollouts:
            assert r.tokens == reference(plain, requests[r.request], r.sample)[0], (name, step)
    assert seen[0] != seen[1] != seen[2], "training changed nothing"
    # a shard is not a weight
    raises(ValueError, lambda: e.refresh_weights(model), "FSDP object")


def worker(device: torch.device):
    mesh = Mesh({"dp": dist.get_world_size()})
    with device:        # (what the reference decoder makes goes there)
        for name in ("qwen3", "llama3"):    # tied and untied
            check(name, mesh, device)
            if dist.get_rank() == 0:
                print(f"ok  {name} on {dist.get_world_size()} ranks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", help="for example 0,1: nccl instead of gloo")
    on_ranks(worker, parser.parse_args().gpus)
