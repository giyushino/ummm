"""
PROTOTYPE, to measure throughput: some gpus only train (fsdp), the others only sample, at
the same time. samplers never stop: they take prompts as slots empty, and new weights
while rollouts run. so the policy that is trained is newer than the one sampled from, and
the loss here does not correct for that (no ratio): `lag` says by how many updates.

    torchrun --nproc-per-node 4 examples/grpo_split.py --trainers 2 --model Qwen/Qwen3-4B

ranks 0.. train, the rest sample. rollouts travel through the process group's store, in the
order they finish; weights by broadcast from rank 0.
"""

import argparse
import json
import os
import pickle
import random
import time
from dataclasses import replace

import grpo
import torch
import torch.distributed as dist

from torchure.parallelism.fsdp2 import FSDP
from ummm import Engine, Request, SamplingParams, load


class Trainers:
    """the part of a mesh that fsdp needs, over the first `count` ranks."""

    def __init__(self, count: int):
        self.count, self.group = count, dist.new_group(range(count))

    def size(self, dim):
        return self.count

    def get_group(self, dim):
        return self.group

    def coordinate(self, dim):
        return dist.get_rank()


def prompt(task, seed: int, index: int):
    """the index-th prompt of the run and its answer, on any rank."""
    return task.batch(random.Random(seed * 1_000_003 + index), 1)[0]


def trainer(args, model, mesh, wire, store) -> None:
    rank = dist.get_rank()
    grpo.ranks = lambda: (rank, args.trainers)
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")   # (no graphs here)
    model.to("cuda")
    fsdp = FSDP(model, mesh, model.blocks, shard_dim="dp", replicate_dim=None, param_dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    model.activation_checkpointing = args.checkpointing
    grpo.rehearse(model, optimizer, width=args.max_new_tokens + 128, batch_tokens=args.batch_tokens,
                  autocast=False, fsdp=fsdp)
    if rank == 0:
        store.set("names", pickle.dumps([name for name, _ in fsdp.full_params(torch.bfloat16)]))
    else:
        for _ in fsdp.full_params(torch.bfloat16):
            pass
    dist.barrier()
    last = time.perf_counter()
    for step in range(args.steps):
        rollouts, rewards, lags = [], [], []
        for index in range(step * args.prompts, (step + 1) * args.prompts):
            group, scores, version = pickle.loads(store.get(f"group/{index}"))
            rollouts += [replace(r, request=index) for r in group]
            rewards += scores
            lags.append(step - version)
        torch.cuda.synchronize()
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        norm = grpo.update(model, optimizer, rollouts, grpo.advantages(rewards, args.samples),
                           batch_tokens=args.batch_tokens, autocast=False, fsdp=fsdp)
        torch.cuda.synchronize()
        trained = time.perf_counter()
        if rank == 0:
            store.set("version", str(step + 1))
        for _, tensor in fsdp.full_params(torch.bfloat16):
            if rank == 0:
                dist.broadcast(tensor.contiguous(), 0, group=wire)
        torch.cuda.synchronize()
        now = time.perf_counter()
        if rank == 0:
            tokens = sum(len(r.tokens) for r in rollouts)
            print(json.dumps({
                "step": step, "reward": round(sum(rewards) / len(rewards), 4), "grad_norm": round(norm, 3),
                "tokens": tokens, "mean_length": round(tokens / len(rollouts)),
                "wait": round(began - last, 2), "train": round(trained - began, 2),
                "send": round(now - trained, 2), "step_seconds": round(now - last, 2),
                "tokens_per_second": round(tokens / (now - last)),
                "train_tokens_per_second": round(tokens / (trained - began)),
                "lag": round(sum(lags) / len(lags), 2), "waiting_groups": store.add("done", 0) - index - 1,
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
        last = now


def sampler(args, llm, task, wire, store) -> None:
    engine = Engine(llm.engine.model, device="cuda", max_slots=args.slots, max_len=args.max_new_tokens + 128,
                    compile=True, paged=True, stop_ids=llm.stop_ids, spare=2 * 2**30,
                    verbose=dist.get_rank() == args.trainers)
    engine.warmup()
    dist.barrier()
    names = pickle.loads(store.get("names"))
    shapes = {name: p.shape for name, p in engine.model.named_parameters()}
    version, turn, claimed, groups, tokens = 0, 0, None, {}, 0
    began = time.perf_counter()

    def incoming():
        for name in names:
            tensor = torch.empty(shapes[name], dtype=torch.bfloat16, device="cuda")
            dist.broadcast(tensor, 0, group=wire)
            yield name, tensor

    while version < args.steps:
        turn += 1
        if turn % 8 == 0 or not engine.busy:
            newest = int(store.get("version"))
            while version < newest:
                engine.refresh_weights(incoming(), live=True)
                version += 1
        while engine.running + engine.waiting + args.samples <= args.slots:
            if claimed is None:
                claimed = store.add("claimed", 1) - 1
            if claimed >= (version + 1 + args.max_lag) * args.prompts:
                break       # far enough ahead of the trainer
            ids, answer = prompt(task, args.seed, claimed)
            index = engine.submit(Request(ids, n=args.samples, max_new_tokens=args.max_new_tokens,
                                          sampling=SamplingParams(temperature=1.0), seed=claimed))
            groups[index], claimed = ([], answer, version), None
        if not engine.busy:
            time.sleep(0.005)
        for r in engine.step():
            group, answer, since = groups[r.request]
            group.append(r)
            tokens += len(r.tokens)
            if len(group) == args.samples:
                scores = [task.reward(x.tokens, answer) for x in group]
                store.set(f"group/{store.add('done', 1) - 1}", pickle.dumps((group, scores, since)))
                del groups[r.request]
    print(json.dumps({"sampler": dist.get_rank(), "finished_tokens_per_second":
                      round(tokens / (time.perf_counter() - began))}), flush=True)
    os._exit(0)     # (rollouts nobody will train on are still running)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name, value in (("trainers", 2), ("steps", 6), ("prompts", 32), ("samples", 8), ("slots", 192),
                        ("max-new-tokens", 3968), ("batch-tokens", 12_288), ("max-lag", 2), ("digits", 4),
                        ("seed", 0)):
        parser.add_argument(f"--{name}", type=int, default=value)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))
    mesh = Trainers(args.trainers)
    wire = dist.new_group([0, *range(args.trainers, dist.get_world_size())])
    store = dist.distributed_c10d._get_default_store()
    if dist.get_rank() == 0:
        store.set("version", "0")
    llm = load(args.model, device="cpu", max_slots=1, max_len=64, quiet=True)
    task = grpo.Arithmetic(llm.tokenizer, llm.chat_format, not args.no_think, args.digits)
    if dist.get_rank() < args.trainers:
        trainer(args, llm.engine.model.requires_grad_(True), mesh, wire, store)
        time.sleep(3)       # the store lives in rank 0
        os._exit(0)
    sampler(args, llm, task, wire, store)


if __name__ == "__main__":
    main()
