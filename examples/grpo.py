"""
grpo, synchronous: sample with the engine, score, one policy update, hand the new
weights back. small on purpose: it is the test of the engine's api.

    python examples/grpo.py --tiny                    # cpu, a minute
    python examples/grpo.py --tiny --lr 0             # the control: must stay flat
    python examples/grpo.py --model Qwen/Qwen3-0.6B   # two-digit arithmetic, one gpu
    torchrun --nproc-per-node 2 examples/grpo.py --compile --sleep weights      # fsdp

on several gpus every rank samples with its own engine and takes prompts from one
queue as it has room. then all ranks get all rollouts, and split the update into
equally many micro-batches of similar size: fsdp needs the same forwards everywhere.

with a single update per batch the policy ratio is 1, so the gradient of the
objective is that of a likelihood weighted by the advantages, which the fused
loss already computes. several updates per batch would need the ratio.
"""

import argparse
import contextlib
import itertools
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.distributed as dist

from torchure.core.collective import all_reduce
from torchure.core.grad_helper import clip_grad_norm
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.checkpoint.checkpointer import Checkpointer
from torchure.checkpoint.layout import ShardLayout
from ummm import Engine, Request, SamplingParams
from ummm.drift import batches, compare, pad, score


def advantages(rewards: list[float], n: int) -> list[float]:
    """rewards of consecutive groups of n, normalized within each group."""
    groups = torch.tensor(rewards, dtype=torch.float64).view(-1, n)
    centred = groups - groups.mean(1, keepdim=True)
    # a group that all scored the same teaches nothing: 0, not 0 / 0
    return (centred / (groups.std(1, correction=0, keepdim=True) + 1e-6)).flatten().tolist()


def policy_loss(model, ids, labels, weights) -> torch.Tensor:
    """mean over generated tokens of advantage x -logprob, at temperature 1."""
    hidden = model(ids, return_final_hidden=True)
    return fused_linear_cross_entropy(
        hidden, model.lm_head.weight, labels, weights=weights, softcap=model.logit_softcap)


def ranks() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


_turns = itertools.count()      # a new queue each time; every rank counts alike


def collect(engine, requests, reward, pool) -> tuple[list, list[float], list[float]]:
    """
    (rollouts, their rewards, seconds each rank sampled), the same on every rank and
    in request then sample order. reward(rollout) runs in `pool` while others are
    still being sampled. which rank samples what depends on timing; the tokens
    don't, up to rounding.
    """
    rank, world = ranks()
    local, key = itertools.count(), f"grpo/{next(_turns)}"
    store = dist.distributed_c10d._get_default_store() if world > 1 else None

    def claim() -> int:
        return next(local) if store is None else store.add(key, 1) - 1

    began, mine, scored, more = time.perf_counter(), {}, [], True
    while more or engine.busy:
        # (no more than there are slots for: the rest may start sooner elsewhere)
        while more and (not engine.busy or engine.running + engine.waiting + requests[0].n
                        <= engine.max_slots):
            index = claim()
            if more := index < len(requests):
                mine[engine.submit(requests[index])] = index
        for r in engine.step():
            r = replace(r, request=mine[r.request])
            scored.append((r, pool.submit(reward, r)))
    seconds = time.perf_counter() - began
    out = [([(r, f.result()) for r, f in scored], seconds)]
    if world > 1:
        out = [None] * world
        dist.all_gather_object(out, ([(r, f.result()) for r, f in scored], seconds))
    pairs = sorted((p for part, _ in out for p in part), key=lambda p: (p[0].request, p[0].sample))
    assert len(pairs) == sum(r.n for r in requests), "a rollout was lost"
    return [r for r, _ in pairs], [x for _, x in pairs], [s for _, s in out]


def shares(widths: list[int], batch_tokens: int, world: int) -> list[list[tuple[list[int], float]]]:
    """
    for each rank its micro-batches (indices, 1), equally many. neighbours are of
    similar size, so what the ranks compute at the same time is too. a rank that
    comes out short repeats a batch of one with weight 0.
    """
    if world > 1:       # (or few rollouts would all be one rank's)
        batch_tokens = min(batch_tokens, -(-sum(widths) // world))
    todo = [(batch, 1.0) for batch in batches(widths, batch_tokens)]
    shortest = min(range(len(widths)), key=widths.__getitem__)
    todo += [([shortest], 0.0)] * (-len(todo) % world)
    return [todo[rank::world] for rank in range(world)]


def update(model, optimizer, rollouts, adv, *, batch_tokens: int, autocast: bool, fsdp=None) -> float:
    """one step on all rollouts, in micro-batches of similar length. every rank passes the same."""
    device = next(model.parameters()).device
    rank, world = ranks() if fsdp is not None else (0, 1)
    total = sum(len(r.tokens) for r in rollouts)
    optimizer.zero_grad(set_to_none=True)
    widths = [len(r.prompt_ids) + len(r.tokens) - 1 for r in rollouts]
    for batch, real in shares(widths, batch_tokens, world)[rank]:
        ids, labels = pad([rollouts[i] for i in batch], device)
        weights = torch.tensor([adv[i] * real for i in batch], device=device)[:, None].expand(labels.shape)
        with (torch.autocast(device.type, dtype=torch.bfloat16) if autocast
              else contextlib.nullcontext()):
            loss = policy_loss(model, ids, labels, weights)
        # the loss is a mean over this micro-batch's tokens; undo that. (fsdp
        # averages over the ranks, and this is a sum)
        (loss * (labels != -100).sum() / total * world).backward()
    if fsdp is None:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    else:
        fsdp.sync()
        norm = clip_grad_norm(model.parameters(), fsdp.mesh, 1.0, shard_dims=(fsdp.shard_dim,))
    optimizer.step()
    # moe router biases move once per optimizer step
    model.balance_step(None if fsdp is None else
                       lambda load: all_reduce(load, fsdp.mesh, fsdp.shard_dim, "sum"))
    optimizer.zero_grad(set_to_none=True)       # the engine may want the memory
    return norm.item()


@contextlib.contextmanager
def growing_segments():
    """
    training's batches differ in shape and leave the memory in pieces: 6 of 93 GiB at 4b.
    these segments don't, but a cuda graph can't be recorded with them (torch 2.14), so
    the engine has to work outside.
    """
    torch.cuda.empty_cache()
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    try:
        yield
    finally:
        torch.cuda.empty_cache()
        torch.cuda.memory._set_allocator_settings("expandable_segments:False")


def rehearse(model, optimizer, *, width: int, batch_tokens: int, autocast: bool, fsdp=None) -> int:
    """
    one update on the largest micro-batches there can be, which changes nothing, before
    anybody plans memory: then the optimizer's state and nccl's buffers exist, and what
    comes back is measured: bytes an update takes beyond what is allocated between two.
    """
    world = ranks()[1] if fsdp is not None else 1
    count = 2 * world * max(1, batch_tokens // width)       # (the second also holds gradients)
    fake = [SimpleNamespace(prompt_ids=[0], tokens=[0] * width)] * count
    buffers = [b.clone() for b in model.buffers()]          # router biases move in an update
    rates = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = 0.0
    model.train()
    try:
        for _ in range(2):      # the second is measured: the state exists from its start
            torch.cuda.reset_peak_memory_stats()
            # (advantages of zero: every gradient is 0, and so are adamw's averages)
            update(model, optimizer, fake, [0.0] * count, batch_tokens=max(batch_tokens, width),
                   autocast=autocast, fsdp=fsdp)
    except torch.OutOfMemoryError as error:
        raise RuntimeError(f"an update with micro-batches of {batch_tokens} tokens doesn't fit even "
                           "without the engine: lower batch_tokens, or use checkpointing") from error
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate
    for state in optimizer.state.values():
        state["step"].zero_()
    with torch.no_grad():
        for b, old in zip(model.buffers(), buffers, strict=True):
            b.copy_(old)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
    torch.cuda.empty_cache()
    return peak


class Checkpoints:
    """the policy, adamw's state and where the loop is, by torchure's checkpointer: any number of ranks."""

    def __init__(self, path: str, model, optimizer, fsdp):
        self.model, self.optimizer, self.fsdp = model, optimizer, fsdp
        self.rank, world = ranks() if fsdp is not None else (0, 1)
        self.files = Checkpointer(path, self.rank, world, async_save=True)

    def _layout(self):
        return ShardLayout.of(self.model, self.fsdp, None if self.fsdp is None else self.fsdp.mesh)

    def save(self, step: int, rng: random.Random, history: list[float]) -> None:
        """after `step` steps. returns once the weights are copied; the files are written behind it."""
        self.files.begin(step)
        self.files.save_model(self.model, step, self._layout())
        self.files.save_optimizer(self.optimizer, step, self._layout(), model=self.model)
        if self.rank == 0:
            self.files.save_trainer({"rng": rng.getstate(), "history": history}, step)
        self.files.commit(step, keep_last_n=2 if self.rank == 0 else None)     # (one rank deletes)

    def resume(self, rng: random.Random) -> list[float]:
        """load the newest one, if any; returns the rewards so far."""
        step = self.files.latest()
        if step is None:
            return []
        rates = [group["lr"] for group in self.optimizer.param_groups]
        self.files.load_model(self.model, step, self._layout())
        self.files.load_optimizer(self.optimizer, step, self._layout(), model=self.model)
        for group, rate in zip(self.optimizer.param_groups, rates, strict=True):
            group["lr"] = rate      # this run's, not the saved one's
        state = self.files.load_trainer(step)
        version, inner, gauss = state["rng"]
        rng.setstate((version, tuple(inner), gauss))
        return list(state["history"])


class Phases:
    """seconds of each part of a step, the gpu's work included."""

    def __init__(self, cuda: bool):
        self.cuda, self.seconds = cuda, {}
        self.at = time.perf_counter()

    def lap(self, name: str) -> None:
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.seconds[name], self.at = round(now - self.at, 3), now


def train(model, task, *, steps: int, lr: float, prompts: int = 8, n: int = 8,
          max_new_tokens: int = 16, seed: int = 0, sampling: SamplingParams | None = None,
          batch_tokens: int = 16_384, stop_ids=(), log=print, fsdp=None, sleep: str | None = None,
          max_slots: int | None = None, compile_train: bool = False, checkpointing: bool = False,
          save: str | None = None, save_every: int = 20, **engine_options) -> list[float]:
    """
    mean reward per step. task: batch(rng, count) -> [(prompt ids, answer)] and
    reward(tokens, answer) -> float, called from several threads.

    fsdp       the FSDP object `model` is sharded by; prompts is then of all ranks
    sleep      what the engine gives back while training: "cache" or "weights" (both)
    max_slots  per rank. default: all samples at once. with fewer, a rank that is
               done early takes more prompts
    compile_train   compile the update's blocks (for any batch shape)
    checkpointing   recompute activations in the backward: room for larger batch_tokens
    save            a directory for a checkpoint every `save_every` steps and after the last. a
                    run that finds one there goes on from it; steps counts from the very start
    """
    if sleep not in (None, "cache", "weights"):
        raise ValueError(f"sleep {sleep!r} is not 'cache' or 'weights'")
    sampling = sampling or SamplingParams(temperature=1.0)
    if not sampling.is_exact or sampling.temperature != 1:
        raise ValueError(f"{sampling}: grpo needs temperature 1 and no top-k / top-p, or the "
                         "recorded logprobs are not those of the policy being trained")
    if getattr(model, "loop_dist", None) is not None:
        raise ValueError("a random-depth model trains another policy than it samples from")
    cuda = next(model.parameters()).is_cuda
    rank, world = ranks() if fsdp is not None else (0, 1)
    # the same rounding on both sides. fsdp computes in bf16. one gpu has fp32 weights
    # under bf16 autocast, and the engine can read those very tensors
    autocast = cuda and fsdp is None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, fused=cuda)
    model.activation_checkpointing = checkpointing
    max_len, spare = engine_options["max_len"], 0
    if cuda:
        with growing_segments():
            needs = rehearse(model, optimizer, width=max_len, batch_tokens=batch_tokens,
                             autocast=autocast, fsdp=fsdp)
        # asleep, the engine is out of the way. (1 GiB: what lies between tensors)
        spare = needs * (sleep is None) + 2**30
    rng, history = random.Random(seed), []
    checkpoints = Checkpoints(save, model, optimizer, fsdp) if save else None
    if checkpoints:
        history = checkpoints.resume(rng)
        if cuda:
            torch.cuda.empty_cache()
    engine = Engine(model if fsdp is None else fsdp, spare=spare, max_slots=max_slots or -(-prompts // world) * n,
                    autocast=autocast, share=fsdp is None and sleep != "weights", stop_ids=stop_ids,
                    **engine_options)
    engine.warmup()
    if compile_train:       # (after the engine took its copy, and fsdp its hooks)
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=True)
    if cuda:        # does everything fit while training, before an hour is spent on finding out
        if sleep:
            engine.sleep(weights=sleep == "weights")
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if log and rank == 0:
            log(f"memory: an update takes {needs / 2**30:.1f} GiB at its peak and finds {free / 2**30:.1f}")
        if needs > free:
            raise RuntimeError(f"an update needs {needs / 2**30:.1f} GiB and the engine leaves "
                               f"{free / 2**30:.1f}: lower batch_tokens, or let it sleep")
        if sleep == "weights":
            engine.refresh_weights(model if fsdp is None else fsdp)
        engine.wake()
    with ThreadPoolExecutor(8) as pool:
        for step in range(len(history), steps):
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            if world > 1:       # or the first to be ready takes all prompts of the first step
                dist.barrier()
            phases = Phases(cuda)
            batch = task.batch(rng, prompts)
            requests = [Request(prompt, n=n, max_new_tokens=max_new_tokens, sampling=sampling,
                                seed=rng.getrandbits(62)) for prompt, _ in batch]
            rollouts, rewards, sampled = collect(
                engine, requests, lambda r, batch=batch: task.reward(r.tokens, batch[r.request][1]), pool)
            phases.lap("rollout")       # with the wait for rewards and the slowest rank
            occupancy = engine.stats["occupancy"]
            peak = [torch.cuda.max_memory_allocated() / 2**30] if cuda else []
            history.append(sum(rewards) / len(rewards))
            if sleep:
                engine.sleep(weights=sleep == "weights")
                phases.lap("sleep")
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            # before the update, while the two sides hold the same weights
            drift = None
            if step % 10 == 0:
                # (every rank scores the same ones: the forwards are collective)
                some = rollouts if world == 1 else rollouts[:: max(1, len(rollouts) // 64)]
                drift = compare(some, score(model, some, autocast=autocast))
                if fsdp is not None:
                    fsdp.reshard()      # no backward comes to do it
                phases.lap("drift")
            model.train()
            with growing_segments() if cuda else contextlib.nullcontext():
                norm = update(model, optimizer, rollouts, advantages(rewards, n),
                              batch_tokens=batch_tokens, autocast=autocast, fsdp=fsdp)
            phases.lap("train")
            if cuda:
                peak.append(torch.cuda.max_memory_allocated() / 2**30)
            engine.refresh_weights(model if fsdp is None else fsdp)
            phases.lap("refresh")
            if sleep:
                engine.wake()
                phases.lap("wake")
            if checkpoints and ((step + 1) % save_every == 0 or step + 1 == steps):
                checkpoints.save(step + 1, rng, history)
                phases.lap("save")
            if log and rank == 0:
                lengths = sorted(len(r.tokens) for r in rollouts)
                widths = [len(r.prompt_ids) + len(r.tokens) - 1 for r in rollouts]
                padded = sum(len(b) * widths[b[0]] for b in batches(widths, batch_tokens))
                took = sum(phases.seconds.values())
                log(json.dumps({
                    "step": step, "reward": round(history[-1], 4), "grad_norm": round(norm, 4),
                    # of all ranks, until the last was done
                    "tokens_per_second": round(sum(len(r.tokens) for r in rollouts) / max(sampled)),
                    "occupancy": round(occupancy, 3), "seconds": phases.seconds,
                    "step_seconds": round(took, 2), "rollouts": len(lengths), "tokens": sum(lengths),
                    "length_p50_p90_max": [lengths[len(lengths) // 2], lengths[len(lengths) * 9 // 10],
                                           lengths[-1]],
                    "train_tokens_per_second": round(sum(widths) / max(phases.seconds["train"], 1e-6)),
                    "real_share": round(sum(widths) / padded, 3),
                    "peak_gib_rollout_train": [round(x, 1) for x in peak],
                    **({"rank_seconds": [round(s, 3) for s in sampled]} if world > 1 else {}),
                    **({"drift_mean": drift["mean"], "drift_max": drift["max_abs"]} if drift else {}),
                }))
    if checkpoints:
        checkpoints.files.close()
    return history


class LowTokens:
    """reward: the share of generated ids below vocab / 4. learnable from nothing."""

    def __init__(self, vocab: int):
        self.vocab = vocab

    def batch(self, rng, count):
        return [([rng.randrange(self.vocab) for _ in range(rng.randint(2, 8))], None)
                for _ in range(count)]

    def reward(self, tokens, answer):
        return sum(t < self.vocab // 4 for t in tokens) / len(tokens)


class Arithmetic:
    """products of numbers; reward 1 when the last number written is right."""

    def __init__(self, tokenizer, chat, think: bool = False, digits: int = 2):
        self.tokenizer, self.chat, self.think, self.digits = tokenizer, chat, think, digits

    def batch(self, rng, count):
        out = []
        for _ in range(count):
            a, b = (rng.randint(10 ** (self.digits - 1) + 1, 10 ** self.digits - 1) for _ in range(2))
            text = f"What is {a} * {b}? Think briefly, then end with the number."
            out.append((self.chat.encode([{"role": "user", "content": text}], enable_thinking=self.think),
                        a * b))
        return out

    def reward(self, tokens, answer):
        numbers = re.findall(r"\d+", self.tokenizer.decode(tokens).replace(",", ""))
        return float(bool(numbers) and int(numbers[-1]) == answer)


def tiny_model(seed: int = 0):
    from torchure.models.builder import build_model

    torch.manual_seed(seed)
    model = build_model("qwen3_dense", {
        "num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 32, "head_dim": 8,
        "vocab_size": 64, "ffn_dim": 64})
    model.init_weights()
    return model


def shard(model, dtype: torch.dtype | None = torch.bfloat16):
    """`model` split over all ranks. (the engine and the update reach it through this object.)"""
    from torchure.core.mesh import Mesh
    from torchure.parallelism.fsdp2 import FSDP

    if not next(model.parameters()).is_cuda:
        dtype = None        # (as the engine: bf16 is for gpus)
    return FSDP(model, Mesh({"dp": dist.get_world_size()}), model.blocks, shard_dim="dp",
                replicate_dim=None, param_dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--prompts", type=int, default=None)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--paged", action="store_true", help="with --compile: see Engine")
    parser.add_argument("--slots", type=int, default=None, help="per rank; default: all samples")
    parser.add_argument("--sleep", choices=("cache", "weights"),
                        help="what the engine gives back while training")
    parser.add_argument("--think", action="store_true", help="let the model reason first: long rollouts")
    parser.add_argument("--digits", type=int, default=2, help="of the numbers to multiply")
    parser.add_argument("--batch-tokens", type=int, default=8_192, help="per micro-batch of the update")
    parser.add_argument("--compile-train", action="store_true")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--save", help="directory of checkpoints, to save to and to go on from")
    parser.add_argument("--save-every", type=int, default=20)
    args = parser.parse_args()
    options = {"n": args.samples, "seed": args.seed, "max_slots": args.slots, "sleep": args.sleep,
               "batch_tokens": args.batch_tokens, "compile_train": args.compile_train,
               "checkpointing": args.checkpointing, "save": args.save, "save_every": args.save_every}
    many = int(os.environ.get("WORLD_SIZE", 1)) > 1       # torchrun
    if many:
        cuda = torch.cuda.is_available() and not args.tiny
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if cuda else "gloo")

    def pick(value, default):       # (0 is a value: --lr 0 is the control)
        return default if value is None else value

    if args.tiny:
        model = tiny_model(args.seed)
        train(model, LowTokens(64), steps=pick(args.steps, 30), lr=pick(args.lr, 3e-3),
              prompts=args.prompts or 8, max_new_tokens=args.max_new_tokens or 8, max_len=32,
              fsdp=shard(model) if many else None, **options)
        if many:
            dist.destroy_process_group()
        return

    from ummm import load

    # fp32 on the cpu, for the weights, tokenizer and template. its engine is
    # not the one we sample from: the policy needs gradients, that one has none
    llm = load(args.model, device="cpu", max_slots=1, max_len=64, quiet=True)
    model = llm.engine.model.requires_grad_(True).to("cuda" if torch.cuda.is_available() else "cpu")
    new = args.max_new_tokens or 256
    train(model, Arithmetic(llm.tokenizer, llm.chat_format, args.think, args.digits), steps=pick(args.steps, 100),
          lr=pick(args.lr, 2e-6), prompts=args.prompts or 16, max_new_tokens=new, max_len=new + 128,
          stop_ids=llm.stop_ids, compile=args.compile, paged=args.paged,
          fsdp=shard(model) if many else None, **options)
    if many:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
