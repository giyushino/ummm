"""
grpo on one gpu, synchronous: sample with the engine, score, one policy update,
hand the new weights back. small on purpose: it is the test of the engine's api.

    python examples/grpo.py --tiny                    # cpu, a minute
    python examples/grpo.py --tiny --lr 0             # the control: must stay flat
    python examples/grpo.py --model Qwen/Qwen3-0.6B   # two-digit arithmetic, one gpu

with a single update per batch the policy ratio is 1, so the gradient of the
objective is that of a likelihood weighted by the advantages, which the fused
loss already computes. several updates per batch would need the ratio.
"""

import argparse
import contextlib
import json
import random
import re

import torch

from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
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


def update(model, optimizer, rollouts, adv, *, batch_tokens: int, autocast: bool) -> float:
    """one step on all rollouts, in micro-batches of similar length."""
    device = next(model.parameters()).device
    total = sum(len(r.tokens) for r in rollouts)
    optimizer.zero_grad(set_to_none=True)
    for batch in batches([len(r.prompt_ids) + len(r.tokens) - 1 for r in rollouts], batch_tokens):
        ids, labels = pad([rollouts[i] for i in batch], device)
        weights = torch.tensor([adv[i] for i in batch], device=device)[:, None].expand(labels.shape)
        with (torch.autocast(device.type, dtype=torch.bfloat16) if autocast
              else contextlib.nullcontext()):
            loss = policy_loss(model, ids, labels, weights)
        # the loss is a mean over this micro-batch's tokens; undo that
        (loss * (labels != -100).sum() / total).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    model.balance_step()    # moe router biases move once per optimizer step
    return norm.item()


def train(model, task, *, steps: int, lr: float, prompts: int = 8, n: int = 8,
          max_new_tokens: int = 16, seed: int = 0, sampling: SamplingParams | None = None,
          batch_tokens: int = 16_384, stop_ids=(), log=print, **engine_options) -> list[float]:
    """
    mean reward per step. task: batch(rng, count) -> [(prompt ids, answer)] and
    reward(tokens, answer) -> float.
    """
    sampling = sampling or SamplingParams(temperature=1.0)
    if not sampling.is_exact or sampling.temperature != 1:
        raise ValueError(f"{sampling}: grpo needs temperature 1 and no top-k / top-p, or the "
                         "recorded logprobs are not those of the policy being trained")
    if getattr(model, "loop_dist", None) is not None:
        raise ValueError("a random-depth model trains another policy than it samples from")
    cuda = next(model.parameters()).is_cuda
    # fp32 weights under bf16 autocast, on both sides: the same rounding
    engine = Engine(model, max_slots=prompts * n, autocast=cuda, stop_ids=stop_ids, **engine_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    history = []
    for step in range(steps):
        batch = task.batch(rng, prompts)
        rollouts = engine.generate([
            Request(prompt, n=n, max_new_tokens=max_new_tokens, sampling=sampling,
                    seed=rng.getrandbits(62)) for prompt, _ in batch])
        rewards = [task.reward(r.tokens, batch[r.request][1]) for r in rollouts]
        history.append(sum(rewards) / len(rewards))
        # before the update, while the two sides hold the same weights
        drift = compare(rollouts, score(model, rollouts, autocast=cuda)) if step % 10 == 0 else None
        model.train()
        norm = update(model, optimizer, rollouts, advantages(rewards, n),
                      batch_tokens=batch_tokens, autocast=cuda)
        engine.refresh_weights(model)
        if log:
            log(json.dumps({
                "step": step, "reward": round(history[-1], 4), "grad_norm": round(norm, 4),
                "tokens_per_second": round(engine.stats["output_tokens_per_second"]),
                "occupancy": round(engine.stats["occupancy"], 3),
                **({"drift_mean": drift["mean"], "drift_max": drift["max_abs"]} if drift else {}),
            }))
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
    """products of two-digit numbers; reward 1 when the last number written is right."""

    def __init__(self, tokenizer, chat):
        self.tokenizer, self.chat = tokenizer, chat

    def batch(self, rng, count):
        out = []
        for _ in range(count):
            a, b = rng.randint(11, 99), rng.randint(11, 99)
            text = f"What is {a} * {b}? Think briefly, then end with the number."
            out.append((self.chat.encode([{"role": "user", "content": text}], enable_thinking=False),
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
    args = parser.parse_args()
    options = {"n": args.samples, "seed": args.seed}

    def pick(value, default):       # (0 is a value: --lr 0 is the control)
        return default if value is None else value

    if args.tiny:
        model = tiny_model(args.seed)
        train(model, LowTokens(64), steps=pick(args.steps, 30), lr=pick(args.lr, 3e-3),
              prompts=args.prompts or 8, max_new_tokens=args.max_new_tokens or 8, max_len=32, **options)
        return

    from ummm import load

    # fp32 on the cpu, for the weights, tokenizer and template. its engine is
    # not the one we sample from: the policy needs gradients, that one has none
    llm = load(args.model, device="cpu", max_slots=1, max_len=64, quiet=True)
    model = llm.engine.model.requires_grad_(True).to("cuda" if torch.cuda.is_available() else "cpu")
    new = args.max_new_tokens or 256
    train(model, Arithmetic(llm.tokenizer, llm.chat_format), steps=pick(args.steps, 100),
          lr=pick(args.lr, 2e-6), prompts=args.prompts or 16, max_new_tokens=new, max_len=new + 128,
          stop_ids=llm.stop_ids, compile=args.compile, **options)


if __name__ == "__main__":
    main()
