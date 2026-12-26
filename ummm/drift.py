"""
does the sampler match the trainer? the same tokens through the TRAINING
forward (no state, right-padded, the trainer's kernels), against the logprobs
the engine recorded. rl divides one by the other, so a gap here is an error in
the policy ratio before any learning happens.
"""

import contextlib
import math
from collections.abc import Sequence

import torch

from torchure.loss.fused_linear_ce import fused_linear_cross_entropy


@torch.no_grad()
def score(model, rollouts: Sequence, temperature: float | None = None, autocast: bool | None = None,
          batch_tokens: int = 16_384) -> list[list[float]]:
    """
    the logprob of every generated token, as the training forward computes it.
    pass the trainer's own module, or one in its dtype: the regime is part of
    what is compared.

    temperature  None: the one each rollout's logprobs are at
    autocast     bf16 autocast. None: when the parameters are fp32 on cuda,
                 which is how ddp and one-gpu training run
    batch_tokens rows x width per forward
    """
    cap = model.logit_softcap
    heat = [r.temperature if temperature is None else temperature for r in rollouts]
    if min(heat, default=1) <= 0:
        raise ValueError("score greedy rollouts at temperature 1: that is what they report")
    if any(t != 1 for t in heat) and cap is not None:
        # tanh is applied before the temperature: scaling its input is another model
        raise ValueError("a model with a logit softcap can only be scored at temperature 1")
    param = next(model.parameters())
    device = param.device
    if autocast is None:
        autocast = device.type == "cuda" and param.dtype == torch.float32
    context = (torch.autocast(device.type, dtype=torch.bfloat16) if autocast
               else contextlib.nullcontext())
    training = model.training
    model.eval()        # a random-depth model draws no depth here
    out: list[list[float]] = [[] for _ in rollouts]
    try:
        for batch in batches([len(r.prompt_ids) + len(r.tokens) - 1 for r in rollouts], batch_tokens):
            ids, labels = pad([rollouts[i] for i in batch], device)
            with context:
                hidden = model(ids, return_final_hidden=True)
                if any(heat[i] != 1 for i in batch):
                    hidden = hidden / hidden.new_tensor([heat[i] for i in batch])[:, None, None]
                losses = torch.zeros(labels.numel(), device=device)
                fused_linear_cross_entropy(
                    hidden, model.lm_head.weight, labels, softcap=cap, token_loss=losses)
            real = (labels != -100).cpu()
            for row, i in enumerate(batch):
                out[i] = (-losses.view(labels.shape)[row].cpu()[real[row]]).tolist()
    finally:
        model.train(training)
    return out


def batches(widths: Sequence[int], batch_tokens: int) -> list[list[int]]:
    """indices grouped by length, so that rows x widest stays within batch_tokens."""
    groups: list[list[int]] = []
    for i in sorted(range(len(widths)), key=widths.__getitem__, reverse=True):
        # (the group's first row is its widest)
        if groups and (len(groups[-1]) + 1) * widths[groups[-1][0]] <= batch_tokens:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def pad(rollouts: Sequence, device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (ids, labels), right-padded: labels[t] is the token after ids[t] where that
    token was generated, and -100 elsewhere. the last token predicts nothing,
    so it is not an input.
    """
    rows = [[*r.prompt_ids, *r.tokens] for r in rollouts]
    width = max(map(len, rows)) - 1
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    labels = torch.full((len(rows), width), -100)
    for i, (row, r) in enumerate(zip(rows, rollouts, strict=True)):
        ids[i, : len(row) - 1] = torch.tensor(row[:-1])
        labels[i, len(r.prompt_ids) - 1 : len(row) - 1] = torch.tensor(r.tokens)
    return ids.to(device), labels.to(device)


def compare(rollouts: Sequence, scored: Sequence[Sequence[float]]) -> dict[str, float]:
    """
    delta = trainer - engine, per token. the mean is the one to watch: noise
    averages out over a batch and a bias does not. moe routing is
    discontinuous, so read the percentiles before the maximum.
    """
    delta = torch.tensor(
        [b - a for r, s in zip(rollouts, scored, strict=True)
         for a, b in zip(r.logprobs, s, strict=True)], dtype=torch.float64)
    if not len(delta):
        raise ValueError("no tokens to compare")
    size = delta.abs()
    sample = size if len(size) <= 1_000_000 else size[
        torch.randperm(len(size), generator=torch.Generator().manual_seed(0))[:1_000_000]]
    p50, p99, p999 = torch.quantile(
        sample, torch.tensor([0.5, 0.99, 0.999], dtype=torch.float64)).tolist()
    return {
        "tokens": len(delta), "mean_abs": size.mean().item(), "max_abs": size.max().item(),
        "mean": delta.mean().item(), "max_ratio": math.exp(min(delta.max().item(), 700)),
        "p50_abs": p50, "p99_abs": p99, "p999_abs": p999,
    }
