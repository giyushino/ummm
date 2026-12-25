"""
live traffic: requests that arrive at random times, most short, some with a
long prompt. how long do the short ones take?

    CUDA_VISIBLE_DEVICES=0 python bench/live.py --config c.json --rate 20
    CUDA_VISIBLE_DEVICES=0,1 python bench/live.py --config c.json --rate 40 --disaggregate

with --disaggregate the second gpu computes the prompts. compare it with one
full engine at HALF the rate: that is what two full engines would each see.
one json line on stdout.
"""

import argparse
import json
import random
import time
from pathlib import Path

from machine import claim_gpu, describe
from run import CONFIGS, make_model, torchure_root

SHORT, LONG, NEW = 256, 8192, 128


def arrivals(rate: float, seconds: float, long_share: float, vocab: int) -> list[tuple[float, list[int]]]:
    rng = random.Random("live")
    out, at = [], rng.expovariate(rate)
    while at < seconds:
        size = LONG if rng.random() < long_share else SHORT
        out.append((at, [rng.randrange(min(vocab, 100_000)) for _ in range(size)]))
        at += rng.expovariate(rate)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model")
    source.add_argument("--config")
    source.add_argument("--random", choices=tuple(CONFIGS), default="qwen3_0.6b")
    parser.add_argument("--rate", type=float, default=20, help="requests per second")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--long-share", type=float, default=0.1)
    parser.add_argument("--new", type=int, default=NEW)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--disaggregate", action="store_true")
    parser.add_argument("--prefill-gpus", type=int, default=1)
    parser.add_argument("--decode-gpus", type=int, default=1)
    args = parser.parse_args()
    args.step = None
    gpu = claim_gpu()

    import torch

    from ummm import Disaggregated, Engine, Request

    need_gpus = (args.prefill_gpus + args.decode_gpus) if args.disaggregate else 1
    if torch.cuda.device_count() < need_gpus:
        raise SystemExit(f"needs {need_gpus} visible gpus, got {torch.cuda.device_count()}")
    if args.config and "model" not in json.loads(Path(args.config).read_text()):
        raise SystemExit("--config: a torchure config")
    model = make_model(args, None if args.model or args.config else args.random, "cpu")
    for param in model.parameters():
        param.data = param.data.to("cpu", torch.bfloat16)
    model.eval()
    if args.disaggregate:
        decoders = [
            Engine(model, max_slots=args.slots, max_len=LONG + args.new, compile=True,
                   paged=args.paged, device=f"cuda:{i}", verbose=False)
            for i in range(args.decode_gpus)
        ]
        prefillers = [
            Engine(model, max_slots=16, max_len=LONG,
                   device=f"cuda:{args.decode_gpus + i}", verbose=False)
            for i in range(args.prefill_gpus)
        ]
        engine = Disaggregated(prefillers, decoders)
    else:
        engine = Engine(model, max_slots=args.slots, max_len=LONG + args.new, compile=True,
                        paged=args.paged, device="cuda:0", verbose=False)
    vocab = model.lm_head.weight.shape[0]
    del model
    engine.warmup()
    work = arrivals(args.rate, args.seconds, args.long_share, vocab)
    engine.generate([Request(ids, max_new_tokens=4, stop_ids=()) for _, ids in work[:32]])

    took: dict[str, list[float]] = {"short": [], "long": []}
    coming: dict[int, tuple[float, str]] = {}
    began, nth = time.perf_counter(), 0
    while nth < len(work) or engine.busy:
        now = time.perf_counter() - began
        while nth < len(work) and work[nth][0] <= now:
            at, ids = work[nth]
            index = engine.submit(Request(ids, max_new_tokens=args.new, seed=nth, stop_ids=()))
            coming[index] = at, "short" if len(ids) == SHORT else "long"
            nth += 1
        if not engine.busy:
            time.sleep(0.0005)
            continue
        out = engine.step(0.002) if args.disaggregate else engine.step()
        now = time.perf_counter() - began
        for r in out:
            at, kind = coming.pop(r.request)
            took[kind].append(now - at)
    seconds = time.perf_counter() - began
    if args.disaggregate:
        engine.close()

    def quantiles(values):
        values = sorted(values)
        return {f"p{q}_ms": round(1000 * values[min(len(values) - 1, len(values) * q // 100)])
                for q in (50, 95, 99)} if values else None

    import ummm
    print(json.dumps({
        "model": args.model or args.config or args.random, "rate": args.rate,
        "disaggregated": args.disaggregate, "prefill_gpus": args.prefill_gpus if args.disaggregate else 0, "decode_gpus": args.decode_gpus if args.disaggregate else 1, "paged": args.paged, "long_share": args.long_share, "new": args.new, "requests": len(work), "seconds": round(seconds, 2),
        "output_tokens_per_second": round(len(work) * args.new / seconds),
        **{kind: quantiles(v) for kind, v in took.items()}, "slots": args.slots,
        **describe(gpu, torchure=torchure_root(), ummm=Path(ummm.__file__).parent.parent)}))


if __name__ == "__main__":
    main()
