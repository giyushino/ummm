"""
throughput of the engine on a workload (workload.py), and its drift.

    CUDA_VISIBLE_DEVICES=0 python bench/run.py --workload W1 --model Qwen/Qwen3-0.6B --compile
    CUDA_VISIBLE_DEVICES=0 python bench/run.py --workload W4 --compile      # looped, kimi, inkling2
    python bench/run.py --workload W1 --random tiny --scale 32 --slots 8    # does it run, on cpu

one json line per repeat on stdout (and --out). compiling and one untimed small
batch come first and are reported apart. a randomly initialized model costs what a trained
one does, except that its moe routing is more even.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from machine import claim_gpu, describe
from workload import NAMES, max_len, workload

CONFIGS = {"qwen3_0.6b": "qwen3_dense_climbmix", "looped": "looped_qwen3_climbmix",
           "kimi": "kimi_k31_4b_climbmix", "inkling2": "inkling2_mini_2b_climbmix"}
TINY = {"name": "qwen3_dense", "config": {"num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
        "emb_dim": 32, "head_dim": 8, "vocab_size": 512, "ffn_dim": 64}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=(*NAMES, "W4"), default="W1")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="a hub name or local hf directory")
    source.add_argument("--config", help="a torchure config; with --step its checkpoint, else random")
    source.add_argument("--random", choices=(*CONFIGS, "tiny"), help="a real shape, random weights")
    parser.add_argument("--step", type=int)
    parser.add_argument("--slots", default="256", help='a number or "auto"')
    parser.add_argument("--max-len", type=int, help="default: what the workload needs")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--attention", choices=("flex", "sdpa"))
    parser.add_argument("--paged", action="store_true", help="cache memory as sequences grow")
    parser.add_argument("--expected-use", type=float, default=0.5, help="with --paged: see Engine")
    parser.add_argument("--autocast", action="store_true", help="fp32 weights, as ddp trains")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scale", type=int, default=1, help="divide every length by this")
    parser.add_argument("--limit", type=int, help="only the first requests")
    parser.add_argument("--drift", type=int, default=32, help="rollouts to score; 0: none")
    parser.add_argument("--out", help="append the json lines here")
    return parser.parse_args()


def make_model(args, name: str | None, device):
    import torch

    from torchure.config import load_config
    from torchure.core.meta import materialize
    from torchure.models.builder import build_model
    from torchure.models.hf_import import from_hf

    if name is None and args.model:
        local = Path(args.model).is_dir() or args.model.startswith("hf://")
        return from_hf(args.model if local else f"hf://{args.model}")
    if name is None and args.step is not None:
        from torchure.inference.common import load_model_and_tokenizer
        return load_model_and_tokenizer(load_config(args.config), args.step, "cpu")[0]
    if name == "tiny":
        spec = TINY
    else:
        path = args.config if name is None else (
            torchure_root() / "configs" / "examples" / f"{CONFIGS[name]}.json")
        spec = load_config(str(path))["model"]
    torch.manual_seed(0)
    with torch.device("meta"):
        model = build_model(spec["name"], spec["config"])
    materialize(model, device)
    model.init_weights()
    return model


def torchure_root() -> Path:
    import torchure
    return Path(next(iter(torchure.__path__))).resolve().parent


def bench(args, name: str | None, gpu) -> None:
    import torch

    from ummm import Engine, Request
    from ummm.drift import compare, score

    device = torch.device("cuda" if gpu else "cpu")
    dtype = torch.float32 if args.autocast or not gpu else torch.bfloat16
    model = make_model(args, name, device)
    # parameters only: rope frequencies and router biases keep their dtype
    for p in model.parameters():
        p.data = p.data.to(device, dtype)
    model.to(device).eval()
    kind = "W1" if args.workload == "W4" else args.workload
    work = workload(kind, model.lm_head.weight.shape[0], args.scale)[: args.limit]
    requests = [Request(r["prompt"], n=len(r["max_new_tokens"]),
                        max_new_tokens=r["max_new_tokens"], seed=r["seed"],
                        stop_ids=()) for r in work]
    engine = Engine(
        model, max_slots=args.slots if args.slots == "auto" else int(args.slots),
        max_len=args.max_len or max_len(work), compile=args.compile, attention=args.attention,
        autocast=args.autocast and bool(gpu), paged=args.paged, expected_use=args.expected_use,
        verbose=False)
    warmup = engine.warmup()
    # prefill kernels and allocator blocks, which warmup doesn't touch
    began = time.perf_counter()
    engine.generate([Request(r.prompt_ids, max_new_tokens=min(4, *r.limits), stop_ids=())
                     for r in requests[:32]])
    first = time.perf_counter() - began
    import ummm
    machine = describe(gpu, torchure=torchure_root(), ummm=Path(ummm.__file__).parent.parent)
    for repeat in range(args.repeats):
        rollouts = engine.generate(requests)
        stats = engine.stats
        assert stats["output_tokens"] == sum(sum(r["max_new_tokens"]) for r in work)
        drift = None
        if args.drift and repeat == 0:      # the same tokens every repeat
            some = rollouts[:: max(1, len(rollouts) // args.drift)][: args.drift]
            drift = compare(some, score(model, some, autocast=args.autocast and bool(gpu)))
        emit(args, {
            "engine": "ummm", "workload": args.workload,
            "model": name or args.model or args.config, "repeat": repeat, **stats,
            "warmup_seconds": warmup, "first_batch_seconds": first,
            "slots": engine.max_slots, "max_len": engine.max_len, "scale": args.scale,
            "compile": args.compile, "paged": args.paged,
            "expected_use": args.expected_use, "attention": args.attention or "default",
            "dtype": str(dtype), "autocast": args.autocast, "drift": drift,
            "torch": torch.__version__, **machine,
        })


def emit(args, record: dict) -> None:
    line = json.dumps(record)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def main() -> None:
    args = parse_args()
    if args.workload == "W4" and (args.model or args.config or args.random):
        raise SystemExit("W4 chooses its own models: looped, kimi, inkling2. "
                         "for one of them use --workload W1 --random <name>")
    gpu = claim_gpu()       # before anything starts cuda
    if args.workload == "W4":
        import gc

        import torch
        for name in ("looped", "kimi", "inkling2"):
            print(f"-- {name}", file=sys.stderr)
            bench(args, name, gpu)
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
        return
    name = args.random or (None if args.model or args.config else "qwen3_0.6b")
    bench(args, name, gpu)


if __name__ == "__main__":
    main()
