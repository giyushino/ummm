"""
one decode step of one layer's attention, flex against sdpa, over slots x
tokens held: does the backend read what is used or what is reserved?

    CUDA_VISIBLE_DEVICES=0 python bench/attention.py --capacity 2048
"""

import argparse
import statistics
import time

from machine import claim_gpu


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slots", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2047])
    parser.add_argument("--capacity", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    gpu = claim_gpu()

    import torch

    from ummm.attention import DecodeMask, attend_step

    device = torch.device("cuda" if gpu else "cpu")
    dtype = torch.bfloat16 if gpu else torch.float32

    def step(q, k, v, mask, extent):
        return attend_step(q, k, v, mask, extent)

    compiled = torch.compile(step, dynamic=False)

    def timed(fn) -> float:
        """median milliseconds, after warming up, with the device drained around blocks of 5."""
        for _ in range(5):
            fn()
        times = []
        for _ in range(max(1, args.iters // 5)):
            if gpu:
                torch.cuda.synchronize()
            began = time.perf_counter()
            for _ in range(5):
                fn()
            if gpu:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - began) / 5 * 1000)
        return statistics.median(times)

    print(f"{gpu['name'] if gpu else 'cpu'}, capacity {args.capacity}, {args.heads}/{args.kv_heads} "
          f"heads of {args.dim}; ms per step (sdpa cut: the cache cut to the longest row)")
    print(f"{'slots':>6}{'held':>7}{'flex':>10}{'sdpa':>10}{'sdpa cut':>10}{'gap':>10}")
    for n in args.slots:
        torch.manual_seed(0)
        q = torch.randn(n, args.heads, 1, args.dim, device=device, dtype=dtype)
        k = torch.randn(n, args.kv_heads, args.capacity, args.dim, device=device, dtype=dtype)
        v = torch.randn_like(k)
        masks = {flex: DecodeMask(n, args.capacity, None, device, flex) for flex in (True, False)}
        for held in args.lengths:
            held = min(held, args.capacity)
            position = torch.full((n,), held - 1, device=device)
            for mask in masks.values():
                mask.refresh(position)
            with torch.no_grad():
                runs = {
                    "flex": lambda q=q, k=k, v=v, m=masks[True]: compiled(q, k, v, m, None),
                    "sdpa": lambda q=q, k=k, v=v, m=masks[False]: step(q, k, v, m, None),
                    "cut": lambda q=q, k=k, v=v, m=masks[False], h=held: step(q, k, v, m, h),
                }
                gap = (runs["flex"]().float() - runs["sdpa"]().float()).abs().max().item()
                row = "".join(f"{timed(fn):10.3f}" for fn in runs.values())
            print(f"{n:6}{held:7}{row}{gap:10.1e}", flush=True)


if __name__ == "__main__":
    main()
