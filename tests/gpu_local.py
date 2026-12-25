"""
what a person running one model on one gpu relies on, on cuda: shared weights,
4-bit weights, and the speed of a single sequence.

run: CUDA_VISIBLE_DEVICES=3 python tests/gpu_local.py share|quant|speed [--slots 1] [--quantize int4]
refuses a gpu someone is using.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))
from machine import claim_gpu  # noqa: E402


def share() -> None:
    """compiled and recorded steps follow an optimizer step, in fp32, to the reference's tokens."""
    import torch
    from common import build
    from engine import mixed_requests, same

    from ummm import Engine
    for name in ("qwen3", "olmo3", "looped"):
        model, requests = build(name).cuda(), mixed_requests()
        e = Engine(model, share=True, max_slots=8, max_len=256, dtype=torch.float32, compile=True,
                   cuda_graphs=True, verbose=False)
        host = build(name)

        def check(model=model, host=host, e=e, requests=requests):
            host.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
            same(host.eval(), requests, e.generate(requests), tol=1e-3)

        check()
        with torch.no_grad():       # in place, as an optimizer writes
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        e.refresh_weights()
        check()
        for p in model.parameters():        # and replaced: the graphs are recorded again
            p.data = p.data.flip(0).clone()
        check()
        print(f"ok  share {name}")


def quant() -> None:
    import torch
    from common import build

    from ummm.quant import quantize_
    for dtype in (torch.bfloat16,):
        model, plain = build("qwen3").cuda().to(dtype), build("qwen3").cuda().to(dtype)
        print(f"ok  quant: {quantize_(model, torch.device('cuda'), dtype)} layers agree with plain math")
        ids = torch.randint(0, 97, (2, 32), device="cuda")
        with torch.no_grad():
            a, b = model(ids).float(), plain(ids).float()
        print(f"    logits differ from bf16's by {float((a - b).norm() / b.norm()):.3f} (relative)")


def speed(model: str, slots: int, quantize: str | None) -> None:
    import torch

    import ummm
    from ummm import Request, SamplingParams
    llm = ummm.load(model, compile=True, max_slots=slots, max_len=2048, quantize=quantize)
    e = llm.engine
    e.warmup()
    ids = llm.tokenizer.encode("Write a long story about a lighthouse keeper. " * 8).ids
    ask = Request(ids, max_new_tokens=512, sampling=SamplingParams(0.7), stop_ids=())
    e.generate([ask])
    rates = []
    for _ in range(5):
        torch.cuda.synchronize()
        first, began = [], time.perf_counter()
        e.on_token = lambda *_, first=first, began=began: first or first.append(
            time.perf_counter() - began)
        e.generate([ask])
        rates.append((511 / (time.perf_counter() - began - first[0]), first[0] * 1000))
    rates.sort()
    print(f"speed {model} slots={slots} quantize={quantize}: median {rates[2][0]:.0f} tok/s, first token "
          f"{rates[2][1]:.1f} ms, spread {rates[0][0]:.0f}-{rates[-1][0]:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("share", "quant", "speed"))
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--quantize", choices=("int4",))
    args = parser.parse_args()
    if claim_gpu() is None:
        raise SystemExit("needs a gpu")
    {"share": share, "quant": quant}.get(
        args.what, lambda: speed(args.model, args.slots, args.quantize))()
