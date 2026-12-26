"""
what the cpu suite can't cover: flex decode kernels and recorded cuda graphs
against the reference, bf16 drift against the training forward, no recompiles.
refuses a gpu someone is using.

run: python tests/gpu_check.py <gpu> [model names] [--drift-out notes/drift.json]
one model takes about a minute, mostly compiling; give each its own process
(and gpu) to run them side by side.
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import replace


def free_or_exit(gpu: str) -> None:
    used = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    if int(used.stdout) > 500:
        raise SystemExit(f"gpu {gpu} has {used.stdout.strip()} MiB in use; not starting")


parser = argparse.ArgumentParser()
parser.add_argument("gpu")
parser.add_argument("models", nargs="*")
parser.add_argument("--drift-out")
parser.add_argument("--allow-shared", action="store_true", help="another check is on this gpu")
parser.add_argument("--prefill-gpu", help="a second one, to hand prompts over from")
args = parser.parse_args()
if not args.allow_shared:
    for used in filter(None, (args.gpu, args.prefill_gpu)):
        free_or_exit(used)
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(filter(None, (args.gpu, args.prefill_gpu)))

import torch  # noqa: E402
from common import MODELS, VOCAB, build, reference  # noqa: E402

import torchure.models.moe as moe_layer  # noqa: E402
from ummm import Disaggregated, Engine, Request, SamplingParams  # noqa: E402
from ummm.drift import compare, score  # noqa: E402
from ummm.handoff import Handoff, _copy_stream  # noqa: E402

# the tiny models again, wide enough for the real kernels
WIDE = {
    # (5 query heads per kv head, as qwen3 14b: not a power of 2, see attend_step)
    "qwen3": {"emb_dim": 512, "head_dim": 64, "num_heads": 10, "num_kv_heads": 2, "ffn_dim": 1024},
    "llama3": {"emb_dim": 512, "num_heads": 8, "num_kv_heads": 4, "ffn_dim": 1024},
    "olmo3": {"emb_dim": 512, "head_dim": 64, "num_heads": 8, "num_kv_heads": 8, "ffn_dim": 1024,
              "sliding_window": 150},
    "looped": {"emb_dim": 512, "head_dim": 64, "num_heads": 8, "num_kv_heads": 4, "ffn_dim": 1024},
    "kimi": {"emb_dim": 512, "num_heads": 8, "head_dim": 64, "qk_nope_dim": 64, "qk_rope_dim": 32,
             "v_head_dim": 64, "q_lora_rank": 128, "kv_lora_rank": 128, "latent_dim": 256,
             "moe_dim": 256, "num_experts": 16, "experts_per_token": 4, "shared_dim": 256,
             "dense_dim": 1024},
    "inkling2": {"emb_dim": 512, "num_heads": 12, "num_kv_heads": 4, "head_dim": 64,
                 "sliding_window": 150, "rel_dim": 16, "rel_extent": 100, "num_experts": 16,
                 "experts_per_token": 4, "expert_dim": 256, "log_scale_floor": 200},
}


def requests(seed: int) -> list[Request]:
    g = torch.Generator().manual_seed(seed)
    lengths = (1, 60, 127, 128, 129, 300, 17, 250, 90, 200)
    news = (60, 200, 8, 150, 30, 100, 1, 200, 120, 40)
    return [Request(torch.randint(0, VOCAB, (n,), generator=g).tolist(), n=1 + i % 4,
                    max_new_tokens=new, seed=i,
                    sampling={4: SamplingParams(1.0, top_k=10), 9: SamplingParams(1.0, top_p=0.8)}.get(
                        i, SamplingParams()))
            for i, (n, new) in enumerate(zip(lengths, news, strict=True))]


def fixed_grouped_linear(x, weight, counts):
    group = torch.searchsorted(counts.cumsum(0), torch.arange(len(x), device=x.device), right=True)
    return torch.einsum("mi,moi->mo", x, weight[group].to(x.dtype))


def paged(model, pages: int) -> Engine:
    """max_slots at full length would take 49 pages; one sequence needs 10."""
    plan = Engine._plan_pages
    Engine._plan_pages = lambda self, plan, slots, *_: (slots, pages)
    try:
        return Engine(model, max_slots=12, max_len=512, dtype=torch.float32, compile=True,
                      paged=True, verbose=False)
    finally:
        Engine._plan_pages = plan


def check(name: str) -> dict:
    """
    fp32 tests the logic: compiled, recorded flex kernels give the reference
    decoder's tokens. bf16 tests the rounding: the drift is no more than what
    bf16 already costs the trainer. (bf16 tokens can't be compared with
    another kernel's: one last bit flips a sample now and then.)
    """
    from torch._dynamo.utils import counters

    counters.clear()
    began = time.perf_counter()
    MODELS[name] = (MODELS[name][0], {**MODELS[name][1], **WIDE[name]})
    model = build(name, std=0.03).cuda()
    for m in model.modules():
        if hasattr(m, "init_buffers"):
            m.init_buffers()
    moe = any("router" in n for n, _ in model.named_buffers())
    work, out, warmup = requests(1), {}, 0.0

    def tokens(rollouts):
        return [r.tokens for r in rollouts]

    def run(e, repeatable: bool):
        nonlocal warmup
        warmup += e.warmup()
        graphs = counters["stats"]["unique_graphs"]
        got = e.generate(work)
        if e._fixed_prefill:    # attention with a bias compiles each prompt shape it meets, once
            graphs = counters["stats"]["unique_graphs"]
        again = tokens(e.generate(work)) == tokens(got)
        assert again or not repeatable, "not repeatable"
        assert counters["stats"]["unique_graphs"] == graphs, "recompiled after warmup"
        assert set(e.runner.graphs) == set(e.runner.sizes), "a batch size has no graph"
        assert [len(r.tokens) for r in got] == [n for r in work for n in r.limits]
        return got

    # torchure's fp32 expert loop reads the counts back to the cpu, so it can't
    # be recorded (bf16 has a kernel). the same product at a fixed shape:
    real, moe_layer.grouped_linear = moe_layer.grouped_linear, fixed_grouped_linear
    e = Engine(model, max_slots=12, max_len=512, dtype=torch.float32, compile=True, verbose=False)
    got = run(e, True)
    assert any(len(r.tokens) <= 60 for r in got)
    moe_layer.grouped_linear = real
    with torch.device("cuda"):
        for r in [r for r in got if len(r.tokens) <= 60]:
            assert r.tokens == reference(model, work[r.request], r.sample)[0], "not the reference's"
    exact = score(model, got, autocast=False)
    out["fp32"] = compare(got, exact)
    assert out["fp32"]["max_abs"] < 1e-3, out["fp32"]
    # a paged cache changes nothing, also when it is so small that rollouts wait in cpu memory
    for pages in (53, 10) if not moe else ():
        p = paged(model, pages)
        assert tokens(run(p, True)) == tokens(got), f"{pages} pages: not the same tokens"
        assert bool(p.stats["parked"]) == (pages == 10), p.stats
        check_sleep(p, work, tokens(got))
        del p
    if not moe:     # prompts that begin with earlier ones and their answers
        p = Engine(model, max_slots=12, max_len=512, dtype=torch.float32, compile=True, paged=True,
                   prefix_cache=True, verbose=False)
        assert tokens(p.generate(work)) == tokens(got)
        turns = [Request([*r.prompt_ids, *r.tokens, 5, 6], max_new_tokens=20, seed=r.request)
                 for r in got if 128 < len(r.prompt_ids) + len(r.tokens) < 480]
        assert tokens(p.generate(turns)) == tokens(e.generate(turns)), "not the same tokens from a cached prefix"
        assert p.stats["cached_tokens"] >= 128 * len(turns), p.stats
        del p
    # prompts computed by a second engine, into rows and into pages
    first = Engine(model, max_slots=4, max_len=320, dtype=torch.float32, verbose=False,
                   device="cuda:1" if args.prefill_gpu else "cuda:0")
    takers = [e] + ([paged(model, 53)] if not moe else [])
    for taker in takers:
        with Disaggregated([first], [taker]) as d:
            for _ in range(2):
                assert tokens(d.generate(work)) == tokens(got), "not the same tokens handed over"
    del first, takers, taker, d
    # a refresh reaches the recorded graphs, and the first weights come back exactly
    moe_layer.grouped_linear = fixed_grouped_linear
    old = {n: p.detach().clone() for n, p in model.named_parameters()}
    e.refresh_weights({n: p * 1.5 for n, p in old.items()})
    assert tokens(e.generate(work)) != tokens(got)
    e.refresh_weights(old)
    assert tokens(e.generate(work)) == tokens(got)
    check_sleep(e, work, tokens(got))
    # (the next engine records while this one waits for the garbage collector:
    # its graphs must not use anything that goes away with this one)
    del e
    moe_layer.grouped_linear = real

    # what fsdp trains in: bf16 parameters, buffers as they are
    for p in model.parameters():
        p.data = p.data.bfloat16()
    # moe dispatch adds in whatever order the gpu gets to: no two bf16 runs agree
    half = run(Engine(model, max_slots=12, max_len=512, compile=True, verbose=False), not moe)
    out["bf16"] = compare(half, score(model, half, autocast=False))
    if not moe:
        half = run(Engine(model, max_slots=12, max_len=512, compile=True, paged=True, verbose=False), True)
        out["bf16 paged"] = compare(half, score(model, half, autocast=False))
        assert out["bf16 paged"]["mean_abs"] < 1.5 * out["bf16"]["mean_abs"], out
    out["trainer bf16 - fp32"] = compare(
        [replace(r, logprobs=s) for r, s in zip(got, exact, strict=True)],
        score(model, got, autocast=False))
    assert out["bf16"]["mean_abs"] < 1.5 * out["trainer bf16 - fp32"]["mean_abs"], out
    breaks = dict(counters["graph_break"])
    print(f"ok  {name} in {time.perf_counter() - began:.0f}s, warmup {warmup:.0f}s in all, "
          f"graph breaks {breaks or 'none'}")
    for kind, d in out.items():
        print(f"      {kind:20s}" + "  ".join(f"{k} {v:.1e}" for k, v in d.items()
                                             if isinstance(v, float)))
    return out


def check_sleep(e: Engine, work: list[Request], want: list[list[int]]) -> None:
    """the cache's memory is really given back, and new graphs give the same tokens."""
    from torch._dynamo.utils import counters

    graphs, before = counters["stats"]["unique_graphs"], torch.cuda.memory_allocated()
    size = sum(s.nbytes() for s in e.runner._storages())
    e.sleep()
    assert before - torch.cuda.memory_allocated() >= size, "memory is still held"
    # someone else's data where the cache was: nothing may write there
    other = torch.full((size // 4,), 7.0, device="cuda")
    e.wake()
    assert [r.tokens for r in e.generate(work)] == want, "not the same tokens after sleep"
    assert (other == 7).all(), "wrote into memory it had given back"
    assert counters["stats"]["unique_graphs"] == graphs, "recompiled after sleep"


def check_device() -> None:
    """a gpu named without its number is the one its tensors are on."""
    model = build("llama3")
    e = Engine(model, max_slots=2, max_len=64, device="cuda", verbose=False)
    assert e.device == next(e.model.parameters()).device == torch.device("cuda:0"), e.device
    print("ok  device")


def check_copy() -> None:
    """a handoff dropped while its copy still waits: its memory must not be used before."""
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    x = torch.rand(8192, 8192, device=a)
    for last in (128, 64):      # all of one shape, and not
        shapes = [(8, 4096, 128)] * 15 + [(8, 4096, last)]
        for _ in range(3):      # (the first is slow to allocate, and so proves little)
            h = Handoff(Request([1]), [torch.full(s, 7.0, device=a) for s in shapes],
                        torch.full((1000,), 7.0, device=a), 0)
            torch.cuda.synchronize(a)
            with torch.cuda.stream(_copy_stream(a)):
                for _ in range(20):
                    x @ x
            moved = h.to(b)
            del h
            after = [torch.full(s, -1.0, device=a) for s in shapes]
            assert all((t == 7).all() for t in moved.tensors), "overwritten before it was copied"
            del after, moved
    print("ok  copy")


if __name__ == "__main__":
    check_device()
    if args.prefill_gpu:
        check_copy()
    drift = {name: check(name) for name in args.models or WIDE}
    if args.drift_out:
        with open(args.drift_out, "w") as f:
            json.dump(drift, f, indent=1)
