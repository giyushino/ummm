"""
the same workload through vllm, in vllm's OWN environment: this file imports
neither torchure nor ummm. give it the weights the engine ran (`torchure export
--format hf`, or the same hub name).

    CUDA_VISIBLE_DEVICES=0 <vllm venv>/bin/python bench/vllm_run.py --workload W1 --model Qwen/Qwen3-0.6B

ummm always returns the sampled token's logprob, so it is asked for here too;
--no-logprobs shows what that costs. prefix caching stays on by default, as
vllm ships it (it is what shares W1's prompts between samples).
"""

import argparse
import json
import time

from machine import claim_gpu, describe
from workload import NAMES, max_len, workload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=NAMES, nargs="+", default=["W1"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--slots", type=int, default=256, help="max_num_seqs")
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--no-logprobs", action="store_true")
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--dummy", action="store_true",
                        help="random weights: --model is then a directory with only a config.json")
    parser.add_argument("--out")
    args = parser.parse_args()
    gpu = claim_gpu()

    import vllm
    from vllm import LLM, SamplingParams

    began = time.perf_counter()
    # any vocabulary of at least 100k gives the prompts run.py uses
    works = {name: workload(name, 100_000, args.scale) for name in args.workload}
    longest = args.max_len or max(max_len(work) for work in works.values())
    llm = LLM(
        args.model, dtype="bfloat16", max_num_seqs=args.slots, max_model_len=longest,
        gpu_memory_utilization=args.gpu_memory_utilization, skip_tokenizer_init=True,
        load_format="dummy" if args.dummy else "auto",
        enable_prefix_caching=not args.no_prefix_caching, seed=0)
    startup = time.perf_counter() - began
    llm.generate([{"prompt_token_ids": r["prompt"]} for r in works[args.workload[0]][:32]],
                 SamplingParams(max_tokens=4, ignore_eos=True, detokenize=False), use_tqdm=False)
    machine = describe(gpu)
    for name, work in works.items():
        for record in bench(args, llm, work):
            line = json.dumps({
                "engine": "vllm", "version": vllm.__version__, "workload": name,
                "model": args.model, **record, "warmup_seconds": startup,
                "slots": args.slots, "scale": args.scale, "logprobs": not args.no_logprobs,
                "prefix_caching": not args.no_prefix_caching, **machine})
            print(line, flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(line + "\n")


def bench(args, llm, work: list[dict]):
    from vllm import SamplingParams

    # vllm has one length per request, so samples are requests of their own. its
    # prefix cache is what keeps it from computing their prompt 8 times
    prompts = [{"prompt_token_ids": r["prompt"]} for r in work for _ in r["max_new_tokens"]]
    # no per-request seeds: vllm then samples row by row, and lengths are fixed anyway
    params = [SamplingParams(
        temperature=1.0, max_tokens=new, ignore_eos=True, detokenize=False,
        logprobs=None if args.no_logprobs else 0) for r in work for new in r["max_new_tokens"]]
    want = sum(sum(r["max_new_tokens"]) for r in work)
    for repeat in range(args.repeats):
        if not args.no_prefix_caching:
            llm.reset_prefix_cache()    # or every repeat after the first skips its prefill
        began = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        seconds = time.perf_counter() - began
        tokens = sum(len(c.token_ids) for o in outputs for c in o.outputs)
        assert tokens == want, f"{tokens} tokens, the workload is {want}"
        yield {"repeat": repeat, "output_tokens": tokens, "seconds": seconds,
               "output_tokens_per_second": tokens / seconds}


if __name__ == "__main__":
    main()      # vllm spawns workers that import this file
