"""
the workloads, as plain lists, so that every engine does identical work. only
the standard library: the vllm script imports this from another environment.

  W1  32 prompts x 8 samples, 256 in, varied out up to 1024: a grpo batch
  W2  256 requests, 512 in, 512 out: raw decode, nothing to schedule
  W3  32 requests, 8192 in, 512 out: bound by reading the cache
  (W4 is W1 on the architectures other engines may not run: run.py)

W1's output lengths come from w1_lengths.json, drawn once by `python
bench/workload.py`; stop tokens are ignored, so they are exact.
"""

import json
import random
from pathlib import Path

LENGTHS = Path(__file__).with_name("w1_lengths.json")
NAMES = ("W1", "W2", "W3")


def workload(name: str, vocab: int, scale: int = 1) -> list[dict]:
    """[{prompt, max_new_tokens: one per sample, seed}]. scale: divide every length by it."""
    rng = random.Random(f"{name} prompts")

    def prompt(length):
        return [rng.randrange(min(vocab, 100_000)) for _ in range(max(1, length // scale))]

    def request(ids, new, seed):
        return {"prompt": ids, "max_new_tokens": [max(1, n // scale) for n in new], "seed": seed}

    if name == "W1":
        return [request(prompt(256), row, i) for i, row in enumerate(json.loads(LENGTHS.read_text()))]
    count, size = {"W2": (256, 512), "W3": (32, 8192)}[name]
    return [request(prompt(size), [512], i) for i in range(count)]


def max_len(requests: list[dict]) -> int:
    return max(len(r["prompt"]) + max(r["max_new_tokens"]) for r in requests)


if __name__ == "__main__":
    # lognormal, as answer lengths tend to be: median ~400, some cut at 1024
    draw = random.Random(20261223)
    rows = [[min(1024, max(16, round(draw.lognormvariate(6.0, 0.7)))) for _ in range(8)]
            for _ in range(32)]
    LENGTHS.write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    flat = sorted(sum(rows, []))
    print(f"{len(flat)} lengths, {sum(flat)} tokens, median {flat[128]}, {flat.count(1024)} at 1024")
