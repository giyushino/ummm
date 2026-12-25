"""
two commands, interleaved: A B B A A B ... throughput drifts over a session
(power, temperature, neighbours), so all of A and then all of B compares the
time of day. each command prints json lines (run.py, vllm_run.py).

    python bench/compare.py --repeats 3 \\
        --a "python bench/run.py --workload W1 --compile" \\
        --b "/path/to/vllm/python bench/vllm_run.py --workload W1 --model Qwen/Qwen3-0.6B"
"""

import argparse
import json
import shlex
import statistics
import subprocess
import sys

METRICS = ("output_tokens_per_second", "seconds", "prefill_seconds", "occupancy", "kv_utilization",
           "peak_memory_bytes", "warmup_seconds")


def run(command: str) -> list[dict]:
    done = subprocess.run(shlex.split(command), stdout=subprocess.PIPE, text=True)
    if done.returncode:
        raise SystemExit(f"exit code {done.returncode}: {command}")
    records = []
    for line in done.stdout.splitlines():
        if line.startswith("{"):
            try:
                records.append(json.loads(line))
            except ValueError:
                continue        # an engine's own log line
    if not records:
        raise SystemExit(f"no json lines from: {command}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", help="write every record here, as json lines")
    args = parser.parse_args()
    results = {"a": [], "b": []}
    for i in range(args.repeats):
        for side in ("ab" if i % 2 == 0 else "ba"):
            print(f"round {i + 1}/{args.repeats}, {side}", file=sys.stderr, flush=True)
            results[side].append(run(getattr(args, side)))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for side, rounds in results.items():
                for i, records in enumerate(rounds):
                    for r in records:
                        f.write(json.dumps({"side": side, "round": i, **r}) + "\n")
    tokens = {side: {r["output_tokens"] for rs in rounds for r in rs} for side, rounds in results.items()}
    if tokens["a"] != tokens["b"]:
        print(f"WARNING: different work, output tokens {tokens['a']} and {tokens['b']}")
    print(f"{'':28}{'A median':>14}{'min..max':>24}{'B median':>14}{'min..max':>24}{'B / A':>8}")
    for metric in METRICS:
        # one value per round: a process's own repeats are not independent
        sides = [[statistics.median(r[metric] for r in rs) for rs in results[side]
                  if all(metric in r for r in rs)] for side in "ab"]
        row = f"{metric:28}"
        for values in sides:
            row += (f"{statistics.median(values):14.4g}{f'{min(values):.4g}..{max(values):.4g}':>24}"
                    if values else f"{'-':>14}{'':24}")
        if all(sides) and statistics.median(sides[0]):
            row += f"{statistics.median(sides[1]) / statistics.median(sides[0]):8.3f}"
        print(row)


if __name__ == "__main__":
    main()
