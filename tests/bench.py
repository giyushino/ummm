"""
the benchmark scripts start and report, at toy scale on the cpu (not vllm's).

run: python tests/bench.py [test names]
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import run_all

BENCH = Path(__file__).parent.parent / "bench"
RUN = f"{sys.executable} {BENCH / 'run.py'} --random tiny --scale 64 --limit 12 --slots 4 --repeats 1"


def script(command: str) -> str:
    done = subprocess.run(command.split(), capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert not done.returncode, done.stderr[-2000:]
    return done.stdout


def test_workloads():
    sys.path.insert(0, str(BENCH))
    from workload import max_len, workload

    one = workload("W1", 151_936)
    assert workload("W1", 100_000) == one, "vllm_run.py relies on this"
    assert len(one) == 32 and sum(len(r["max_new_tokens"]) for r in one) == 256
    assert max_len(one) == 256 + 1024
    assert max_len(workload("W2", 1000)) == 1024 and max_len(workload("W3", 1000)) == 8704


def test_run():
    for kind in ("W1", "W2"):
        record = json.loads(script(f"{RUN} --workload {kind}").splitlines()[-1])
        assert record["output_tokens"] > 0 and record["drift"]["max_abs"] < 1e-4, record
        assert record["commits"].keys() == {"torchure", "ummm"}


def test_compare():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "all.jsonl"
        done = subprocess.run(
            [sys.executable, BENCH / "compare.py", "--a", RUN, "--b", f"{RUN} --compile",
             "--repeats", "2", "--out", out], capture_output=True, text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        assert not done.returncode, done.stderr[-2000:]
        assert "WARNING" not in done.stdout and "output_tokens_per_second" in done.stdout
        assert len(out.read_text().splitlines()) == 4


def test_attention():
    text = script(f"{sys.executable} {BENCH / 'attention.py'} --slots 3 --lengths 5 200 256 "
                  "--capacity 256 --heads 4 --kv-heads 2 --dim 8 --iters 5")
    gaps = [float(line.split()[-1]) for line in text.splitlines()[2:]]
    assert len(gaps) == 3 and max(gaps) < 1e-4, text


if __name__ == "__main__":
    run_all(globals())
