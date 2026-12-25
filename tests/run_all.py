"""
every cpu test, each test function in its own process, several at a time.

run: python tests/run_all.py [-j 12] [file or test name substrings]
"""

import argparse
import ast
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# files that are not made of run_all-style test functions
SKIP = {"common.py", "run_all.py", "gpu_check.py", "gpu_local.py"}


def names(path: Path) -> list[str]:
    """the file's own list, so that generated tests count; [''] runs a file whole."""
    if "run_all(globals())" not in path.read_text():
        ast.parse(path.read_text())
        return [""]
    out = subprocess.run([sys.executable, str(path), "--list"], capture_output=True, text=True, env=ENV)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.split()


def run(job: tuple[Path, str]) -> tuple[bool, float, str]:
    path, name = job
    began = time.perf_counter()
    done = subprocess.run([sys.executable, str(path), *([name] if name else [])],
                          capture_output=True, text=True, env=ENV)
    return done.returncode == 0, time.perf_counter() - began, done.stdout + done.stderr


ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4",
       "PYTHONPATH": os.pathsep.join([str(HERE.parent), os.environ.get("PYTHONPATH", "")])}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*")
    parser.add_argument("-j", type=int, default=max(1, min(12, (os.cpu_count() or 4) // 4)))
    args = parser.parse_args()
    files = [p for p in sorted(HERE.glob("*.py")) if p.name not in SKIP]
    with ThreadPoolExecutor(args.j) as pool:
        found = [(p, n) for p, ns in zip(files, pool.map(names, files), strict=True) for n in ns]
        jobs = [j for j in found if not args.only or any(o in f"{j[0].name}:{j[1]}" for o in args.only)]
        assert jobs, f"nothing matches {args.only}"
        failed = []
        for (path, name), (ok, seconds, log) in zip(jobs, pool.map(run, jobs), strict=True):
            print(f"{'ok  ' if ok else 'FAIL'} {path.stem}:{name or 'all'}  {seconds:.0f}s", flush=True)
            if not ok:
                failed.append(f"{path.stem}:{name}")
                print(log[-3000:])
    print(f"{len(jobs) - len(failed)} of {len(jobs)} passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(bool(failed))
