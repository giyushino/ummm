"""what a number needs beside it: commits, gpu, and who else was on the box. stdlib only."""

import os
import subprocess


def _run(*command: str, cwd=None) -> str:
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def commit(path) -> str:
    """short hash, with + when the tree has changes; "unknown" outside git."""
    head = _run("git", "rev-parse", "--short", "HEAD", cwd=path)
    dirty = _run("git", "status", "--porcelain", "--untracked-files=no", cwd=path)
    return (head + "+" * bool(dirty)) or "unknown"


def gpus() -> list[dict]:
    lines = _run("nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits").splitlines()
    keys = ("index", "uuid", "name", "memory_mib", "utilization")
    out = [dict(zip(keys, (v.strip() for v in line.split(",")), strict=True)) for line in lines]
    for g in out:
        g["memory_mib"] = int(g["memory_mib"])
    return out


def claim_gpu(limit_mib: int = 500) -> dict | None:
    """
    the first visible gpu; exits if someone is using it. call before cuda
    starts, whose own context would count. None when no gpu is visible.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return None
    found = gpus()
    if not found:
        return None
    want = visible.split(",")[0].strip() if visible else found[0]["index"]
    mine = next((g for g in found if g["index"] == want or g["uuid"].startswith(want)), None)
    if mine is None:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={visible}: no such gpu")
    if mine["memory_mib"] > limit_mib:
        raise SystemExit(f"gpu {want} has {mine['memory_mib']} MiB in use: not starting on it")
    return mine


def describe(mine: dict | None, **repos) -> dict:
    others = [{"index": g["index"], "utilization": g["utilization"]}
              for g in gpus() if mine and g["uuid"] != mine["uuid"]]
    return {"gpu": mine["name"] if mine else "cpu", "other_gpus": others,
            "commits": {name: commit(path) for name, path in repos.items()}}
