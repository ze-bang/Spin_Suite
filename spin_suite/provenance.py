"""Where a result came from: the suite's own commit, and the machine and batch job a run used."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def suite_commit() -> str:
    """The suite's commit: ``$SPIN_SUITE_COMMIT`` if set, else ``_build_info.json`` beside the package (a source
    export), else git (``-dirty`` when tracked files differ), else 'unknown'."""
    env = os.environ.get("SPIN_SUITE_COMMIT")
    if env:
        return env
    here = Path(__file__).resolve().parent
    bi = here / "_build_info.json"
    if bi.exists():
        try:
            return str(json.loads(bi.read_text())["commit"])
        except (OSError, ValueError, KeyError):
            pass
    try:
        g = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True,  # noqa: E731
                                      timeout=20).stdout.strip()
        c = g("rev-parse", "HEAD")
        if c:
            dirty = bool(g("status", "--porcelain", "--untracked-files=no"))
            return c + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def host() -> dict:
    """The machine and batch job: host name, cluster name and Slurm job id (None outside a job)."""
    job = os.environ.get("SLURM_JOB_ID")
    step = os.environ.get("SLURM_ARRAY_TASK_ID")
    return {"host": platform.node() or None, "cluster": os.environ.get("SLURM_CLUSTER_NAME"),
            "job": (f"{job}_{step}" if job and step else job)}
