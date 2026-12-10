"""Pinned environments: each code the suite runs is one frozen build, named in the cluster profile by its commit and
path (``[codes.<code>.pin]``), and checked before a campaign runs (``spin-suite pins``; docs/jobs.md).

    [codes.qmc_suite.pin]
    commit = "02b8d6febeb10438ffe8f7ebb72c6f1f61aa9b32"   # the code's commit (full or >= 7 characters)
    version = "1.1.0"                                       # optional
    path = "/path/to/frozen/qmc_suite-02b8d6f"              # the frozen build (a folder, or a file)
    commit_file = "COMMIT"            # a file under path whose text names the commit (default COMMIT; "" = none;
                                      # "git" = the path is a git checkout: its HEAD)
    files = {"bin/qmc-gsse" = "<sha256>"}                   # optional: files that must have these hashes
    freeze_sha256 = "<sha256>"        # optional: sha256 of `python -m pip freeze --all | LC_ALL=C sort` run in the
                                      # code's environment (a venv the build does not own); checked with --freeze
    freeze = false                    # the code has no Python environment to fingerprint (default true)
    deps = [{name = "venv build", path = "/path/v1.0.0", commit = "bd7e89b", commit_file = "PROVENANCE.md"}]
    note = "how it was built"

A check never builds or changes anything: it reads the files (and, with ``freeze=True``, runs pip freeze in the
code's environment, which only a batch job or a short interactive job may do on a cluster)."""
from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

from . import profile as prof

PIN_KEYS = ("commit", "version", "path", "commit_file", "files", "freeze", "freeze_sha256", "deps", "note")
FREEZE_CMD = '"$SPIN_SUITE_PY" -m pip freeze --all 2>/dev/null | LC_ALL=C sort | sha256sum | cut -c1-64'
_SHA = re.compile(r"\b[0-9a-f]{7,40}\b")


def names_commit(text: str, commit: str) -> bool:
    """Whether ``text`` names ``commit``: some hex token of 7-40 characters in it is a prefix of the commit or the
    commit a prefix of it (a short and a full form of the same commit match)."""
    c = commit.strip().lower()
    if len(c) < 7:
        return False
    return any(t.startswith(c) or c.startswith(t) for t in _SHA.findall(text.lower()))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_build(where: str, path: str | None, commit: str, commit_file: str | None) -> tuple:
    """(problems, observed) for one build folder: it exists, and its commit file names the commit."""
    problems, observed = [], {}
    if not path:
        return [f"{where}: no path"], observed
    p = Path(path)
    if not p.exists():
        return [f"{where}: {path} does not exist"], observed
    if commit_file == "git":
        import subprocess
        try:
            head = subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            head = ""
            problems.append(f"{where}: git rev-parse failed in {path}: {e}")
        observed["commit_file"] = f"git HEAD {head}"
        if head and not names_commit(head, commit):
            problems.append(f"{where}: {path} is at {head[:12]}, not {commit}")
    elif commit_file:
        f = p / commit_file
        if not f.is_file():
            problems.append(f"{where}: {f} is missing")
        else:
            text = f.read_text(errors="replace")[:8192]
            first = text.strip().splitlines()[0] if text.strip() else ""
            observed["commit_file"] = first[:120]
            if not names_commit(text, commit):
                problems.append(f"{where}: {f} does not name commit {commit}")
    return problems, observed


def check(ce: prof.CodeEnv, *, freeze: bool = False) -> dict:
    """One code's pin checked: {code, pinned, ok, problems, commit, path, observed}. ``pinned`` is False when the
    profile entry has no pin (then ok is False: a campaign runs pinned codes only)."""
    pin = dict(ce.pin)
    rec = {"code": ce.code, "pinned": bool(pin), "ok": False, "problems": [], "commit": pin.get("commit"),
           "version": pin.get("version"), "path": pin.get("path"), "observed": {}}
    if not pin:
        rec["problems"].append(f"{ce.code}: the profile entry has no [pin]")
        return rec
    cf = pin.get("commit_file", "COMMIT")
    probs, obs = _check_build(ce.code, pin.get("path"), pin["commit"], cf or None)
    rec["problems"] += probs
    rec["observed"].update(obs)
    for rel, want in dict(pin.get("files") or {}).items():
        f = Path(pin.get("path") or "") / rel
        if not f.is_file():
            rec["problems"].append(f"{ce.code}: pinned file {f} is missing")
            continue
        got = sha256_file(f)
        rec["observed"][f"sha256:{rel}"] = got
        if got != want:
            rec["problems"].append(f"{ce.code}: {rel} has sha256 {got[:16]}..., the pin says {want[:16]}...")
    deps = []
    for d in pin.get("deps") or []:
        dp, dobs = _check_build(f"{ce.code} dep {d.get('name', '?')}", d.get("path"), str(d.get("commit", "")),
                                d.get("commit_file", "COMMIT") or None)
        rec["problems"] += dp
        deps.append({**d, "observed": dobs, "ok": not dp})
    if deps:
        rec["deps"] = deps
    if freeze and pin.get("freeze", True):
        try:
            with tempfile.TemporaryDirectory(prefix="spin_suite_pin_") as tmp:
                r = prof.call_shell(ce, FREEZE_CMD.replace("$SPIN_SUITE_PY", ce.python), cwd=tmp, timeout_s=300)
            got = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        except prof.CallError as e:
            got = ""
            rec["problems"].append(f"{ce.code}: pip freeze failed in the code's environment: {e}")
        if got:
            rec["observed"]["freeze_sha256"] = got
            want = pin.get("freeze_sha256")
            if want and got != want:
                rec["problems"].append(f"{ce.code}: the environment's packages changed (pip freeze sha256 "
                                       f"{got[:16]}..., the pin says {want[:16]}...)")
            if not want:
                rec["freeze_unpinned"] = True
    rec["ok"] = not rec["problems"]
    return rec


def check_all(profile: prof.Profile, codes=None, *, freeze: bool = False) -> list:
    names = list(codes) if codes else sorted(profile.codes)
    return [check(profile.env_for(c), freeze=freeze) for c in names]


def table(recs) -> str:
    lines = [f"{'code':<22} {'pin':<6} {'commit':<12} {'version':<9} path / problems"]
    for r in recs:
        lines.append(f"{r['code']:<22} {('ok' if r['ok'] else 'FAIL'):<6} {str(r.get('commit') or '-')[:10]:<12} "
                     f"{str(r.get('version') or '-'):<9} {r.get('path') or '-'}")
        for p in r["problems"]:
            lines.append(f"{'':<22} {'':<6} {p}")
        if "freeze_sha256" in r["observed"]:
            lines.append(f"{'':<22} {'':<6} pip freeze sha256 {r['observed']['freeze_sha256']}"
                         + (" (not pinned yet)" if r.get("freeze_unpinned") else ""))
    return "\n".join(lines)
