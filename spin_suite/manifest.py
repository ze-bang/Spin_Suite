"""The release manifest (``spin_suite/manifest.toml``): the code versions and commits that pass the shared test
together (docs/jobs.md). ``spin-suite manifest`` prints it; ``--check`` compares it with the cluster profile's pins.

    from spin_suite import manifest
    m = manifest.load()                 # the packaged manifest (or a path)
    manifest.match(m, profile)          # per code: same commit as the release, or how it differs
"""
from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

from . import pins as pn


class ManifestError(ValueError):
    pass


def load(path=None) -> dict:
    text = Path(path).read_text() if path else \
        resources.files("spin_suite").joinpath("manifest.toml").read_text()
    try:
        m = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ManifestError(f"manifest: {e}") from None
    problems = check(m)
    if problems:
        raise ManifestError("manifest: " + "; ".join(problems))
    return m


def check(m: dict) -> list:
    """Problems with a manifest's shape (empty when well formed)."""
    out = []
    for k in ("suite", "spin_model", "codes", "validation"):
        if not isinstance(m.get(k), dict):
            out.append(f"[{k}] missing")
    if out:
        return out
    if m["suite"].get("status") not in ("candidate", "release"):
        out.append("suite.status must be 'candidate' or 'release'")
    for name, c in m["codes"].items():
        if not isinstance(c, dict):
            out.append(f"codes.{name} must be a table")
            continue
        for k in ("version", "commit"):
            if not isinstance(c.get(k), str) or not c[k]:
                out.append(f"codes.{name}.{k} missing")
        if isinstance(c.get("commit"), str) and len(c["commit"]) != 40:
            out.append(f"codes.{name}.commit must be a full 40-character commit")
    if m["suite"].get("status") == "release":
        for t, v in m["validation"].items():
            if not (isinstance(v, dict) and v.get("result") == "PASS"):
                out.append(f"a release needs every tier passed; validation.{t} is {v}")
    return out


def match(m: dict, profile) -> dict:
    """{code: {"status": "same" | "different" | "unpinned" | "not in release", "release": commit, "pinned": commit}}
    for every code in the manifest or the profile."""
    out = {}
    codes = m["codes"]
    for name in sorted(set(codes) | set(profile.codes)):
        rel = codes.get(name, {}).get("commit")
        pin = (profile.codes.get(name).pin if name in profile.codes else {}) or {}
        pc = pin.get("commit")
        if name not in codes:
            st = "not in release"
        elif codes[name].get("connected") is False and name not in profile.codes:
            st = "not connected"
        elif not pc:
            st = "unpinned"
        else:
            st = "same" if pn.names_commit(rel, pc) else "different"
        out[name] = {"status": st, "release": rel, "pinned": pc}
    return out


def release_match(profile, code: str) -> str:
    """One code's status against the packaged manifest, for a result file's environment record."""
    try:
        return match(load(), profile).get(code, {}).get("status", "not in release")
    except ManifestError as e:
        return f"no manifest ({e})"


def table(m: dict, profile=None) -> str:
    s = m["suite"]
    lines = [f"spin_suite {s['version']} ({s['status']}); spin_model {m['spin_model']['version']} "
             f"{m['spin_model']['commit'][:10]}"]
    mt = match(m, profile) if profile is not None else {}
    lines.append(f"{'code':<22} {'method':<22} {'version':<9} {'commit':<12} {'public':<16} profile")
    for name, c in m["codes"].items():
        st = mt.get(name, {}).get("status", "-")
        lines.append(f"{name:<22} {c.get('method', '-'):<22} {c['version']:<9} {c['commit'][:10]:<12} "
                     f"{c.get('public', '-'):<16} {st}")
    for name, v in mt.items():
        if name not in m["codes"]:
            lines.append(f"{name:<22} {'-':<22} {'-':<9} {'-':<12} {'-':<16} {v['status']}")
    lines.append("validation: " + "; ".join(f"{k} {v.get('result')}" for k, v in m["validation"].items()))
    return "\n".join(lines)
