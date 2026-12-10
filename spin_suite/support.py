"""``support/1``: every code's answer to "can you run this model, and which tasks?" (docs/support-1.md).

    from spin_suite import support
    ans = support.read(doc_or_json_or_path)      # checked against schemas/support-1.json; SupportError if malformed
    ans.tasks["thermodynamics"].can, ans.tasks["thermodynamics"].reasons
    support.make(code=..., version=..., commit=..., model_hash=..., spin_model_version=..., tasks={...})

A reader never repairs an answer: a missing field, a wrong type, a task left out, a "cannot" without a reason or a
"can" with one is refused, with every violation named.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

from . import jsonschema_lite
from .tasks import TASK_NAMES

SCHEMA = "support/1"


class SupportError(ValueError):
    """A support/1 answer is malformed; ``problems`` lists every violation."""

    def __init__(self, problems, code=None):
        self.problems = list(problems)
        self.code = code
        who = f" from {code}" if code else ""
        super().__init__(f"malformed support/1 answer{who}: " + "; ".join(self.problems[:8]) +
                         (f"; and {len(self.problems) - 8} more" if len(self.problems) > 8 else ""))


@lru_cache(maxsize=1)
def schema() -> dict:
    """The support/1 JSON schema (schemas/support-1.json)."""
    s = json.loads(resources.files("spin_suite").joinpath("schemas", "support-1.json").read_text())
    jsonschema_lite.check_schema(s)
    return s


@dataclass(frozen=True)
class TaskSupport:
    can: bool
    engine: str | None
    cost: dict | None
    reasons: tuple
    approximation: str | None = None
    engines: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SupportAnswer:
    code: str
    version: str
    commit: str
    model_hash: str | None          # None: the code could not read the file (every task refused)
    spin_model_version: str
    tasks: dict
    answered_by: str | None
    doc: dict

    def task(self, name: str) -> TaskSupport:
        return self.tasks[name]


def problems(doc) -> list:
    """Every violation of support/1 by ``doc`` (empty: well formed)."""
    if not isinstance(doc, dict):
        return [f"$: a JSON object, not {type(doc).__name__}"]
    out = jsonschema_lite.validate(doc, schema())
    if not out and doc["model_hash"] is None:
        can = [n for n, t in doc["tasks"].items() if t["can"]]
        if can:
            out.append(f"$.model_hash: null (the code could not read the file) but it can do {', '.join(can)}")
    return out


def check(doc) -> dict:
    """``doc`` if it is a well-formed support/1 answer, else SupportError."""
    p = problems(doc)
    if p:
        raise SupportError(p, doc.get("code") if isinstance(doc, dict) else None)
    return doc


def read(src) -> SupportAnswer:
    """A checked SupportAnswer from a dict, JSON text or a file path."""
    if isinstance(src, dict):
        doc = src
    else:
        s = str(src)
        try:
            doc = json.loads(s if s.lstrip().startswith("{") else Path(s).read_text())
        except json.JSONDecodeError as e:
            raise SupportError([f"not JSON: {e}"]) from None
    check(doc)
    tasks = {n: TaskSupport(can=t["can"], engine=t["engine"], cost=t["cost"], reasons=tuple(t["reasons"]),
                            approximation=t.get("approximation"), engines=dict(t.get("engines", {})))
             for n, t in doc["tasks"].items()}
    return SupportAnswer(code=doc["code"], version=doc["version"], commit=doc["commit"], model_hash=doc["model_hash"],
                         spin_model_version=doc["spin_model_version"], tasks=tasks,
                         answered_by=doc.get("answered_by"), doc=doc)


# ---- building answers (adapters, and codes that use this package) -----------------------------------------------------
def can(engine: str, cost=None, approximation: str | None = None, engines: dict | None = None) -> dict:
    t = {"can": True, "engine": engine, "cost": cost, "reasons": []}
    if approximation:
        t["approximation"] = approximation
    if engines:
        t["engines"] = engines
    return t


def cannot(reasons, engines: dict | None = None) -> dict:
    reasons = [reasons] if isinstance(reasons, str) else list(reasons)
    t = {"can": False, "engine": None, "cost": None, "reasons": reasons}
    if engines:
        t["engines"] = engines
    return t


def make(*, code, version, commit, model_hash, spin_model_version, tasks: dict, answered_by=None, **extra) -> dict:
    """A support/1 document, checked (SupportError if the parts don't make a valid one)."""
    doc = {"schema": SCHEMA, "code": code, "version": version, "commit": commit, "model_hash": model_hash,
           "spin_model_version": spin_model_version, "tasks": {n: tasks[n] for n in TASK_NAMES if n in tasks}}
    for n in tasks:
        if n not in TASK_NAMES:
            doc["tasks"][n] = tasks[n]          # let the check name the unknown task
    if answered_by:
        doc["answered_by"] = answered_by
    doc.update(extra)
    return check(doc)
