"""The planner: for one model and one task, ask every connected code whether it can, check every answer, and print
one table (method, can or cannot, engine, approximation, reasons, cost), with the model's own facts from
``spin_model``. It never runs anything a code said it cannot do (stage U1 runs nothing at all).

    p = plan("model.json", "thermodynamics")        # or a tasks.Task; task "all" keeps all six
    print(p.table()); json.dump(p.to_dict(), f)

A code's answer is shown only after it passes the support/1 reader and carries this model's hash. Otherwise the row
says why it was set aside: "not answering" (the code has no support/1 answer yet), "error" (the call failed),
"malformed" (the answer broke support/1), "wrong model" (the answer is for another hash).
"""
from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field

from . import __version__
from . import model as mdl
from . import profile as prof
from . import support as sup
from . import tasks as tk
from .adapters import AdapterError, NotAnswering, all_adapters

PLAN_SCHEMA = "spin_suite.plan/1"


@dataclass
class Row:
    """One code's verdict on one task. ``status``: answered, not answering, error, malformed, wrong model."""
    method: str
    code: str
    task: str
    status: str
    can: bool | None = None
    engine: str | None = None
    approximation: str | None = None
    reasons: list = field(default_factory=list)
    cost: dict | None = None
    note: str = ""

    @property
    def verdict(self) -> str:
        if self.status != "answered":
            return self.status
        return "can" if self.can else "cannot"


@dataclass
class Plan:
    task: object                 # a tasks.Task, or "all"
    facts: dict
    rows: list
    answers: dict                # code -> its checked support/1 answer (dict), or {"status", "note"}
    profile: str | None

    @property
    def task_names(self) -> list:
        return list(tk.TASK_NAMES) if self.task == "all" else [self.task.name]

    def to_dict(self) -> dict:
        return {"schema": PLAN_SCHEMA, "spin_suite_version": __version__,
                "task": "all" if self.task == "all" else self.task.to_dict(),
                "model": self.facts, "profile": self.profile,
                "rows": [r.__dict__ | {"verdict": r.verdict} for r in self.rows],
                "answers": self.answers}

    def table(self, width: int = 110) -> str:
        f = self.facts
        sc = f["sign_certificate"]
        sign = ("sign-free (" + sc.get("gauge", "") + ")" if sc.get("sign_free") else
                "not shown sign-free: " + "; ".join(sc.get("why", []) or [sc.get("error", "?")]))
        hints = ", ".join(k for k, v in f["symmetry_hints"].items() if v) or "none"
        lines = [f"model {f['name'] or '(unnamed)'}: N = {f['N']} sites, S = {', '.join(_s(s) for s in f['S'])}, "
                 f"{'infinite' if f['infinite'] else 'finite'}; hash {f['hash'][:16]}...",
                 f"  Hermitian: {'yes' if f['hermitian'] else 'NO (every code refuses it)'}; symmetry hints: {hints}; "
                 f"QMC sign certificate: {sign}",
                 f"  spin_model {f['spin_model_version']} ({f['spin_model_commit']}); profile: {self.profile or 'none'}"]
        for t in self.task_names:
            lines.append("")
            lines.append(f"task {t}")
            hdr = f"  {'method (code)':34} {'verdict':14} {'engine':20} {'cost':12} reasons / approximation"
            lines.append(hdr)
            lines.append("  " + "-" * (len(hdr) - 2))
            for r in (r for r in self.rows if r.task == t):
                cost = _cost(r.cost)
                head = f"  {r.method + ' (' + r.code + ')':34} {r.verdict:14} {(r.engine or '-'):20} {cost:12} "
                body = []
                if r.approximation:
                    body.append("approximation: " + r.approximation)
                body += r.reasons
                if r.note:
                    body.append(r.note)
                if not body:
                    body = ["-"]
                indent = " " * len(head)
                avail = max(30, width - len(head))
                first = True
                for b in body:
                    for k, w in enumerate(textwrap.wrap(b, avail) or ["-"]):
                        lines.append((head if first else indent) + ("" if k == 0 else "  ") + w)
                        first = False
        return "\n".join(lines)


def _s(s: float) -> str:
    return str(int(s)) if s == int(s) else f"{int(round(2 * s))}/2"


def _cost(c) -> str:
    if not c:
        return "-"
    parts = []
    if c.get("core_hours") is not None:
        parts.append(f"{c['core_hours']:.3g} ch")
    if c.get("memory_gb") is not None:
        parts.append(f"{c['memory_gb']:.3g} GB")
    return ", ".join(parts) or "-"


def _task(task):
    if task == "all":
        return "all"
    if isinstance(task, tk.Task):
        return task
    if isinstance(task, str):
        return tk.default(task)
    if isinstance(task, dict):
        return tk.from_dict(task)
    raise tk.TaskError(f"a task is a name, a tasks.Task or its dict, not {task!r}")


def ask(adapter, ref: mdl.ModelRef, profile: prof.Profile) -> tuple:
    """(status, checked support/1 dict or None, note) for one adapter."""
    try:
        doc = adapter.support(ref, profile)
    except NotAnswering as e:
        return "not answering", None, str(e)
    except AdapterError as e:
        return "error", None, str(e)
    try:
        sup.check(doc)
    except sup.SupportError as e:
        return "malformed", None, str(e)
    if doc["model_hash"] is not None and doc["model_hash"] != ref.hash:     # None: the code could not read it
        return "wrong model", None, (f"{adapter.code} answered for model hash {doc['model_hash'][:16]}..., "
                                     f"not this model's {ref.hash[:16]}...")
    return "answered", doc, ""


def plan(model_path, task="all", adapters=None, profile=None, cluster: dict | None = None) -> Plan:
    """Ask every adapter (default: all connected codes) about the model file for ``task`` (a name, a Task, its dict,
    or "all"). ``cluster`` replaces a lattice-form file's cluster (else the task's own ``cluster``, if any)."""
    task = _task(task)
    if cluster is None and task != "all":
        cluster = task.cluster
    profile = profile if isinstance(profile, prof.Profile) else prof.load(profile)
    ref = mdl.load(model_path, cluster)
    facts = mdl.facts(ref)
    adapters = all_adapters() if adapters is None else adapters
    rows, answers = [], {}
    names = list(tk.TASK_NAMES) if task == "all" else [task.name]
    for a in adapters:
        if not facts["hermitian"]:
            status, doc, note = "error", None, "not asked: H is not Hermitian (spin_model.check refuses it)"
        else:
            status, doc, note = ask(a, ref, profile)
        answers[a.code] = doc if doc is not None else {"status": status, "note": note}
        for t in names:
            if doc is None:
                rows.append(Row(a.method, a.code, t, status, note=note))
                continue
            ts = doc["tasks"][t]
            rows.append(Row(a.method, a.code, t, status, can=ts["can"], engine=ts["engine"],
                            approximation=ts.get("approximation"), reasons=list(ts["reasons"]), cost=ts["cost"]))
    return Plan(task=task, facts=facts, rows=rows, answers=answers, profile=profile.path)


def dumps(p: Plan) -> str:
    return json.dumps(p.to_dict(), indent=1, default=str)
