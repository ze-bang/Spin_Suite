"""The planner with stand-in adapters (no code is called): every answer is checked, and a code whose answer is
missing, broken or for another model is shown as such, never as "can" or "cannot"."""
import json

import spin_model

from spin_suite import plan as pl
from spin_suite import profile as prof
from spin_suite import support as sup
from spin_suite import tasks as tk
from spin_suite.adapters import AdapterError, NotAnswering
from spin_suite.adapters.base import Adapter


def answer(h, can_thermo=True):
    t = {n: sup.cannot(f"no {n} here") for n in tk.TASK_NAMES}
    if can_thermo:
        t["thermodynamics"] = sup.can("sse", approximation="statistical, with error bars")
    return {"schema": "support/1", "code": "fake", "version": "1", "commit": "c0ffee", "model_hash": h,
            "spin_model_version": spin_model.__version__, "tasks": t}


class Fake(Adapter):
    def __init__(self, code, fn):
        self.code, self.method, self.fn = code, "fake method", fn

    def support(self, ref, profile):
        return self.fn(ref)


def _raise(e):
    raise e


def adapters():
    return [Fake("good", lambda r: answer(r.hash)),
            Fake("refuses", lambda r: answer(r.hash, can_thermo=False)),
            Fake("silent", lambda r: _raise(NotAnswering("no support/1 yet"))),
            Fake("crashes", lambda r: _raise(AdapterError("environment missing"))),
            Fake("broken", lambda r: {**answer(r.hash), "commit": 7}),
            Fake("other", lambda r: answer("cd" * 32))]


def test_plan_statuses_and_hash():
    path = str(spin_model.examples.path("xxz_chain"))
    p = pl.plan(path, tk.make("thermodynamics", temperatures=[0.5, 1.0]), adapters=adapters(),
                profile=prof.Profile(None, {}))
    assert p.facts["hash"] == spin_model.examples.load("xxz_chain").hash
    v = {r.code: r.verdict for r in p.rows}
    assert v == {"good": "can", "refuses": "cannot", "silent": "not answering", "crashes": "error",
                 "broken": "malformed", "other": "wrong model"}
    good = next(r for r in p.rows if r.code == "good")
    assert good.engine == "sse" and good.approximation.startswith("statistical")
    assert next(r for r in p.rows if r.code == "refuses").reasons == ["no thermodynamics here"]
    assert "commit" in next(r for r in p.rows if r.code == "broken").note
    d = json.loads(pl.dumps(p))
    assert d["schema"] == "spin_suite.plan/1" and d["task"]["task"] == "thermodynamics"
    assert d["answers"]["good"]["model_hash"] == p.facts["hash"]
    assert d["answers"]["silent"] == {"status": "not answering", "note": "no support/1 yet"}
    text = p.table()
    assert "task thermodynamics" in text and "not answering" in text and "wrong model" in text


def test_plan_all_tasks_has_one_row_per_code_and_task():
    path = str(spin_model.examples.path("spin1_chain_d"))
    p = pl.plan(path, "all", adapters=adapters()[:3], profile=prof.Profile(None, {}))
    assert len(p.rows) == 3 * 6
    assert p.facts["S"] == [1.0]
    assert p.table().count("task ") == 6


def test_facts_from_spin_model():
    path = str(spin_model.examples.path("triangular_xxz"))
    p = pl.plan(path, "ground_state", adapters=[], profile=prof.Profile(None, {}))
    m = spin_model.examples.load("triangular_xxz")
    c = spin_model.sign_certificate(m)
    assert p.facts["sign_certificate"]["sign_free"] == c["sign_free"]
    assert p.facts["hermitian"] is True and p.facts["N"] == m.N


def test_task_cluster_replaces_the_files_cluster():
    path = str(spin_model.examples.path("xxz_chain"))
    t = tk.make("ground_state", cluster={"L": [8], "bc": "periodic"})
    p = pl.plan(path, t, adapters=[], profile=prof.Profile(None, {}))
    assert p.facts["N"] == 8
    assert p.facts["hash"] == spin_model.examples.load("xxz_chain", {"L": [8], "bc": "periodic"}).hash
