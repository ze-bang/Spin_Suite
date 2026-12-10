"""The QED_NLCE_Spin adapter, on records shaped exactly as the code's own: its support/1 answer
(qed_nlce/spinmodel/support.py, branch support-query 512f8a6) and the runner's record of
qed_nlce.spinmodel.run.run (partial sums [n_orders][nT] per property energy, specific_heat, entropy, free_energy;
Euler and Wynn estimates [nT]). The code itself is not imported: the real runs are compared by
validation/tier0."""
from types import SimpleNamespace

import numpy as np
from _util import raises

from spin_suite import result as R
from spin_suite import support as sup
from spin_suite import tasks
from spin_suite.adapters import nlce
from spin_suite.adapters.base import AdapterError, NotRun, RunRequest
from spin_suite.tasks import TASK_NAMES

H = "ab" * 32
T = [0.5, 1.0, 2.0, 4.0]
BASE = {"energy": -0.4, "specific_heat": 0.1, "entropy": 0.6, "free_energy": -0.7}
APPROX = ("energy, heat capacity, entropy and free energy per site of the infinite lattice (no susceptibility) from "
          "the linked-cluster series truncated at the chosen order; trustworthy at temperatures where successive "
          "orders agree")


def sums(base, n_orders, nT):
    """S_k[i] = base + (i + 1) / 2^k: the change from order k-1 to k at temperature i is (i + 1) / 2^k."""
    return [[base + (i + 1) * 0.5 ** k for i in range(nT)] for k in range(n_orders)]


def record(T=T, orders=(1, 2, 3, 4, 5), expansion="site", props=tuple(BASE)):
    n = len(orders)
    return {"runner": "nlce_run/1", "qed_nlce_version": "0.1.0", "t3_commit": "512f8a6", "qed_version": "0.9.0",
            "qed_core": "/snap/python/qed/_core.cpython-311-x86_64-linux-gnu.so", "qed_commit": "1b4db6b9",
            "expansion": expansion, "max_order": orders[-1], "orders": list(orders), "T": list(T),
            "partial_sums": {p: sums(BASE[p], n, len(T)) for p in props},
            "euler": {p: [BASE[p] + 0.01] * len(T) for p in props},
            "wynn": {p: [BASE[p] + 0.02] * len(T) for p in props},
            "resummation": {"min_order": 1, "euler_terms": 3, "wynn_cycles": 2}, "constant_per_site": 0.0,
            "model": {"name": "xxz_chain", "energy_unit": "", "dim": 1, "n_basis": 1,
                      "model_hash_default_cluster": H},
            "model_hash": H, "n_clusters": n, "largest_cluster_sites": orders[-1],
            "clusters_per_order": {str(o): 1 for o in orders}, "ed_seconds": 0.05, "seconds": 0.4, "wall_s": 1.2,
            "log": ["5 distinct clusters, orders 1..5, largest 5 sites (0.0 s)"]}


def native_support(thermo=True, model_hash=H, cost=None):
    """qed_nlce.support(model) as the code writes it (no max_order: cost null)."""
    ts = {t: {"can": False, "engine": None, "cost": None, "reasons": ["NLCE gives thermodynamics only"]}
          for t in TASK_NAMES}
    if thermo:
        ts["thermodynamics"] = {"can": True, "engine": "nlce:site", "cost": cost, "reasons": [],
                                "approximation": APPROX}
    else:
        ts["thermodynamics"] = {"can": False, "engine": None, "cost": None,
                                "reasons": ["basis site 0 has spin S = 1: this NLCE diagonalizes clusters with "
                                            "QED_Spin, which stores spin 1/2 only"]}
    return {"schema": "support/1", "code": "QED_NLCE_Spin", "version": "0.1.0", "commit": "512f8a6",
            "model_hash": model_hash, "spin_model_version": "1.0.0", "tasks": ts}


class Fake(nlce.NlceAdapter):
    """The adapter with the code's calls replaced by recorded answers."""

    def __init__(self, probe=None, runner=None):
        self.probe_answer, self.runner_answer, self.calls = probe, runner, []

    def call_probe(self, ref, profile):
        return self.probe_answer

    def call_runner(self, req, task, profile, request, folder, timeout_s=None):
        self.calls.append({"request": request, "folder": folder, "timeout_s": timeout_s})
        return self.runner_answer


def thermo(observables=("energy", "heat_capacity")):
    return tasks.make("thermodynamics", temperatures=T, observables=list(observables))


def test_nlce_read_thermo_values_axes_errors():
    pt = nlce.read_thermo(record(), thermo())
    assert [o.name for o in pt.observables] == ["energy_per_site", "heat_capacity", "entropy", "free_energy"]
    e = pt.get("energy_per_site")
    assert list(e.axes) == ["T"] and np.array_equal(e.axes["T"], T)
    i = np.arange(1, len(T) + 1)
    assert np.allclose(e.value, BASE["energy"] + i * 0.5 ** 4)              # the order-5 partial sum (5th row)
    assert np.allclose(e.error, i * 0.5 ** 4)                               # |S_5 - S_4|
    assert np.allclose(pt.get("heat_capacity").value, BASE["specific_heat"] + i * 0.5 ** 4)
    assert e.estimator == {"kind": "truncated", "control": {"order": 5, "expansion": "site"}}
    assert e.units == "E" and pt.get("heat_capacity").units == "1"
    assert "raw partial sum at order 5" in e.note and "constant per site" in e.note
    assert "constant per site" not in pt.get("entropy").note
    assert pt.engine == "nlce:site"
    assert pt.validation["status"] == "unvalidated" and "order 5" in pt.validation["why_not"]
    c = pt.convergence
    assert c["orders"] == [1, 2, 3, 4, 5] and c["n_clusters"] == 5 and c["seconds"] == 0.4
    assert set(c["euler"]) == set(c["wynn"]) == set(nlce.PROPS)
    assert c["euler"]["heat_capacity"] == [BASE["specific_heat"] + 0.01] * len(T)
    assert np.allclose(c["last_order_change"]["free_energy"], -i * 0.5 ** 4)
    assert c["not_given"] == []
    assert pt.parameters == {"expansion": "site", "max_order": 5, "qed_version": "0.9.0",
                             "qed_core": record()["qed_core"], "qed_commit": "1b4db6b9", "t3_commit": "512f8a6"}


def test_nlce_point_is_a_valid_result():
    pt = nlce.read_thermo(record(), thermo())
    pt.approximation = APPROX
    res = R.Result(model={"hash": H, "spin_model_version": "1.0.0", "spin_model_commit": "x", "name": "m", "N": 4,
                          "S": [0.5] * 4, "cluster": None, "file": "m.json"},
                   run={"method": "NLCE", "code": "QED_NLCE_Spin", "code_version": "0.1.0", "code_commit": "512f8a6",
                        "environment": {}},
                   points=[pt], suite={"version": "0", "commit": "x"})
    assert res.problems() == []
    back = R.Point.from_dict(pt.to_dict())                   # the JSON form keeps the numbers
    assert np.allclose(back.get("entropy").error, pt.get("entropy").error)


def test_nlce_only_what_the_task_asks_plus_entropy_and_free_energy():
    pt = nlce.read_thermo(record(), thermo(("entropy", "susceptibility", "magnetization")))
    assert [o.name for o in pt.observables] == ["entropy", "free_energy"]
    assert pt.convergence["not_given"] == ["susceptibility", "magnetization"]
    pt = nlce.read_thermo(record(props=("energy", "specific_heat")), thermo())   # a record without S and F
    assert [o.name for o in pt.observables] == ["energy_per_site", "heat_capacity"]
    assert pt.convergence["not_given"] == ["entropy", "free_energy"]
    with raises(AdapterError, match="no partial sums of ['specific_heat']"):
        nlce.read_thermo(record(props=("energy", "entropy")), thermo())


def test_nlce_single_order_has_no_error_and_bond_orders_start_at_zero():
    pt = nlce.read_thermo(record(orders=(1,)), thermo())
    assert all(o.error is None for o in pt.observables)
    assert pt.convergence["last_order_change"]["energy_per_site"] is None
    pt = nlce.read_thermo(record(orders=(0, 1, 2, 3), expansion="bond"), thermo())
    e = pt.get("energy_per_site")
    assert e.estimator["control"] == {"order": 3, "expansion": "bond"} and pt.engine == "nlce:bond"
    assert np.allclose(e.error, np.arange(1, len(T) + 1) * 0.5 ** 3)


def test_nlce_temperature_mismatch_is_an_error():
    with raises(AdapterError, match="temperatures differ"):
        nlce.read_thermo(record(T=[0.5, 1.0, 2.0, 4.0 * (1 + 1e-9)]), thermo())
    with raises(AdapterError, match="temperatures differ"):
        nlce.read_thermo(record(T=T[:3]), thermo())
    nlce.read_thermo(record(T=[t * (1 + 1e-14) for t in T]), thermo())     # within 1e-12 relative
    bad = record()
    bad["partial_sums"]["energy"] = bad["partial_sums"]["energy"][:-1]
    with raises(AdapterError, match="shape"):
        nlce.read_thermo(bad, thermo())


def test_nlce_other_tasks_are_not_run():
    for t in ("ground_state", "spectrum"):
        with raises(NotRun, match="thermodynamics only"):
            nlce.NlceAdapter().run_task(None, tasks.make(t), None)


def test_nlce_support_passes_the_native_answer():
    ref = SimpleNamespace(hash=H, path="/m.json", cluster=None)
    for thermo_can in (True, False):
        nat = native_support(thermo_can)
        a = Fake(probe=nat).support(ref, None)
        assert a is nat
        ans = sup.read(a)
        assert ans.tasks["thermodynamics"].can is thermo_can and ans.model_hash == H
        assert all(not ans.tasks[t].can for t in TASK_NAMES if t != "thermodynamics")
    a = sup.read(Fake(probe=native_support(thermo=False, model_hash=None)).support(ref, None))
    assert a.model_hash is None and not any(t.can for t in a.tasks.values())   # the code could not read the file
    with raises(sup.SupportError, match="could not read the file"):
        sup.read(Fake(probe=native_support(model_hash=None)).support(ref, None))
    with raises(AdapterError, match="no support/1 answer"):
        Fake(probe={"something": "else"}).support(ref, None)
    # a cost without support/1's keys (QED_NLCE_Spin before 6b1a45b, asked with max_order) is malformed
    with raises(sup.SupportError, match="core_hours"):
        sup.read(native_support(cost={"max_order": 4, "clusters": 5, "largest_cluster_sites": 4}))


def test_nlce_support_for_a_file_the_probe_could_not_read():
    nat = {"refused": "JSONDecodeError: Expecting value: line 1 column 1 (char 0)", "code": "QED_NLCE_Spin",
           "version": "0.1.0", "commit": "512f8a6", "thermodynamics_only": "NLCE gives thermodynamics only",
           "spin_model_version": "1.0.0"}
    a = sup.read(Fake(probe=nat).support(SimpleNamespace(hash=H, path="/m.json", cluster=None), None))
    assert a.model_hash == H and a.code == "QED_NLCE_Spin" and a.commit == "512f8a6"
    assert all(not a.tasks[t].can for t in TASK_NAMES)
    assert a.tasks["thermodynamics"].reasons == ("QED_NLCE_Spin: " + nat["refused"],)
    assert a.tasks["quench"].reasons == ("NLCE gives thermodynamics only",)


def test_nlce_run_task_request_and_checks():
    cluster = {"L": [4], "bc": "periodic"}
    ans = sup.read(native_support())
    ref = SimpleNamespace(hash=H, path="/abs/m.json", cluster=cluster)
    req = RunRequest(ref=ref, answer=ans, workdir="/nowhere")
    ad = Fake(runner=record())
    pt = ad.run_task(req, thermo(), None)
    call = ad.calls[0]
    assert call["request"] == {"model": "/abs/m.json", "cluster": cluster, "expansion": "site", "max_order": 5,
                               "temperatures": T}
    assert call["folder"] == "nlce-thermodynamics" and call["timeout_s"] == 1800
    assert pt.approximation == APPROX and pt.engine == "nlce:site"
    req2 = RunRequest(ref=ref, answer=ans, workdir="/nowhere", options={"expansion": "bond", "max_order": "7"})
    ad2 = Fake(runner=record(orders=(0, 1, 2, 3, 4, 5, 6, 7), expansion="bond"))
    pt2 = ad2.run_task(req2, thermo(), None)
    assert ad2.calls[0]["request"]["expansion"] == "bond" and ad2.calls[0]["request"]["max_order"] == 7
    assert pt2.engine == "nlce:bond" and pt2.get("entropy").estimator["control"]["order"] == 7
    with raises(AdapterError, match="refused the run"):
        Fake(runner={"runner": "nlce_run/1", "refused": "RefusedModel: no plaquette"}).run_task(req, thermo(), None)
    wrong = record()
    wrong["model_hash"] = "cd" * 32
    with raises(AdapterError, match="not the suite's"):
        Fake(runner=wrong).run_task(req, thermo(), None)
    with raises(AdapterError, match="max_order must be at least 1"):
        Fake(runner=record()).run_task(RunRequest(ref=ref, answer=ans, workdir="/nowhere",
                                                  options={"max_order": 0}), thermo(), None)


def test_nlce_default_expansion_and_sources():
    assert nlce.default_expansion("nlce:up,down") == "up,down"
    assert nlce.default_expansion("nlce:site") == "site"
    assert nlce.default_expansion(None) == "site" and nlce.default_expansion("nlce:") == "site"
    ad = nlce.NlceAdapter()
    assert ad.code == "QED_NLCE_Spin" and ad.method == "NLCE"
    for src in (ad.probe_source(), ad.runner_source()):
        assert "import spin_suite" not in src and "from spin_suite" not in src   # they run in the code's environment
        assert "import qed_nlce.spinmodel.run as" not in src                       # the package rebinds run()
