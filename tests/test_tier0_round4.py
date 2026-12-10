"""Regression tests for what the third stage-U2 tier-0 run found.

1. DMRG purification on the 12-site 2D clusters is not controlled at the bond dimension tier 0 can afford (exact needs
   4096; at 128 with a partner at 64 three runs timed out at 40 min and two differed from ED by 2-4e-2, beyond twice
   their change from the partner). Those cases now skip DMRG thermodynamics (reported as SKIPPED with the reason) and
   each 2D model runs it on an open cluster of 6-8 sites, DMRG only, where purification is exact at bond dimension
   256 (Hilbert-space dimension <= 256), so only the imaginary-time step is left to judge.
2. dmrg_suite's second level on the 3 x 4 periodic ring-exchange cluster does not converge (energy still changing by
   ~1e-4 per sweep at an exact bond dimension, run to run 2e-5 to 3e-4 above ED; a check with 96 final
   sweeps: 2.5e-4). The adapter marks the point not converged. known_issues.json lists it as kind "disagree": a DISAGREE on
   those observables is reported as KNOWN-ISSUE only while the code's own record says not converged."""
import importlib.util
import json
import math
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIER0 = HERE.parent / "validation" / "tier0"


def _tier0():
    spec = importlib.util.spec_from_file_location("tier0", TIER0 / "tier0.py")
    t0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0)
    return t0


def _spec():
    return json.loads((TIER0 / "cases.json").read_text())


# ---- 1. skips and the cases that cover them ------------------------------------------------------------------------
def test_case_names_unique():
    t0 = _tier0()
    names = [t0.case_name(c) for c in _spec()["cases"]]
    assert len(names) == len(set(names)), names


def test_every_skip_is_covered_where_the_method_is_exact():
    from spin_suite import model as mdl
    from spin_suite.adapters import dmrg
    t0 = _tier0()
    spec = _spec()
    cases = {t0.case_name(c): c for c in spec["cases"]}
    n = 0
    for name, c in cases.items():
        for code, tasks_ in (c.get("skip") or {}).items():
            assert code in t0.CODES, code
            for task, s in tasks_.items():
                n += 1
                assert task in c["tasks"] and s["why"], (name, task)
                cov = cases[s["covered_by"]]
                assert t0.model_path(cov) == t0.model_path(c), (name, s["covered_by"])
                assert task in cov["tasks"] and code in t0.case_codes(cov, t0.CODES), s["covered_by"]
                assert task not in t0.skipped(cov, code)
                if (code, task) == ("dmrg_suite", "thermodynamics"):
                    # purification is exact when the Hilbert space fits in its bond dimension
                    m = mdl.load(t0.model_path(cov), cov.get("cluster")).model
                    dim = math.prod(int(s2) + 1 for s2 in m.twoS)
                    chi = t0.options_for(cov, spec["params"]).get(code, {}).get("evo_chi", dmrg.DEFAULTS["evo_chi"])
                    assert dim <= chi, (s["covered_by"], dim, chi)
    assert n >= 6, n


def test_skipped_task_not_run_but_other_codes_run_it():
    t0 = _tier0()
    spec = _spec()
    c = next(c for c in spec["cases"] if t0.case_name(c) == "square_j1j2")
    names = lambda ts: [t.name for t in ts]  # noqa: E731
    assert "thermodynamics" not in names(t0.tasks_for(c, spec["params"], "dmrg_suite"))
    assert "ground_state" in names(t0.tasks_for(c, spec["params"], "dmrg_suite"))
    assert "thermodynamics" in names(t0.tasks_for(c, spec["params"], "qmc_suite"))
    assert "thermodynamics" in names(t0.tasks_for(c, spec["params"], None))
    assert t0.runs_any(c, "dmrg_suite") and t0.runs_any(c, None)
    cov = next(c for c in spec["cases"] if t0.case_name(c) == "square_j1j2_open8")
    assert t0.case_codes(cov, t0.CODES) == ["dmrg_suite"]


def test_judge_reports_skips_and_limits_codes():
    t0 = _tier0()
    case = {"name": "skip_probe", "example": "xxz_chain", "cluster": {"L": [6], "bc": "periodic"},
            "tasks": ["thermodynamics"], "codes": ["dmrg_suite"],
            "skip": {"dmrg_suite": {"thermodynamics": {"why": "w", "covered_by": "x"}}}}
    assert not t0.runs_any(case, "dmrg_suite")
    with tempfile.TemporaryDirectory() as d:
        final, _, _ = t0.judge(case, [{"case": "skip_probe", "code": None, "error": "boom"}], t0.CODES, Path(d), [])
    who_st = [(w, t, st) for w, t, st, _ in final]
    assert ("dmrg_suite", "thermodynamics", "SKIPPED") in who_st
    assert ("reference", "-", "FAIL") in who_st                       # the reference's own error is kept
    assert not any(w in ("dmrg_suite", "qmc_suite", "QED_Spin") and st == "FAIL" for w, t, st in who_st), who_st
    det = next(d for w, t, st, d in final if st == "SKIPPED")
    assert det == "w; judged on case x"


# ---- 2. a known disagreement, excused only while the code says it is not converged ---------------------------------
def _rows(*obs):
    from spin_suite import compare as C
    return [C.Row(model="m", hash="h", task="t", observable=o, method="DMRG", code="dmrg_suite", estimator="x",
                  verdict="DISAGREE", detail="max |diff| 1.73e-05 (tol 1.0e-07)") for o in obs]


def _native_spectrum(converged):
    # dmrg_run's record of round 3, square_ring_exchange 3 x 4 periodic, sweeps shortened
    sw = lambda e: [{"sweep": 26, "energy": e - 8.8e-5}, {"sweep": 27, "energy": e}]  # noqa: E731
    return {"N": 12, "sectors": [
        {"twoSz": 0, "energies": [-9.248735912991805, -7.414282037924419], "last_sweeps": [sw(-9.2487), sw(-7.4142)],
         "overlaps": [[], [8.5e-16]], "final_sweeps": 24, "rounds": 3, "converged": converged},
        {"twoSz": 2, "energies": [-8.014866982946442, -8.014866982946458], "last_sweeps": [sw(-8.01), sw(-8.01)],
         "overlaps": [[], [2e-17]], "final_sweeps": 6, "rounds": 1, "converged": True}]}


def test_adapter_marks_unconverged_levels():
    """The known issue's match string is the adapter's own wording for an excited state that did not converge."""
    from spin_suite import tasks
    from spin_suite.adapters import dmrg
    k = next(k for k in _tier0().load_known() if k.get("kind") == "disagree")
    cl = {"L": [3, 4], "bc": "periodic"}
    sp = tasks.make("spectrum", cluster=cl, levels=2, sectors=[{"Sz": 0.0}, {"Sz": 1.0}])
    v = dmrg.read_spectrum(_native_spectrum(False), sp, 256).validation
    assert v["status"] == "unvalidated" and all(m in v["why_not"] for m in k["match"]), v
    assert dmrg.read_spectrum(_native_spectrum(True), sp, 256).validation["status"] == "validated"
    gs = tasks.make("ground_state", cluster=cl, observables=["energy", "gap"], sector={"Sz": 0})
    nat = {"N": 12, "energy": -9.248735912991805, "levels": [-9.248735912991805, -7.414282037924419],
           "sweeps": [{"sweep": 8, "energy": -9.248735912991805, "max_discarded_weight": 0.0},
                      {"sweep": 9, "energy": -9.248735912991805, "max_discarded_weight": 0.0}],
           "levels_rounds": {"final_sweeps": 24, "rounds": 3, "converged": False}}
    v = dmrg.read_ground_state(nat, gs, None, 256).validation
    assert v["status"] == "unvalidated" and all(m in v["why_not"] for m in k["match"]), v


def test_known_disagree_only_while_not_converged():
    t0 = _tier0()
    known = t0.load_known()
    nc = [{"status": "unvalidated", "why_not": "not converged: excited states by orthogonality at chi 256"}]
    ok = [{"status": "validated", "how": "converged in sweeps"}]
    case = "square_ring_exchange"
    st = lambda *a: t0.disagree_verdict(known, *a)[2]  # noqa: E731
    assert st(case, "dmrg_suite", "spectrum", _rows("level_energies"), nc) == "KNOWN-ISSUE"
    assert st(case, "dmrg_suite", "ground_state", _rows("gap"), nc) == "KNOWN-ISSUE"
    # a converged answer, another observable, case or code, or no record of the code's own status: DISAGREE
    assert st(case, "dmrg_suite", "spectrum", _rows("level_energies"), ok) == "DISAGREE"
    assert st(case, "dmrg_suite", "spectrum", _rows("level_energies"), nc + ok) == "DISAGREE"
    assert st(case, "dmrg_suite", "ground_state", _rows("gap", "energy_per_site"), nc) == "DISAGREE"
    assert st("square_j1j2", "dmrg_suite", "spectrum", _rows("level_energies"), nc) == "DISAGREE"
    assert st(case, "qmc_suite", "spectrum", _rows("level_energies"), nc) == "DISAGREE"
    assert st(case, "dmrg_suite", "spectrum", _rows("level_energies"), []) == "DISAGREE"
    # a "disagree" entry never excuses a failure, and a FAIL entry never excuses a disagreement
    assert t0.failed_verdict(known, case, "dmrg_suite", "spectrum", "AdapterError: not converged")[2] == "FAIL"
    assert st("dimer_field", "dmrg_suite", "spectrum", _rows("level_energies"), nc) == "DISAGREE"
    # converged and agreeing next time: reported as gone
    gone = t0.gone_verdicts(known, case, [("dmrg_suite", "spectrum", "AGREE", "2 observables agree"),
                                          ("dmrg_suite", "ground_state", "AGREE", "8 observables agree")])
    assert sorted(g[1] for g in gone) == ["ground_state", "spectrum"] and all(g[2] == "KNOWN-ISSUE-GONE" for g in gone)


def test_disagree_entries_name_observables():
    t0 = _tier0()
    for k in t0.load_known():
        assert k.get("kind", "fail") in ("fail", "disagree"), k
        if k.get("kind") == "disagree":
            assert k["observables"] and all(isinstance(o, str) for o in k["observables"])
