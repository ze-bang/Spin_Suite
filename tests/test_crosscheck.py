"""Stage U3: cross-method checks beyond exact diagonalization (spin_suite.crosscheck) on result files written as the
adapters write them, and the QMC adapter's S^zz(q) from qmc-gsse's moments and its ground_engine option."""
import json
import tempfile
from pathlib import Path

import numpy as np

from _util import raises

from spin_suite import crosscheck as X
from spin_suite import result as R
from spin_suite import support as sup
from spin_suite import tasks
from spin_suite.adapters import qmc
from spin_suite.adapters.base import NotRun, RunRequest
from spin_suite.model import load
from spin_suite.tasks import TASK_NAMES

ROOT = Path(__file__).resolve().parent.parent
SQ = str(ROOT / "validation" / "models" / "square_heisenberg.json")
T = [0.5, 1.0, 2.0, 4.0]


def _write(cd, run_id, code, method, ref, points):
    res = R.Result(model=R.model_record(ref), run={"method": method, "code": code, "code_version": "0",
                                                   "code_commit": "0", "environment": {}}, points=points)
    d = Path(cd) / "results" / run_id
    d.mkdir(parents=True, exist_ok=True)
    return res.write(d / f"{run_id}-{code}.h5")


def _pt(task, *obs):
    return R.Point(task=task.to_dict(), observables=list(obs), validation=R.unvalidated("test"))


def _campaign(cd, checks):
    ref8 = load(SQ, {"L": [2, 4], "bc": ["open", "periodic"]})
    ref4 = load(SQ, {"L": [1, 4], "bc": ["open", "periodic"]})
    gs = tasks.make("ground_state", observables=["energy", "structure_factor"], wavevectors=[[0.5, 0.5], [0, 0]])
    th = tasks.make("thermodynamics", temperatures=T)
    var = {"kind": "variational_upper_bound", "control": {"chi": 64}}
    tr = {"kind": "truncated", "control": {"chi": 64}}
    _write(cd, "dmrg", "dmrg_suite", "DMRG", ref8, [_pt(gs, R.Observable("energy_per_site", -0.5, var),
                                                         R.Observable("structure_factor", [0.9, 0.0],
                                                                      tr, component="zz",
                                                                      axes={"q": [[0.5, 0.5], [0, 0]]}))])
    _write(cd, "dmrg-half", "dmrg_suite", "DMRG", ref8, [_pt(gs, R.Observable("energy_per_site", -0.4999, var),
                                                              R.Observable("structure_factor", [0.8999, 0.0],
                                                                           tr, component="zz",
                                                                           axes={"q": [[0.5, 0.5], [0, 0]]}))])
    rng = np.random.default_rng(5)
    s = -0.5002 + rng.normal(0, 4e-4, 16)
    q = 0.9 + rng.normal(0, 4e-4, (16, 1))
    st = {"kind": "statistical"}
    _write(cd, "qmc", "qmc_suite", "QMC", ref8, [
        _pt(th, R.Observable("energy_per_site", -0.1 * np.ones(4) / np.asarray(T), st, axes={"T": T},
                             error=1e-4 * np.ones(4))),
        _pt(gs, R.Observable("energy_per_site", float(s.mean()), st, error=float(s.std(ddof=1) / 4), samples=s),
            R.Observable("structure_factor", q.mean(axis=0), st, component="zz", axes={"q": [[0.5, 0.5]]},
                         error=q.std(axis=0, ddof=1) / 4, samples=q))])
    _write(cd, "far", "qmc_suite", "QMC", ref8, [_pt(gs, R.Observable("energy_per_site", -0.51, st, error=1e-4))])
    _write(cd, "cl", "Classical_MCMC_Spin", "classical Monte Carlo", ref8,
           [_pt(gs, R.Observable("classical_energy_per_site", [-0.375], var, axes={"config": [0]}))])
    eL = -0.1 / np.asarray(T) - 0.01                    # bulk -0.1/T: (8 eL - 4 eS)/4 with eS = -0.1/T - 0.02
    eS = -0.1 / np.asarray(T) - 0.02
    _write(cd, "L8", "dmrg_suite", "DMRG", ref8, [_pt(th, R.Observable("energy_per_site", eL, tr, axes={"T": T},
                                                                        error=[1e-2, 1e-6, 1e-6, 1e-6]))])
    _write(cd, "L4", "dmrg_suite", "DMRG", ref4, [_pt(th, R.Observable("energy_per_site", eS, tr, axes={"T": T},
                                                                        error=[1e-2, 1e-6, 1e-6, 1e-6]))])
    _write(cd, "nlce", "QED_NLCE_Spin", "NLCE", ref8, [_pt(th, R.Observable(
        "energy_per_site", -0.1 / np.asarray(T) + 1e-6, tr, axes={"T": T}, error=[0.05, 1e-5, 1e-6, 1e-7]))])
    runs = [{"id": i, "model": SQ, "model_ref": "sq", "cluster": None, "codes": ["x"]}
            for i in ("dmrg", "dmrg-half", "qmc", "far", "cl", "L8", "L4", "nlce", "missing")]
    (Path(cd) / "spec.json").write_text(json.dumps({"campaign": {"name": "t", "description": "d"}, "runs": runs,
                                                    "checks": checks, "suite": {"commit": "x"}}))


CHECKS = [
    {"id": "e0", "kind": "agree", "why": "same cylinder",
     "a": {"run": "dmrg", "observable": "energy_per_site", "partner": "dmrg-half"},
     "b": {"run": "qmc", "task": "ground_state", "observable": "energy_per_site"}},
    {"id": "e0-far", "kind": "agree", "why": "a planted disagreement",
     "a": {"run": "dmrg", "observable": "energy_per_site", "partner": "dmrg-half"},
     "b": {"run": "far", "observable": "energy_per_site"}},
    {"id": "szz", "kind": "agree", "why": "same state",
     "a": {"run": "dmrg", "observable": "structure_factor", "component": "zz", "partner": "dmrg-half"},
     "b": {"run": "qmc", "task": "ground_state", "observable": "structure_factor", "component": "zz"}},
    {"id": "bound", "kind": "bound", "why": "product states",
     "a": {"run": "dmrg", "observable": "energy_per_site"},
     "b": {"run": "cl", "observable": "classical_energy_per_site"}},
    {"id": "bound-wrong", "kind": "bound", "why": "reversed on purpose",
     "a": {"run": "cl", "observable": "classical_energy_per_site"},
     "b": {"run": "dmrg", "observable": "energy_per_site"}},
    {"id": "bulk", "kind": "agree", "why": "bulk vs infinite",
     "a": {"run": "nlce", "observable": "energy_per_site", "converged_rtol": 1e-3},
     "b": {"bulk": ["L8", "L4"], "observable": "energy_per_site", "window": {"T_min": 1.0}}, "rtol": 1e-4},
    {"id": "show", "kind": "show", "why": "classical limit",
     "a": {"run": "qmc", "task": "thermodynamics", "observable": "energy_per_site"},
     "b": {"run": "nlce", "observable": "energy_per_site"}},
    {"id": "gone", "kind": "agree", "why": "the job never ran",
     "a": {"run": "missing", "observable": "energy_per_site"}, "b": {"run": "qmc", "observable": "energy_per_site"}},
]


def test_checks_verdicts():
    with tempfile.TemporaryDirectory() as cd:
        _campaign(cd, CHECKS)
        out = {c["id"]: X.run_check(Path(cd), c) for c in X.validate_checks(CHECKS, {r for r in
               ("dmrg", "dmrg-half", "qmc", "far", "cl", "L8", "L4", "nlce", "missing")})}
        assert out["e0"].verdict == "agree", out["e0"].detail
        assert out["e0-far"].verdict == "DISAGREE"
        assert out["szz"].verdict == "agree" and out["szz"].n_compared == 1      # q = 0 only on the DMRG side
        assert out["bound"].verdict == "holds" and out["bound-wrong"].verdict == "VIOLATED"
        b = out["bulk"]
        assert b.verdict == "agree" and b.n_compared == 3, b.detail               # T = 0.5 outside both windows
        assert "excluded" in b.detail
        bulk = {r[0]: r[3] for r in b.rows}
        assert abs(bulk[2.0] - (-0.05)) < 1e-12                                    # (8 eL - 4 eS) / 4
        assert out["show"].verdict == "shown" and out["gone"].verdict == "no data"


def test_validate_checks_errors():
    ids = {"a", "b"}
    with raises(X.CheckError, match="why"):
        X.validate_checks([{"id": "x", "kind": "agree", "why": "", "a": {"run": "a", "observable": "e"},
                            "b": {"run": "b", "observable": "e"}}], ids)
    with raises(X.CheckError, match="kind"):
        X.validate_checks([{"id": "x", "kind": "close", "why": "w", "a": {"run": "a", "observable": "e"},
                            "b": {"run": "b", "observable": "e"}}], ids)
    with raises(X.CheckError, match="bulk"):
        X.validate_checks([{"id": "x", "kind": "agree", "why": "w", "a": {"bulk": ["a"], "observable": "e"},
                            "b": {"run": "b", "observable": "e"}}], ids)


def test_run_all_report():
    with tempfile.TemporaryDirectory() as cd:
        ok = [c for c in CHECKS if c["id"] in ("e0", "szz", "bound", "bulk", "show")]
        _campaign(cd, ok)
        doc = X.run_all(cd)
        assert doc["result"] == "PASS", [(c["id"], c["verdict"]) for c in doc["checks"]]
        md = (Path(cd) / "report" / "crosscheck.md").read_text()
        assert "| e0 | agree |" in md and "Allowance per point" in md and "## Runs" in md
        assert json.loads((Path(cd) / "report" / "crosscheck.json").read_text())["result"] == "PASS"
        assert X.summary_lines(doc)[-1] == "RESULT crosscheck: PASS"
        _campaign(cd, CHECKS)
        doc = X.run_all(cd)
        assert doc["result"] == "FAIL"


def test_runs_table_keeps_the_hash_of_a_describe_commit():
    # tier 1 r2: qmc_suite records its commit as `git describe` (v1.1-14-g02b8d6f); cutting it to 10 characters
    # printed "v1.1-14-g0" and lost the hash
    assert X.short_commit("v1.1-14-g02b8d6f") == "v1.1-14-g02b8d6f"
    assert X.short_commit("2147f15cf48917f6368ec93bc33584901143d101") == "2147f15cf4"
    assert X.short_commit("6b1a45b") == "6b1a45b"
    runs = [{"id": "r", "model": "m", "cluster": None, "codes": ["qmc_suite"], "status": "ran", "wall_s": 1.0,
             "job": "1", "commits": {"qmc_suite": {"commit": "v1.1-14-g02b8d6f", "release_match": "same"}}}]
    md = X.markdown({"campaign": {"name": "c"}}, [], runs, [], "PASS")
    assert "qmc_suite v1.1-14-g02b8d6f (same)" in md


def test_figures_skip_unconverged_points():
    # tier 1 r2: NLCE below ~1 J gave c = -277 +- 860, which set the axis and flattened every other method
    v = [-277.356, -0.170972, 0.0977713, 0.0675313, 0.0]
    e = [860.9, 0.67, 0.024, 0.00086, 0.0]
    assert X.drawable(v, e).tolist() == [False, False, True, True, True]
    assert X.drawable(v, None).tolist() == [True] * 5
    assert X.drawable([float("nan"), 1.0], [0.1, 0.1]).tolist() == [False, True]


def test_report_into_another_folder_leaves_report_alone():
    with tempfile.TemporaryDirectory() as cd:
        _campaign(cd, [c for c in CHECKS if c["id"] in ("e0", "bound")])
        doc = X.run_all(cd, out=Path(cd) / "report-again")
        assert doc["result"] == "PASS" and doc["report_suite"]
        assert (Path(cd) / "report-again" / "crosscheck.md").exists()
        assert not (Path(cd) / "report").exists()


# ---- QMC: S^zz(q) from qmc-gsse's moments ---------------------------------------------------------------------
def test_sf_plan():
    m = load(SQ, {"L": [4, 4], "bc": ["open", "periodic"]}).model
    keep, keys, pat, skipped = qmc.sf_plan(m, [[0.5, 0.5], [0.0, 0.0], [0.25, 0.0], [0.5, 0.0]])
    assert keep == [0, 1] and keys == ["Ms2", "M2"] and set(skipped) == {2, 3}
    assert sorted(set(pat)) == [-1.0, 1.0] and len(pat) == 16
    keep, keys, pat, _ = qmc.sf_plan(m, [[-0.5, 0.5]])                          # the same pattern, either sign
    assert keys == ["Ms2"]


def _gsse_native(n=4):
    rng = np.random.default_rng(2)
    return {"runs": [{"seed": s, "T": [0.01], "mean": {"E": [-0.6 + 1e-4 * rng.normal()],
                                                       "M2": [1e-6 * rng.random()],
                                                       "Ms2": [0.9 + 1e-3 * rng.normal()]},
                      "error": {}, "flags": [], "build": "b", "gauge": []} for s in range(1, n + 1)]}


def test_read_gsse_ground_sf():
    t = tasks.make("ground_state", observables=["energy", "structure_factor"],
                   wavevectors=[[0.5, 0.5], [0.0, 0.0], [0.25, 0.0]])
    pt = qmc.read_gsse_ground(_gsse_native(), t, {"T": 0.01}, 16, sf=([0, 1], ["Ms2", "M2"]))
    o = {x.key: x for x in pt.observables}
    sf = o["structure_factor[zz]"]
    assert sf.value.shape == (2,) and abs(sf.value[0] - 0.9) < 5e-3 and sf.samples.shape == (4, 2)
    assert np.allclose(sf.axes["q"], [[0.5, 0.5], [0.0, 0.0]])
    assert any("structure_factor at wavevectors [2]" in x for x in pt.convergence["not_given"])
    model = {"hash": "ab" * 32, "spin_model_version": "1.0.0", "spin_model_commit": "x", "name": "c", "N": 16,
             "S": [0.5] * 16, "cluster": None, "file": "c.json"}
    run = {"method": "QMC", "code": "qmc_suite", "code_version": "0", "code_commit": "0", "environment": {}}
    assert R.Result(model=model, run=run, points=[pt]).problems() == []


def _answer(ref):
    tk = {t: sup.cannot("no") for t in TASK_NAMES}
    tk["ground_state"] = sup.can("gfmc", engines={"gfmc": {"can": True, "reason": "sign-free"},
                                                  "qmc-gsse": {"can": True, "reason": "claims"},
                                                  "qmc-sse": {"can": False, "reason": "not this model"}})
    return sup.read(sup.make(code="qmc_suite", version="1.1.0", commit="x", model_hash=ref.hash,
                             spin_model_version="1.0.0", tasks=tk))


def test_qmc_ground_engine_and_pattern():
    ref = load(SQ, {"L": [4, 4], "bc": ["open", "periodic"]})
    ad = qmc.QmcAdapter()
    seen = {}

    def fake_call(req, task, profile, request, folder, timeout_s=None):
        seen.update(request=request, folder=folder)
        return _gsse_native()
    ad.call_runner = fake_call
    t = tasks.make("ground_state", observables=["energy", "structure_factor"], wavevectors=[[0.5, 0.5], [0, 0]])
    with tempfile.TemporaryDirectory() as tmp:
        req = RunRequest(ref=ref, answer=_answer(ref), workdir=Path(tmp),
                         options={"ground_engine": "qmc-gsse", "gs_T": 0.01, "seeds": 4})
        pt = ad.run_task(req, t, None)
        r = seen["request"]
        assert r["mode"] == "gsse" and r["T"] == [0.01] and r["pattern"].startswith("file:")
        pat = [float(x) for x in Path(r["pattern"][5:]).read_text().split()]
        X_ = np.array([[x, y] for x in range(4) for y in range(4)])                 # site order: column by column
        stag = np.where((X_.sum(axis=1) % 2) == 0, 1.0, -1.0)
        assert len(pat) == 16 and (np.allclose(pat, stag) or np.allclose(pat, -stag))
        assert "ground_engine=qmc-gsse" in pt.approximation
        assert {x.key for x in pt.observables} == {"energy_per_site", "structure_factor[zz]"}
        req = RunRequest(ref=ref, answer=_answer(ref), workdir=Path(tmp), options={"ground_engine": "qmc-sse"})
        with raises(NotRun, match="ground_engine=qmc-sse"):
            ad.run_task(req, t, None)
        t2 = tasks.make("ground_state", observables=["energy", "structure_factor"], wavevectors=[[0.5, 0.5]],
                        sector={"Sz": 0})
        req = RunRequest(ref=ref, answer=_answer(ref), workdir=Path(tmp), options={"ground_engine": "qmc-gsse"})
        with raises(NotRun, match="without a sector"):
            ad.run_task(req, t2, None)
