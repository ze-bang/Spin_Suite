"""The comparison (spin_suite.compare), the run orchestration (spin_suite.runs) with a stand-in adapter, and the
DMRG and QMC adapters' readers on records shaped exactly as their runners write them (adapters/runners/)."""
import json
import tempfile
from pathlib import Path

import numpy as np

import spin_model
from spin_suite import compare as C
from spin_suite import result as R
from spin_suite import runs, support, tasks
from spin_suite.adapters import dmrg, qmc
from spin_suite.adapters.base import Adapter, NotRun
from spin_suite.model import load
from spin_suite.tasks import TASK_NAMES

DIMER = {"format": "spin_model/1", "name": "dimer", "N": 2, "S": 0.5,
         "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"c": -0.2, "ops": [["Sz", 0]]},
                   {"c": -0.2, "ops": [["Sz", 1]]}]}
E0 = -0.375


def test_hotelling():
    rng = np.random.default_rng(1)
    X = rng.normal([1.0, 2.0], [0.01, 0.02], size=(16, 2))
    ok = C.hotelling(X, [1.0, 2.0])
    assert ok["p"] > 1e-4 and ok["k"] == 2
    bad = C.hotelling(X, [1.05, 2.0])
    assert bad["p"] < 1e-6
    const = C.hotelling(np.c_[X, np.zeros(16)], [1.0, 2.0, 0.0])
    assert const["k"] == 2


def test_hotelling_zero_spread_column_within_exact_tolerance():
    """A column where every seed gave the same value (QMC's S^zz(q = 0) = 0 in a singlet) is compared as an exact
    value within atol: the reference's rounding (~1e-16) must not make |z| infinite (the worked example's QMC
    S^zz row was DISAGREE with "max |z| = inf" for exactly this), while a real difference still fails."""
    rng = np.random.default_rng(2)
    X = np.c_[rng.normal(1.0, 0.01, 16), np.zeros(16)]
    strict = C.hotelling(X, [1.0, 3e-16])                       # atol = 0: bit-exact, as before
    assert np.isinf(strict["z"][1])
    ok = C.hotelling(X, [1.0, 3e-16], atol=1e-6)
    assert ok["z"][1] == 0.0 and ok["k"] == 1 and ok["flat"] == 1 and ok["flat_ok"] and ok["p"] > 1e-4
    bad = C.hotelling(X, [1.0, 1e-3], atol=1e-6)
    assert np.isinf(bad["z"][1]) and not bad["flat_ok"]
    only = C.hotelling(np.zeros((16, 1)), [3e-16], atol=1e-6)  # no column with spread
    assert only["k"] == 0 and only["p"] == 1.0
    assert C.hotelling(np.zeros((16, 1)), [1e-3], atol=1e-6)["p"] == 0.0


class Fake(Adapter):
    """A stand-in code: answers "can" for the ground state (with a chosen energy) and "cannot" otherwise."""
    code = "fake"
    method = "FAKE"

    def __init__(self, e, kind="variational_upper_bound", samples=None, err=None):
        self.e, self.kind, self.samples, self.err = e, kind, samples, err

    def support(self, ref, profile):
        tk = {t: support.cannot("fake does only ground states") for t in TASK_NAMES}
        tk["ground_state"] = support.can("fake-engine")
        tk["thermodynamics"] = support.can("fake-thermo")
        return support.make(code="fake", version="0", commit="0", model_hash=ref.hash, spin_model_version="1.0.0",
                            tasks=tk)

    def run_task(self, req, task, profile):
        if task.name == "thermodynamics":
            raise NotRun("not wired")
        o = R.Observable("energy_per_site", self.e, {"kind": self.kind}, samples=self.samples, error=self.err)
        return R.Point(task=task.to_dict(), observables=[o], validation=R.unvalidated("fake"))


def _run(tmp, ad, name):
    p = Path(tmp) / "dimer.json"
    p.write_text(json.dumps(DIMER))
    ts = [tasks.make("ground_state", observables=["energy"]), tasks.make("thermodynamics", temperatures=[1.0]),
          tasks.make("quench", times=[0.0, 1.0])]
    return runs.run(p, ts, Path(tmp) / name, adapters=[ad], reference=True, stem="dimer", log=lambda s: None)


def test_runs_and_compare_agree_and_disagree():
    with tempfile.TemporaryDirectory() as tmp:
        rep = _run(tmp, Fake(E0 + 1e-12), "a")
        fk = rep["codes"]["fake"]
        assert fk["ran"] == ["ground_state"] and fk["not_run"][0]["task"] == "thermodynamics"
        assert [x["task"] for x in fk["refused"]] == ["quench"] and fk["refused"][0]["reasons"]
        res = R.read(fk["file"])
        assert res.run["refused"][0]["task"] == "quench" and res.points[0].engine == "fake-engine"
        cmp = C.compare([fk["file"], rep["reference"]["file"]])
        row = [r for r in cmp.rows if r.observable == "energy_per_site"][0]
        assert row.verdict == "agree", row
        rep = _run(tmp, Fake(E0 + 1e-6), "b")
        cmp = C.compare([rep["codes"]["fake"]["file"], rep["reference"]["file"]])
        assert [r.verdict for r in cmp.rows if r.observable == "energy_per_site"] == ["DISAGREE"]
        rep = _run(tmp, Fake(E0 - 1e-6), "c")               # below a variational bound: never "agree"
        cmp = C.compare([rep["codes"]["fake"]["file"], rep["reference"]["file"]])
        assert [r.verdict for r in cmp.rows if r.observable == "energy_per_site"] == ["DISAGREE"]
        rng = np.random.default_rng(3)
        s = E0 + rng.normal(0, 1e-3, 8)
        rep = _run(tmp, Fake(float(s.mean()), "statistical", samples=s, err=float(s.std(ddof=1) / np.sqrt(8))), "d")
        cmp = C.compare([rep["codes"]["fake"]["file"], rep["reference"]["file"]])
        row = [r for r in cmp.rows if r.observable == "energy_per_site"][0]
        assert row.verdict == "agree" and "Hotelling" in row.detail
        out = cmp.write(Path(tmp) / "cmp")
        assert Path(out["csv"]).exists() and Path(out["json"]).exists()


CHAIN4 = {"format": "spin_model/1", "name": "chain4",
          "lattice": {"vectors": [[1.0]], "basis": [{"pos": [0.0], "S": 0.5}]},
          "cluster": {"L": [4], "bc": "periodic"}, "bonds": {"nn": {"shell": 1}},
          "terms": [{"on": "nn", "exchange": 1.0}]}
QS = [[0.5], [0.0]]                                             # the Neel wavevector and q = 0 (units of 2 pi)


class FakeSF(Fake):
    """A stand-in QMC: S^zz(q) per seed, given column by column (a column of one constant has no spread)."""
    def __init__(self, S):
        super().__init__(-0.5, "statistical")
        self.S = np.asarray(S, dtype=float)

    def run_task(self, req, task, profile):
        if task.name != "ground_state":
            raise NotRun("not wired")
        S = self.S
        return R.Point(task=task.to_dict(), validation=R.unvalidated("fake"), observables=[
            R.Observable("structure_factor", S.mean(axis=0), {"kind": "statistical"}, component="zz",
                         axes={"q": np.asarray(task.wavevectors, dtype=float)}, samples=S,
                         error=S.std(axis=0, ddof=1) / np.sqrt(S.shape[0]))])


def _sf_compare(tmp, name, S):
    p = Path(tmp) / "chain4.json"
    p.write_text(json.dumps(CHAIN4))
    t = tasks.make("ground_state", observables=["structure_factor"], wavevectors=QS)
    rep = runs.run(p, [t], Path(tmp) / name, adapters=[FakeSF(S)], reference=True, stem="chain4",
                   log=lambda s: None)
    cmp = C.compare([rep["codes"]["fake"]["file"], rep["reference"]["file"]])
    return [r for r in cmp.rows if r.observable == "structure_factor[zz]"][0], rep["reference"]["file"]


def test_compare_qmc_structure_factor_with_a_zero_spread_point():
    """Regression (stage U4 acceptance, worked example): QMC's S^zz(q = 0) is the same in every seed in a singlet
    ground state; compare must judge that point as an exact value (within the structure-factor tolerance 1e-6),
    together with a Hotelling test over the points that have spread."""
    with tempfile.TemporaryDirectory() as tmp:
        _, ref_file = _sf_compare(tmp, "probe", np.random.default_rng(0).normal(1.0, 0.1, (16, 2)))
        ex = [o for o in R.read(ref_file).points[0].observables if o.key == "structure_factor[zz]"][0]
        e = np.asarray(ex.value, dtype=float)
        assert abs(e[1]) < 1e-12                                # S^zz(0) of the singlet: 0 up to rounding
        rng = np.random.default_rng(5)
        neel = e[0] + rng.normal(0, 1e-3, 16)
        row, _ = _sf_compare(tmp, "a", np.c_[neel, np.full(16, e[1] + 1e-12)])   # off by rounding only
        assert row.verdict == "agree", row
        assert "1 without spread" in row.detail and "equal" in row.detail
        row, _ = _sf_compare(tmp, "b", np.c_[neel, np.full(16, e[1] + 1e-3)])    # a real difference
        assert row.verdict == "DISAGREE" and "DIFFERENT" in row.detail, row


def test_compare_with_only_the_reference_has_no_rows_and_no_figure():
    """The worked example without any code (the CI workflow): the reference ED's file alone gives an empty table
    and no figure; CI checks the table and the reference files, not a figure."""
    with tempfile.TemporaryDirectory() as tmp:
        _, ref_file = _sf_compare(tmp, "r", np.random.default_rng(0).normal(1.0, 0.1, (16, 2)))
        cmp = C.compare([ref_file])
        out = cmp.write(Path(tmp) / "cmp")
        assert cmp.rows == [] and Path(out["csv"]).exists() and Path(out["json"]).exists() and "png" not in out


# ---- DMRG and QMC readers -----------------------------------------------------------------------------------------
def chain_model(L=4):
    doc = {"format": "spin_model/1", "name": "c", "lattice": {"vectors": [[1.0]], "basis": [{"pos": [0.0], "S": 0.5}]},
           "cluster": {"L": [L], "bc": "periodic"}, "bonds": {"nn": {"shell": 1}},
           "terms": [{"on": "nn", "exchange": 1.0}]}
    return spin_model.load(doc)


def _valid(pt, N=4):
    model = {"hash": "ab" * 32, "spin_model_version": "1.0.0", "spin_model_commit": "x", "name": "c", "N": N,
             "S": [0.5] * N, "cluster": None, "file": "c.json"}
    run = {"method": "X", "code": "x", "code_version": "0", "code_commit": "0", "environment": {}}
    return R.Result(model=model, run=run, suite={"version": "0", "commit": "x"}, points=[pt]).problems()


def test_dmrg_readers():
    m = chain_model()
    N = 4
    sw = [{"sweep": 1, "energy": -2.0, "max_discarded_weight": 0.0}, {"sweep": 2, "energy": -2.0,
                                                                        "max_discarded_weight": 0.0}]
    zz = np.eye(N) * 0.25
    pm = {"re": (np.eye(N) * 0.5).tolist(), "im": np.zeros((N, N)).tolist()}
    nat = {"N": N, "energy": -2.0, "sweeps": sw, "Sz": [0.0] * N, "SzSz": zz.tolist(), "SpSm": pm, "SmSp": pm,
           "levels": [-2.0, -1.0]}
    t = tasks.make("ground_state", observables=["energy", "gap", "correlations", "structure_factor",
                                                "order_parameters"], wavevectors=[[0.0], [0.5]], sector={"Sz": 0})
    pt = dmrg.read_ground_state(nat, t, m, 64)
    assert _valid(pt) == [] and pt.validation["status"] == "validated"
    o = {x.key: x for x in pt.observables}
    assert o["energy_per_site"].value == -0.5 and o["gap"].value == 1.0
    assert np.allclose(np.diag(o["spin_correlation[total]"].value), 0.75)
    th = tasks.make("thermodynamics", temperatures=[0.5, 1.0])
    nat = {"N": N, "beta": [1.0, 2.0], "energy": [-1.0, -1.5], "entropy": [2.0, 1.0], "logZ": [3.0, 4.0],
           "heat_capacity": [0.4, 0.8], "Sz": [[0.0] * N, [0.0] * N]}
    pt = dmrg.read_thermo(nat, th, {"chi": 64})
    o = {x.key: x for x in pt.observables}
    assert np.allclose(o["energy_per_site"].value, [-1.5 / 4, -1.0 / 4])        # T = 0.5 is beta = 2
    assert np.allclose(o["free_energy"].value, [-4.0 / (2 * 4), -3.0 / (1 * 4)])
    assert _valid(pt) == []
    q = tasks.make("quench", times=[0.0, 0.1], site=0)
    nat = {"t": [0.0, 0.1], "Sz_t": [[0.5, -0.5, 0.5, -0.5], [0.4, -0.4, 0.4, -0.4]]}
    pt = dmrg.read_quench(nat, q, m, {"chi": 64}, np.array([0.5, -0.5, 0.5, -0.5]))
    C2 = {x.name: x for x in pt.observables}["two_time_correlator"].value
    assert C2.shape == (2, 4, 1) and abs(C2[1, 0, 0] - 0.2) < 1e-15 and _valid(pt) == []


def test_qmc_readers():
    N = 4
    T = [0.5, 1.0]
    sectors = {0: ([-0.45, -0.4], [0.9, 0.8]), 1: ([-0.2, -0.1], [0.1, 0.2])}   # qmc-gsse's E<k>, P<k> columns
    cols = {**{f"E{k}": e for k, (e, _) in sectors.items()}, **{f"P{k}": p for k, (_, p) in sectors.items()}}
    runs_ = [{"seed": s, "T": T, "mean": {"E": [-0.4 + 0.001 * s, -0.3], "C": [0.2, 0.3], "chiz": [0.1, 0.2],
                                          "M": [0.0, 0.001 * s], **cols},
              "error": {}, "flags": ["", ""]} for s in range(1, 5)]
    pt = qmc.read_gsse_thermo({"runs": runs_}, tasks.make("thermodynamics", temperatures=T), {"sweeps": 1})
    o = {x.key: x for x in pt.observables}
    assert o["energy_per_site"].samples.shape == (4, 2) and _valid(pt) == []
    sp = tasks.make("spectrum", levels=2, sectors=[{"Sz": 0}, {"Sz": 1}])
    pt = qmc.read_gsse_spectrum({"runs": [dict(r, T=[0.25]) for r in runs_]}, sp, {"T": 0.25}, N)
    E = pt.observables[0].value
    assert abs(E[0, 0] - (-0.45 * N)) < 1e-12 and np.isnan(E[0, 1]) and _valid(pt) == []
    gs = tasks.make("ground_state", sector={"Sz": 0})
    pt = qmc.read_gsse_ground({"runs": runs_}, gs, {"T": 0.02}, N)
    assert abs(pt.observables[0].value - (-0.45)) < 1e-12 and _valid(pt) == []
    g = {"gfmc": {"E": [{"L": 0, "E": -1.9, "err": 0.01}, {"L": 80, "E": -2.0, "err": 0.02}], "flags": []}}
    pt = qmc.read_gfmc(g, gs, {"walkers": 1}, N, None)
    assert pt.observables[0].value == -0.5 and pt.observables[0].estimator["kind"] == "statistical"
    assert _valid(pt) == []
    assert qmc._sector_key(0.5) == "0.5" and qmc._sector_key(-1.0) == "-1"
