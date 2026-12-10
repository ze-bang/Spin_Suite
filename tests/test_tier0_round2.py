"""Regression tests for what the first stage-U2 tier-0 run found: a tier-0 case whose model cannot
be loaded stopped the judging of every later case; spin_model's ed.sector_dim failed for a spin-2 chain; NLCE was
compared with the reference ED of periodic clusters too small to stand for the infinite lattice at high T; DMRG
thermodynamics and quenches were compared without the method's own error estimate; two-site TDVP was run on a quench
from a product state on a ring; excited states were read after a fixed number of sweeps. Also: dmrg_suite's native
support/1 answer, and support/1 answers with model_hash null."""
import importlib.util
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np

import spin_model
from spin_suite import compare as C
from spin_suite import geometry
from spin_suite import result as R
from spin_suite import runs, support, tasks
from spin_suite.adapters import AdapterError, dmrg
from spin_suite.adapters.base import Adapter, RunRequest
from spin_suite.model import load
from spin_suite.tasks import TASK_NAMES

from _util import raises

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "validation" / "models"


# ---- the reference: spin_model's sector count for large S ------------------------------------------------------------
def test_sector_dim_for_spin_two():
    from spin_suite import reference  # noqa: F401 - installs the workaround
    from spin_model import ed
    m = spin_model.load({"format": "spin_model/1", "name": "s2", "N": 3, "S": 2,
                         "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"exchange": 1.0, "sites": [1, 2]}]})
    for twoSz in range(-12, 14, 2):
        brute = sum(1 for ms in itertools.product(range(-2, 3), repeat=3) if 2 * sum(ms) == twoSz)
        assert ed.sector_dim(m, twoSz) == brute, twoSz
    assert np.isfinite(ed.ground_energy(m)["E0"])


# ---- NLCE's window: how many terms it takes to wrap around the cluster ------------------------------------------------
def test_winding_bound():
    ex = spin_model.examples.path
    assert geometry.winding_bound(ex("xxz_chain"), {"L": [12], "bc": "periodic"})[0] == 12
    assert geometry.winding_bound(ex("square_j1j2"), {"L": [3, 4], "bc": "periodic"})[0] == 3
    assert geometry.winding_bound(ex("kagome_heisenberg"), {"L": [2, 2], "bc": "periodic"})[0] == 4
    k, _ = geometry.winding_bound(ex("honeycomb_khg"), {"L": [2, 3], "bc": "periodic"})
    assert 2 <= k < C.NLCE_MIN_WINDING
    k, why = geometry.winding_bound(ex("pyrochlore_xxz_local"), {"L": [2, 1, 1], "bc": "open"})
    assert k is None and "not periodic" in why
    k, why = geometry.winding_bound(MODELS / "dimer_field.json", None)
    assert k is None and "no lattice" in why


# ---- a truncated estimator with the change from its partner run -------------------------------------------------------
DIMER = {"format": "spin_model/1", "name": "dimer", "N": 2, "S": 0.5,
         "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"c": -0.2, "ops": [["Sz", 0]]},
                   {"c": -0.2, "ops": [["Sz", 1]]}]}
E0 = -0.375


class Truncated(Adapter):
    code = "fake"
    method = "FAKE"

    def __init__(self, e, err):
        self.e, self.err = e, err

    def support(self, ref, profile):
        tk = {t: support.cannot("fake does only ground states") for t in TASK_NAMES}
        tk["ground_state"] = support.can("fake-engine")
        return support.make(code="fake", version="0", commit="0", model_hash=ref.hash, spin_model_version="1.0.0",
                            tasks=tk)

    def run_task(self, req, task, profile):
        o = R.Observable("energy_per_site", self.e, {"kind": "truncated", "control": {"chi": 8}}, error=self.err)
        return R.Point(task=task.to_dict(), observables=[o], validation=R.unvalidated("fake"))


def test_truncated_error_sets_the_tolerance():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "dimer.json"
        p.write_text(json.dumps(DIMER))
        verdicts = []
        for k, (e, err) in enumerate([(E0 + 1e-6, None), (E0 + 1e-6, 1e-6), (E0 + 1e-6, 1e-7)]):
            rep = runs.run(p, [tasks.make("ground_state", observables=["energy"])], Path(tmp) / str(k),
                           adapters=[Truncated(e, err)], reference=True, stem="dimer", log=lambda s: None)
            cmp = C.compare([rep["codes"]["fake"]["file"], rep["reference"]["file"]])
            row = [r for r in cmp.rows if r.observable == "energy_per_site"][0]
            verdicts.append(row.verdict)
        assert verdicts == ["DISAGREE", "agree", "DISAGREE"], verdicts


# ---- dmrg_suite: native answer, readers, quench engine ----------------------------------------------------------------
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


def native_answer(h, quench_engines):
    def task(can, engine, engines=None):
        t = support.can(engine, engines=engines) if can else support.cannot("no", engines=engines)
        return t
    tk = {t: task(False, None) for t in TASK_NAMES}
    tk["ground_state"] = task(True, "tenpy/U1:Sz")
    tk["thermodynamics"] = task(True, "tenpy/purification")
    first = next(e for e, v in quench_engines.items() if v["can"])
    tk["quench"] = task(True, first, quench_engines)
    return support.make(code="dmrg_suite", version="1.1.0", commit="2147f15", model_hash=h, spin_model_version="1.0.0",
                        tasks=tk, answered_by="native")


class Probed(dmrg.DmrgAdapter):
    def __init__(self, doc, native_run=None):
        self.doc, self.native_run, self.requests = doc, native_run, []

    def call_probe(self, ref, profile):
        return self.doc

    def call_runner(self, req, task, profile, request, folder, timeout_s=None):
        self.requests.append(request)
        return self.native_run


def test_dmrg_native_answer_passed_on():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "dimer.json"
        p.write_text(json.dumps(DIMER))
        ref = load(p)
        doc = native_answer(ref.hash, {"tenpy/tdvp": {"can": True, "reason": ""}})
        assert Probed(doc).support(ref, None) is doc
        with raises(AdapterError, "no support/1 answer"):
            Probed({"probe": "dmrg_support/1"}).support(ref, None)


def test_dmrg_quench_prefers_tebd_and_reads_the_partner():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "dimer.json"
        p.write_text(json.dumps(DIMER))
        ref = load(p)
        eng = {"tenpy/tdvp": {"can": True, "reason": ""}, "tenpy/tebd": {"can": True, "reason": ""}}
        ans = support.read(native_answer(ref.hash, eng))
        nat = {"t": [0.0, 0.5], "Sz_t": [[0.5, -0.5], [0.3, -0.3]], "Sz_t_partner": [[0.5, -0.5], [0.3 + 2e-6, -0.3]],
               "partner_config": {"method": "tebd", "chi": 512, "dt": 0.025, "order": 4}}
        ad = Probed(None, nat)
        q = tasks.make("quench", times=[0.0, 0.5], site=0)
        pt = ad.run_task(RunRequest(ref=ref, answer=ans, workdir=Path(tmp) / "w"), q, None)
        assert ad.requests[0]["method"] == "tebd" and ad.requests[0]["partner"] is True
        assert pt.engine == "tenpy/tebd" and _valid(pt, N=2) == []
        o = {x.name: x for x in pt.observables}
        assert abs(o["local_expectation"].error[1, 0] - 2e-6) < 1e-12
        assert abs(o["two_time_correlator"].error[1, 0, 0] - 1e-6) < 1e-12      # |m_0| = 1/2
        eng = {"tenpy/tdvp": {"can": True, "reason": ""}, "tenpy/tebd": {"can": False, "reason": "3-site terms"}}
        ad = Probed(None, nat)
        ad.run_task(RunRequest(ref=ref, answer=support.read(native_answer(ref.hash, eng)), workdir=Path(tmp) / "v"),
                    q, None)
        assert ad.requests[0]["method"] == "tdvp"


def test_dmrg_thermo_partner_and_spectrum_convergence():
    N = 4
    th = tasks.make("thermodynamics", temperatures=[0.5, 1.0])
    main = {"beta": [1.0, 2.0], "energy": [-1.0, -1.5], "entropy": [2.0, 1.0], "logZ": [3.0, 4.0],
            "heat_capacity": [0.4, 0.8], "Sz": [[0.0] * N, [0.0] * N]}
    part = dict(main, energy=[-1.0, -1.5 + 4e-4])
    pt = dmrg.read_thermo({"N": N, **main, "partner": part}, th, {"chi": 64, "partner": {"chi": 32}})
    o = {x.key: x for x in pt.observables}
    assert np.allclose(o["energy_per_site"].error, [1e-4, 0.0]) and np.allclose(o["entropy"].error, 0.0)
    assert _valid(pt) == [] and "partner at chi 32" in pt.validation["why_not"]
    sp = tasks.make("spectrum", levels=2, sectors=[{"Sz": 0}])
    rows = [{"twoSz": 0, "energies": [-2.0, -1.0], "converged": True, "final_sweeps": 12, "rounds": 2}]
    assert dmrg.read_spectrum({"sectors": rows}, sp, 64).validation["status"] == "validated"
    rows[0]["converged"] = False
    assert dmrg.read_spectrum({"sectors": rows}, sp, 64).validation["status"] == "unvalidated"


# ---- support/1: model_hash null ---------------------------------------------------------------------------------------
def test_support_null_hash_only_when_every_task_is_refused():
    tk = {t: support.cannot("the file could not be read: ModelError ...") for t in TASK_NAMES}
    a = support.read(support.make(code="x", version="0", commit="0", model_hash=None, spin_model_version="1.0.0",
                                  tasks=tk))
    assert a.model_hash is None
    tk["thermodynamics"] = support.can("nlce:site")
    with raises(support.SupportError, "could not read the file"):
        support.make(code="x", version="0", commit="0", model_hash=None, spin_model_version="1.0.0", tasks=tk)


# ---- tier 0: options per case -----------------------------------------------------------------------------------------
def test_tier0_options_merge():
    spec = importlib.util.spec_from_file_location("tier0", HERE.parent / "validation" / "tier0" / "tier0.py")
    t0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0)
    got = t0.options_for({"options": {"dmrg_suite": {"evo_chi": 128}, "qmc_suite": {"sweeps": 5}}},
                         {"options": {"_doc": "x", "qmc_suite": {"seeds": 16, "sweeps": 100000}}})
    assert got == {"qmc_suite": {"seeds": 16, "sweeps": 5}, "dmrg_suite": {"evo_chi": 128}}
    cases = json.loads((HERE.parent / "validation" / "tier0" / "cases.json").read_text())["cases"]
    for c in cases:
        if c.get("cluster"):
            load(t0.model_path(c), c["cluster"])          # every tier-0 cluster loads (no aliasing)
