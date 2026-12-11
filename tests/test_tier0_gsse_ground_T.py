"""Regression tests: tier 0's low-temperature QMC ground state of the critical Ising ring, and known issues of codes
that tier 0 did not run.

1. Without a GFMC engine (QMC_Spin as released), qmc_suite's ground state is qmc-gsse at the temperature gs_T
   (adapter default 0.02 J). On tfim_chain (12-site ring at the critical field h = J/2) the lowest level of the other
   Z2 sector lies only 0.0328 J above the ground state (free fermions), so at 0.02 J it holds 16% of the weight and
   the thermal energy per site is 4.4e-4 above E0/N: six standard errors of tier 0's 16 seeds of 1e5 sweeps, and
   tier 0 reported DISAGREE. The case now sets its own gs_T; these tests check by exact diagonalization that the bias
   there is negligible, and that the adapter asks qmc-gsse for that temperature.
2. ``tier0.py --codes X`` reported KNOWN-ISSUE-GONE ("this run gave not reported") for known_issues.json entries of
   codes not in X, which failed tier 0 by itself. Such entries are no longer judged."""
import importlib.util
import json
import math
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIER0 = HERE.parent / "validation" / "tier0"
_W = {}


def _tier0():
    spec = importlib.util.spec_from_file_location("tier0", TIER0 / "tier0.py")
    t0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0)
    return t0


def _case(name):
    t0 = _tier0()
    spec = json.loads((TIER0 / "cases.json").read_text())
    return t0, spec, next(c for c in spec["cases"] if t0.case_name(c) == name)


def _tfim():
    """(tier0 module, spec, case, model, full spectrum) of tier 0's tfim_chain case (spectrum kept between tests)."""
    from spin_model import ed
    from spin_suite import model as mdl
    t0, spec, c = _case("tfim_chain")
    m = mdl.load(t0.model_path(c), c["cluster"]).model
    if "w" not in _W:
        H, _ = ed.hamiltonian(m, None)
        _W["w"] = np.linalg.eigvalsh(H.toarray())
    return t0, spec, c, m, _W["w"]


def _bias(w, T, N):
    """Thermal energy per site at temperature T minus the ground-state energy per site (full spectrum w)."""
    x = np.exp(-(w - w[0]) / T)
    return float(x @ (w - w[0]) / x.sum()) / N


def _gs_T(t0, spec, c):
    from spin_suite.adapters import qmc
    return {**qmc.DEFAULTS, **t0.options_for(c, spec["params"]).get("qmc_suite", {})}["gs_T"]


# ---- 1. the temperature of the qmc-gsse ground state on the critical Ising ring ------------------------------------
def test_tfim_chain_levels_are_free_fermions():
    _, _, c, m, w = _tfim()
    assert m.N == 12 and c["cluster"] == {"L": [12], "bc": "periodic"}
    x = math.pi / 24                                         # pi / (2L)
    assert abs(w[0] + 1 / (2 * math.sin(x))) < 1e-9, w[0]    # E0 = -1 / (2 sin(pi/24)) = -3.83065
    assert abs(w[1] + 1 / (2 * math.tan(x))) < 1e-9, w[1]    # the other Z2 sector: -cot(pi/24) / 2 = -3.79788
    assert abs((w[1] - w[0]) - 0.0328) < 1e-4
    assert w[2] - w[0] > 0.26                                # every other level at least 0.26 J up


def test_tfim_chain_gs_T_converged():
    from spin_suite.adapters import qmc
    t0, spec, c, m, w = _tfim()
    # the adapter's default reproduces the disagreement: 16% weight on the second level, 4.4e-4 per site
    b0 = _bias(w, qmc.DEFAULTS["gs_T"], m.N)
    assert 4.3e-4 < b0 < 4.6e-4, b0
    # the case's own gs_T: well below tier 0's statistical error (~8e-5 per site for 16 seeds of 1e5 sweeps)
    T = _gs_T(t0, spec, c)
    assert T < qmc.DEFAULTS["gs_T"]
    assert _bias(w, T, m.N) < 1e-5, (T, _bias(w, T, m.N))


def _native(n_seeds=4):
    rng = np.random.default_rng(1)
    return {"runs": [{"seed": s, "T": [0.005], "mean": {"E": [-0.3192 + 1e-5 * rng.normal()],
                                                        "M2": [1.9 + 1e-3 * rng.normal()],
                                                        "Ms2": [0.1 + 1e-3 * rng.normal()]},
                      "error": {}, "flags": [], "build": "b", "gauge": []} for s in range(1, n_seeds + 1)]}


def test_adapter_runs_tfim_chain_at_the_case_gs_T():
    """Tier 0's tfim_chain ground-state task, with tier 0's options for the case and a qmc_suite answer without GFMC
    (as QMC_Spin is released): the adapter asks qmc-gsse for one temperature, the case's gs_T."""
    from spin_suite import support as sup
    from spin_suite.adapters import qmc
    from spin_suite.adapters.base import RunRequest
    from spin_suite.model import load
    from spin_suite.tasks import TASK_NAMES
    t0, spec, c = _case("tfim_chain")
    ref = load(t0.model_path(c), c["cluster"])
    task = next(t for t in t0.build_tasks(c, spec["params"]) if t.name == "ground_state")
    assert task.sector is None                               # total S^z is not conserved: the whole ensemble
    tk = {t: sup.cannot("no") for t in TASK_NAMES}
    tk["ground_state"] = sup.can("qmc-gsse", approximation=qmc.LOW_T,
                                 engines={"qmc-gsse": {"can": True, "reason": "claims"},
                                          "qmc-sse": {"can": True, "reason": "claims"}})
    answer = sup.read(sup.make(code="qmc_suite", version="1.2.0", commit="x", model_hash=ref.hash,
                               spin_model_version="1.0.0", tasks=tk))
    seen = {}
    ad = qmc.QmcAdapter()

    def fake_call(req, task_, profile, request, folder, timeout_s=None):
        seen.update(request=request)
        return _native(len(request["seeds"]))
    ad.call_runner = fake_call
    opts = t0.options_for(c, spec["params"])["qmc_suite"]
    with tempfile.TemporaryDirectory() as tmp:
        pt = ad.run_task(RunRequest(ref=ref, answer=answer, workdir=Path(tmp), options=opts), task, None)
    r = seen["request"]
    assert r["mode"] == "gsse" and r["T"] == [0.005] and r["sectors"] is None, r
    assert len(r["seeds"]) == 16 and r["sweeps"] == 100000
    assert pt.parameters["T"] == 0.005 and "T = 0.005" in pt.validation["why_not"]


# ---- 2. known issues of codes tier 0 did not run -------------------------------------------------------------------
def test_known_issue_of_a_code_not_run_is_not_judged():
    t0 = _tier0()
    known = t0.load_known()
    final = [("qmc_suite", "ground_state", "AGREE", "1 observables agree")]
    for case in {k["case"] for k in known}:
        codes = sorted({k["code"] for k in known if k["case"] == case})
        others = [x for x in t0.CODES if x not in codes]
        assert t0.gone_verdicts(known, case, final, others) == [], case
        # run and no longer failing: still reported as gone (and with codes=None, every entry is judged)
        gone = t0.gone_verdicts(known, case, final, t0.CODES)
        assert gone and all(g[2] == "KNOWN-ISSUE-GONE" and g[0] in codes for g in gone), gone
        assert gone == t0.gone_verdicts(known, case, final)


def test_judge_with_codes_subset_reports_no_gone_rows():
    t0 = _tier0()
    known = t0.load_known()
    spec = json.loads((TIER0 / "cases.json").read_text())
    cases = {t0.case_name(c): c for c in spec["cases"]}
    case = cases["dimer_field"]
    assert any(k["case"] == "dimer_field" and k["code"] == "dmrg_suite" for k in known)
    with tempfile.TemporaryDirectory() as d:
        sub, _, _ = t0.judge(case, [], ["qmc_suite"], Path(d), known)
        full, _, _ = t0.judge(case, [], t0.CODES, Path(d), known)
    assert not any(st == "KNOWN-ISSUE-GONE" for _, _, st, _ in sub), sub
    assert any(w == "dmrg_suite" and st == "KNOWN-ISSUE-GONE" for w, _, st, _ in full), full
