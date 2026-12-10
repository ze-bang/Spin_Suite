"""The Classical_MCMC_Spin adapter's pure parts, on outputs shaped exactly as spin_solver (commit 4cad0a0) writes them:
support_query.cpp (--support), system_factory.cpp (run_info.txt, trial_summary.txt), runners_lattice.cpp
(final_energy.txt, spin files), parallel_tempering.h write_pt_summary_text (pt_summary.txt, setprecision(10)) and
structure_factor.h / lattice_md.cpp (dssf.h5). The real runs are checked by validation/tier0."""
import json
import tempfile
from pathlib import Path

import numpy as np
import spin_model

from _util import raises

from spin_suite import geometry as geo
from spin_suite import profile as prof
from spin_suite import result as R
from spin_suite import support as sup
from spin_suite import tasks
from spin_suite.adapters import classical as C
from spin_suite.adapters.base import AdapterError, NotRun, RunRequest
from spin_suite.model import ModelRef

H = "ab" * 32
MODEL = {"hash": H, "spin_model_version": "1.0.0", "spin_model_commit": "x", "name": "m", "N": 4, "S": [0.5] * 4,
         "cluster": None, "file": "m.json"}
RUN = {"method": "classical Monte Carlo", "code": "Classical_MCMC_Spin", "code_version": "x", "code_commit": "4cad0a0",
       "environment": {}}


def problems(pt, model=MODEL):
    return R.Result(model=model, run=RUN, suite={"version": "0", "commit": "x"}, points=[pt]).problems()


def chain4():
    return spin_model.examples.load("xxz_chain", {"L": [4], "bc": "periodic"})


# ---- support ----------------------------------------------------------------------------------------------------
NO = {"spectrum": "spin_solver has no quantum energy levels: it treats every spin as a classical vector",
      "quench": "spin_solver has no quantum time evolution: its dynamics is classical Landau-Lifshitz precession of "
                "spin vectors"}
ENGINES = (("ground_state", "simulated_annealing"), ("spectrum", None), ("thermodynamics", "parallel_tempering"),
           ("dynamics", "molecular_dynamics"), ("quench", None), ("classical_order", "parallel_tempering"))


def support_stdout(model_hash, file_reasons=()):
    """The document as support_query.cpp prints it (its line breaks and field order)."""
    out = ('{"schema": "support/1", "code": "Classical_MCMC_Spin", "version": "1.0.1-286-g4cad0a0", "commit": '
           '"4cad0a0",\n "model_hash": ' + json.dumps(model_hash) + ', "spin_model_version": "1.0.0",\n "tasks": {')
    for k, (name, engine) in enumerate(ENGINES):
        reasons = [NO[name]] if engine is None else list(file_reasons)
        can = engine is not None and not file_reasons
        out += ("," if k else "") + "\n  " + json.dumps(name) + ': {"can": ' + ("true" if can else "false") + \
               ', "engine": ' + json.dumps(engine) + ', "cost": null, "reasons": ' + json.dumps(reasons)
        if can:
            out += ', "approximation": "classical limit (spins as vectors of length S)"'
        out += "}"
    return out + "}}\n"


def test_support_answer_passed_on():
    doc = C.parse_support("Lmod: loading gcc/12\n" + support_stdout(H), H)
    a = sup.read(doc)
    assert a.code == "Classical_MCMC_Spin" and a.model_hash == H and a.commit == "4cad0a0"
    assert a.tasks["ground_state"].can and a.tasks["ground_state"].engine == "simulated_annealing"
    assert a.tasks["thermodynamics"].engine == "parallel_tempering" and a.tasks["dynamics"].can
    assert a.tasks["ground_state"].approximation == C.APPROX["S"]
    assert not a.tasks["spectrum"].can and a.tasks["spectrum"].reasons == (NO["spectrum"],)
    assert "answered_by" not in doc


def test_support_refused_file_gets_the_suites_hash_and_keeps_engine_names():
    why = 'the model is infinite ("bc": "infinite"); tile it first with spin_model.tile'
    doc = C.parse_support(support_stdout(None, [why]), H)
    a = sup.read(doc)
    assert a.model_hash == H and doc["answered_by"].startswith("native")
    assert all(not t.can for t in a.tasks.values())
    assert a.tasks["ground_state"].engine == "simulated_annealing" and a.tasks["ground_state"].reasons == (why,)
    with raises(AdapterError, match="no JSON"):
        C.parse_support("spin_solver: error\n", H)
    with raises(AdapterError, match="malformed"):
        C.parse_support('{"schema": "support/1", ', H)


# ---- parameter files and run_info -------------------------------------------------------------------------------
def test_param_text():
    t = C.param_text({"system": "spin_model", "T_zero": True, "save_observables": False, "num_trials": 4,
                      "T_end": 0.001, "dssf_q_points": [0.0, -2.0, 0, 0.5, 0, 0]})
    lines = t.splitlines()
    assert lines[0].startswith("#")
    assert lines[1:] == ["system = spin_model", "T_zero = true", "save_observables = false", "num_trials = 4",
                         "T_end = 0.001", "dssf_q_points = 0.0,-2.0,0.0,0.5,0.0,0.0"]
    assert C.param_text({"T_start": 1 / 3}).splitlines()[1] == f"T_start = {1 / 3!r}"    # full precision
    with raises(AdapterError, match="comment"):
        C.param_text({"model_file": "/w/run#1/model.json"})


def test_run_info():
    text = ("# spin_solver run information. The keys below are the full resolved configuration:\n"
            "# `spin_solver run_info.txt` repeats this run.\n"
            "# date (UTC):   2026-12-09T23:00:00Z\n# host:         fc10101 (rank 0)\n# seed:         1\n"
            "# mpi_size:     4\n# omp_threads:  1 per rank\n# git:          1.0.1-286-g4cad0a0\n"
            "# model_file:   /w/model-explicit.json\n# model_name:   xxz_chain\n"
            f"# model_hash:   {H}\n# model_sites:  4\n# energy_unit:  J\n# spin length:  S (|S_i| = S_i)\n"
            "system = spin_model\n")
    d = C.parse_run_info(text)
    assert d["git"] == "1.0.1-286-g4cad0a0" and d["model_hash"] == H and d["date (UTC)"] == "2026-12-09T23:00:00Z"
    assert d["spin length"] == "S (|S_i| = S_i)"


# ---- annealing ----------------------------------------------------------------------------------------------------
def test_energy_scale_and_frames():
    m = spin_model.load({"format": "spin_model/1", "N": 2, "S": 1.0,
                         "terms": [{"c": 2.0, "ops": [["Sz", 0], ["Sz", 1]]}, {"c": 0.5, "ops": [["Sz", 0]]}]})
    assert C.energy_scale(m, "S") == 2.0 and abs(C.energy_scale(m, "quantum") - 4.0) < 1e-12
    assert not C.has_frames(m) and not C.has_frames(chain4())
    assert C.has_frames(spin_model.examples.load("pyrochlore_xxz_local"))


def test_fixed_configurations_are_the_documented_draw():
    n = C.fixed_configuration(4, 2)
    v = np.random.default_rng(20261209 + 2).normal(size=(4, 3))
    assert np.allclose(n, v / np.linalg.norm(v, axis=1)[:, None], rtol=0, atol=0)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.array_equal(C.parse_spins(C.spins_text(n), 4), n)          # written and read back bitwise
    with raises(AdapterError, match="rows"):
        C.parse_spins("1 0 0\n0 1 0\n", 4)


def g17(x):
    return f"{x:.17g}"                                                    # setprecision(17)


def trial_summary(energies, out="/w/classical-ground_state/sa/out"):
    finite = [e for e in energies if np.isfinite(e)]
    lines = [f"# simulated annealing: {len(energies)} of {len(energies)} trial(s), 1 rank(s)",
             f"# energy per site: mean {g17(np.mean(finite))}, std {g17(np.std(finite, ddof=1))}, min "
             f"{g17(min(finite))}", "# trial  rank  energy_per_site  result"]
    lines += [f"{k}  0  {'nan' if not np.isfinite(e) else g17(e)}  {out}/sample_{k}/spins_final.txt"
              for k, e in enumerate(energies)]
    return "\n".join(lines) + "\n"


def test_trial_summary_and_final_energy():
    rows = C.parse_trial_summary(trial_summary([-0.2, -0.25, float("nan")]))
    assert [r["trial"] for r in rows] == [0, 1, 2] and rows[1]["energy_per_site"] == -0.25
    assert rows[0]["file"].endswith("sample_0/spins_final.txt")
    assert C.best_trial(rows)["trial"] == 1
    assert C.parse_final_energy("Energy Density: -0.37499999999999994\n") == -0.37499999999999994
    with raises(AdapterError, match="Energy Density"):
        C.parse_final_energy("")


def annealed_case(perturb=0.0):
    m = chain4()

    def energy_of(s):
        return spin_model.classical_energy(m, s, length="S", frame="local") / m.N

    neel = np.array([[0.5, 0, 0], [-0.5, 0, 0], [0.5, 0, 0], [-0.5, 0, 0]])     # engine length S = 1/2, local
    e = energy_of(neel)
    fixed = [{"spins_local": C.fixed_configuration(4, k), "energy_per_site": energy_of(C.fixed_configuration(4, k))}
             for k in range(3)]
    fixed[0]["energy_per_site"] += perturb
    task = tasks.make("ground_state")
    spins_final = "".join(" ".join(g17(x) for x in row) + "\n" for row in neel)     # write_table, max_digits10
    pt = C.read_sa(task, trial_summary([e + 0.01, e, e + 0.002]), spins_final,
                   fixed, energy_of=energy_of, n_sites=4, control={"trials": 3, "sweeps": 2000},
                   parameters={"sa": {"annealing_steps": 2000}, "build": "1.0.1-286-g4cad0a0"},
                   approximation=C.APPROX["S"])
    return pt, e


def test_read_sa_validated_point():
    pt, e = annealed_case()
    assert problems(pt) == []
    assert pt.validation["status"] == "validated" and "3 random configurations" in pt.validation["how"]
    assert pt.get("classical_energy_per_site").value.tolist() == [e]
    assert pt.get("classical_energy_per_site").estimator["kind"] == "variational_upper_bound"
    c = pt.get("classical_configuration")
    assert c.value.shape == (1, 4, 3) and np.allclose(np.linalg.norm(c.value[0], axis=1), 1.0)
    assert pt.convergence["best_trial"] == 1 and len(pt.convergence["fixed_configurations"]) == 3
    assert set(pt.convergence["fixed_configurations"][0]) == {"spins_local", "energy_per_site"}
    assert pt.engine == "simulated_annealing" and pt.parameters["build"] == "1.0.1-286-g4cad0a0"


def test_read_sa_energy_mismatch_is_unvalidated():
    pt, _ = annealed_case(perturb=1e-6)
    assert problems(pt) == []
    assert pt.validation["status"] == "unvalidated" and "configuration 0" in pt.validation["why_not"]


# ---- parallel tempering -------------------------------------------------------------------------------------------
def g10(x):
    return f"{x:.10g}"                                                    # setprecision(10)


def pt_summary(temps, e, c):
    """pt_summary.txt as write_pt_summary_text writes it, with the order parameter "m"."""
    n = len(temps)
    lines = ["# Parallel tempering summary (DEO replica exchange)",
             f"# replicas {n}, equilibration 20000 steps, measurement 20000 steps, exchange every 10, probe every 10",
             "# exchange rounds 2000, round trips 37, measured rate 0.0185 / round, predicted (Syed et al. 2022) "
             "0.02125 / round, barrier Lambda 1.53",
             "# acceptance bookkeeping consistent", "#",
             "# k  T  e  de  c  dc  tau_int_E[steps]  n_samples  acc_local  sigma  f_up  |m|  d|m|  chi_m  dchi_m"
             "  U4_m  dU4_m"]
    for k, T in enumerate(temps):
        f_up = "nan" if k == 1 else g10(1 - k / (n - 1))
        lines.append("  ".join([str(k), g10(T), g10(e[k]), g10(1.5e-4), g10(c[k]), g10(0.01), g10(12.5), "2000",
                                g10(0.4), "0", f_up, g10(0.9), g10(0.01), g10(1.5), g10(0.1), g10(0.6), g10(0.01)]))
    lines += ["#", "# edge  T_k  T_k+1  attempts  accepts  acceptance"]
    lines += [f"# {k}  {g10(temps[k])}  {g10(temps[k + 1])}  1000  700  0.7" for k in range(n - 1)]
    return "\n".join(lines) + "\n"


TEMPS = np.geomspace(0.3, 3.0, 5).tolist()
E = [-0.9, -0.7, -0.5, -0.3, -0.2]
CV = [0.2, 0.9, 0.5, 0.3, 0.1]


def test_parse_pt_summary():
    t = C.parse_pt_summary(pt_summary(TEMPS, E, CV))
    assert t["columns"][:11] == list(C.PT_BASE_COLUMNS) and t["columns"][11:] == ["|m|", "d|m|", "chi_m", "dchi_m",
                                                                                   "U4_m", "dU4_m"]
    assert np.allclose(t["T"], TEMPS, rtol=1e-9, atol=0) and t["e"].tolist() == E and t["c"].tolist() == CV
    assert np.isnan(t["f_up"][1]) and t["n_samples"].tolist() == [2000.0] * 5
    assert t["info"] == {"replicas": 5, "equilibration_steps": 20000, "measurement_steps": 20000,
                         "exchange_every": 10, "probe_every": 10, "exchange_rounds": 2000, "round_trips": 37,
                         "round_trip_rate": 0.0185, "predicted_round_trip_rate": 0.02125, "barrier": 1.53,
                         "bookkeeping_consistent": True}
    assert len(t["edges"]) == 4 and t["edges"][0]["acceptance"] == 0.7
    with raises(AdapterError, match="column line"):
        C.parse_pt_summary("# replicas 2\n0  1  2\n")


def test_geometric_ladder():
    assert C.geometric_ladder(TEMPS) and C.geometric_ladder([0.3, 0.7])
    assert not C.geometric_ladder([0.1, 0.2, 0.5])
    assert not C.geometric_ladder([round(t, 4) for t in TEMPS])           # rounded: not spin_solver's ladder
    assert not C.geometric_ladder([0.5, 0.2, 0.1]) and not C.geometric_ladder([0.2])


def test_read_pt_thermodynamics():
    task = tasks.make("thermodynamics", temperatures=TEMPS, observables=("energy", "heat_capacity", "entropy"))
    pt = C.read_pt(C.parse_pt_summary(pt_summary(TEMPS, E, CV)), task, parameters={"pt": {"annealing_steps": 20000}},
                   approximation=C.APPROX["S"])
    assert problems(pt) == []
    e, c = pt.get("classical_energy_per_site"), pt.get("classical_heat_capacity")
    assert e.value.tolist() == E and np.allclose(e.error, 1.5e-4) and list(e.axes) == ["T"]
    assert c.value.tolist() == CV and c.estimator["kind"] == "statistical"
    assert "entropy" in pt.convergence["not_reported"] and pt.convergence["f_up"][1] is None
    assert pt.validation["status"] == "unvalidated" and pt.engine == "parallel_tempering"
    with raises(AdapterError, match="not the task's"):
        C.read_pt(C.parse_pt_summary(pt_summary([1.1 * t for t in TEMPS], E, CV)), task)


def test_read_pt_classical_order():
    task = tasks.make("classical_order", quantities=("ordering_temperature", "ground_states"), temperatures=TEMPS)
    pt = C.read_pt(C.parse_pt_summary(pt_summary(TEMPS, E, CV)), task)
    assert problems(pt) == []
    assert float(pt.get("ordering_temperature").value) == TEMPS[1]
    assert pt.get("ordering_temperature").estimator["control"]["criterion"] == "c_peak"
    g = pt.get("classical_energy_per_site")
    assert g.value.tolist() == [E[0]] and g.axes["T"].tolist() == [TEMPS[0]]
    assert pt.get("classical_heat_capacity").value.tolist() == CV


# ---- dynamics -----------------------------------------------------------------------------------------------------
def test_wavevectors_for_spin_solver():
    m = chain4()                                     # cell = the cluster: period 4 a
    assert np.allclose(C.t1_cell_vectors(m), np.diag([4.0, 1.0, 1.0]))
    hkl, qc = C.t1_q_points(m, [[0.5], [0.25]])
    assert np.allclose(hkl, [[-2, 0, 0], [-1, 0, 0]]) and np.allclose(qc, [[-np.pi, 0, 0], [-np.pi / 2, 0, 0]])
    p = spin_model.examples.load("pyrochlore_xxz_local")      # supercell cluster: the conventional cubic cell
    assert np.allclose(C.t1_cell_vectors(p), np.eye(3))
    qs = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]
    hkl, qc = C.t1_q_points(p, qs)
    assert np.allclose(hkl[0], [1, -1, -1])
    pos = np.asarray(p.geometry["positions"], dtype=float)
    # spin_solver's phases exp(-i q_T1 . r) with q_T1 = -q are the suite's exp(+i q . r)
    assert np.allclose(np.exp(-1j * qc @ pos.T), geo.phases(p, qs))
    with raises(geo.GeometryError):
        C.t1_q_points(spin_model.load({"format": "spin_model/1", "N": 2, "S": 0.5,
                                       "terms": [{"c": 1.0, "ops": [["Sz", 0], ["Sz", 1]]}]}), [[0.0]])


def dssf_arrays(nq=2, nt=128, dt=0.1):
    """dssf.h5 /dssf as Lattice::write_dssf writes it: M = 2 nt frequencies, omega_j = 2 pi (j - M/2) / (M dt), and
    S_static the Riemann sum of S (Parseval, as structure_factor.h)."""
    M = 2 * nt
    w = (np.arange(M) - M // 2) * 2 * np.pi / (M * dt)
    S = np.zeros((nq, M, 3, 3))
    for q in range(nq):
        for a in range(3):
            S[q, :, a, a] = (a + 1 + q) * (np.exp(-((w - 1.0) / 0.4) ** 2) + 0.5 * np.exp(-((w + 1.0) / 0.4) ** 2))
    dw = w[1] - w[0]
    return {"q": np.array([[0.0, 0, 0], [-np.pi, 0, 0]]), "omega": w, "S_re": S, "S_im": np.zeros_like(S),
            "S_err": 0.01 * S, "S_static_re": S.sum(axis=1) * dw, "S_static_im": np.zeros((nq, 3, 3)),
            "temperature": 0.05, "n_samples": 8.0, "dt_sample": dt, "t_max": dt * (nt - 1)}


def test_read_dssf():
    task = tasks.make("dynamics", wavevectors=[[0.0], [0.5]], frequencies=[0.0, 1.0], components=("zz", "total"))
    a = dssf_arrays()
    pt = C.read_dssf(a, task, q_expected=a["q"], parameters={"md": {}}, approximation=C.APPROX["S"])
    assert problems(pt) == []
    zz, tot = (pt.get("classical_dynamical_structure_factor", c) for c in ("zz", "total"))
    assert zz.value.shape == (2, 256) and np.array_equal(zz.value, a["S_re"][:, :, 2, 2])
    assert np.allclose(tot.value, a["S_re"][:, :, 0, 0] + a["S_re"][:, :, 1, 1] + a["S_re"][:, :, 2, 2])
    assert np.allclose(tot.error, 0.01 * tot.value) and zz.axes["omega"].tolist() == a["omega"].tolist()
    assert pt.validation["status"] == "validated" and "sum rule" in pt.validation["how"]
    with raises(AdapterError, match="requested"):
        C.read_dssf(a, task, q_expected=-a["q"] + 1.0)
    b = dssf_arrays()
    b["S_static_re"] = 1.5 * b["S_static_re"]
    assert C.read_dssf(b, task).validation["status"] == "unvalidated"
    with raises(NotRun, match="components"):
        C.read_dssf(a, tasks.make("dynamics", wavevectors=[[0.0], [0.5]], frequencies=[0.0], components=("+-",)))


# ---- run_task refuses what it does not pass, before running anything ------------------------------------------------
def test_run_task_not_run_before_any_call():
    ad = C.ClassicalAdapter()
    assert ad.code == "Classical_MCMC_Spin" and ad.method == "classical Monte Carlo"
    profile = prof.Profile(None, {})
    pyro = spin_model.examples.load("pyrochlore_xxz_local")
    with tempfile.TemporaryDirectory() as d:
        req = RunRequest(ref=ModelRef(path="m.json", cluster=None, model=chain4()), answer=None, workdir=Path(d))
        preq = RunRequest(ref=ModelRef(path="p.json", cluster=None, model=pyro), answer=None, workdir=Path(d))
        cases = [(req, tasks.make("spectrum"), "quantum energy levels"),
                 (req, tasks.make("quench", times=[0.0, 1.0]), "time evolution"),
                 (req, tasks.make("thermodynamics", temperatures=[0.1, 0.2, 0.5]), "not a geometric ladder"),
                 (req, tasks.make("thermodynamics", temperatures=[0.5]), "at least two"),
                 (req, tasks.make("thermodynamics", temperatures=TEMPS, observables=("entropy",)), "energy and heat"),
                 (req, tasks.make("classical_order", quantities=("barriers",)), "barriers"),
                 (req, tasks.make("dynamics", wavevectors=[[0.5]], frequencies=[0.0], components=("+-",)),
                  "components"),
                 (preq, tasks.make("dynamics", wavevectors=[[0.0, 0.0, 0.0]], frequencies=[0.0]), "global-frame")]
        for r, t, words in cases:
            with raises(NotRun, match=words):
                ad.run_task(r, t, profile)
        assert list(Path(d).iterdir()) == []                  # nothing written, nothing run
