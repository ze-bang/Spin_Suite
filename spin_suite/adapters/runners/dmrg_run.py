# Runner run by spin_suite in dmrg_suite's own environment: python -c <this> OUT REQUEST_JSON, in a run folder.
# Standard library, numpy and dmrg_suite only. It calls dmrg_suite's own functions and writes their numbers to OUT
# (JSON), in dmrg_suite's own conventions (total energies, S^z eigenvalues +-S); spin_suite's adapter
# (adapters/dmrg.py, read_*) turns them into the shared vocabulary. Request (written by the adapter):
#   model, cluster          the spin_model/1 file and the task's cluster (null: the file's own)
#   task                    the task as {"task", "params"}
#   backend, symmetry       for ground_state and spectrum (tenpy, U1:Sz | none)
#   sector                  2 S^z of the ground_state search (null with symmetry none)
#   chi, final_sweeps       the bond-dimension ramp chi_ramp(chi, chi0=min(32, chi), final_sweeps) and its sweeps
#   sweep_rounds            excited states (gap, spectrum): rerun with twice the final sweeps until the last two sweeps
#                           of every state agree to 1e-10 (relative to max(1, |E|)), at most this many runs
#   measure_pm              also <S^+_i S^-_j> from the TeNPy state (ground_state correlations)
#   gap                     ground_state: also the second level of the same sector (run.excited, 2 states)
#   sectors                 spectrum: [2 S^z per sector] or [null] (whole space), levels
#   method, order, dt, evo_chi      time evolution (dynamics, quench) and purification (thermodynamics)
#   betas                   thermodynamics, ascending
#   partner_chi             thermodynamics: also cool at this bond dimension (null: no partner)
#   times, coeffs, omegas, sigma_t  dynamics: one real coefficient vector per wavevector, the time grid, frequencies
#   start                   quench: "neel" or a list of S^z per site
#   partner                 quench: run evolve.certify (the same evolution and a partner at chi x 2, dt / 2)
import json
import sys
import time

import numpy as np

out, req_path = sys.argv[1], sys.argv[2]
req = json.loads(open(req_path).read())
import dmrg_suite  # noqa: E402
import spin_model  # noqa: E402
from dmrg_suite import provenance, run, spinmodel  # noqa: E402
from dmrg_suite.backends import chi_ramp  # noqa: E402

rec = {"runner": "dmrg_run/1", "version": getattr(dmrg_suite, "__version__", "unknown")}
rec["commit"], rec["dirty"] = provenance.suite_commit()
rec["spin_model_version"], rec["spin_model_commit"] = spin_model.__version__, spin_model.commit()
spec = spinmodel.load(req["model"], req.get("cluster"))
rec["spin_model_hash"] = spinmodel.spin_model_hash(spec)
rec["N"] = int(spec.N)
rec["spec_symmetry"] = list(spec.symmetry)
task = req["task"]["task"]
t0 = time.time()


def cplx(a):
    a = np.asarray(a, dtype=complex)
    return {"re": a.real.tolist(), "im": a.imag.tolist()}


def pick(r, keys):
    return {k: r[k] for k in keys if isinstance(r, dict) and k in r}


def schedule(final_sweeps=None):
    chi = int(req["chi"])
    return chi_ramp(chi, chi0=min(32, chi), final_sweeps=int(final_sweeps or req.get("final_sweeps", 6)))


def converged(g) -> bool:
    if len(g.sweeps) < 2:
        return False
    e1, e2 = float(g.sweeps[-2]["energy"]), float(g.sweeps[-1]["energy"])
    return abs(e2 - e1) <= 1e-10 * max(1.0, abs(e2))


def excited_converged(sym, sector, n_states):
    """run.excited until the last two sweeps of every state agree, doubling the final sweeps each round."""
    f = int(req.get("final_sweeps", 6))
    rounds = max(1, int(req.get("sweep_rounds", 1)))
    for k in range(rounds):
        st, _ = run.excited(spec, req.get("backend", "tenpy"), schedule(f), symmetry=sym, sector=sector,
                            n_states=n_states)
        ok = all(converged(g) for g in st)
        if ok or k == rounds - 1:
            return st, {"final_sweeps": f, "rounds": k + 1, "converged": ok}
        f *= 2


def gs_run(sector, symmetry, measure=()):
    sec = int(sector) if sector is not None else 0
    gs, obs, prov = run.ground_state(spec, req.get("backend", "tenpy"), schedule(), symmetry=symmetry, sector=sec,
                                     measure=measure, keep_state=True)
    return gs, obs


def evolution(chi_key="evo_chi"):
    from dmrg_suite.evolve import Evolution
    kw = {"method": req["method"], "dt": float(req["dt"]), "chi": int(req[chi_key])}
    if req["method"] == "tebd":
        kw["order"] = int(req.get("order", 4))
    return Evolution(**kw)


if task == "ground_state":
    sym = req["symmetry"]
    measure = ("Sz", "SzSz") if req.get("measure") else ()
    gs, obs = gs_run(req.get("sector"), sym, measure)
    rec["energy"] = float(gs.energy)
    rec["sweeps"] = gs.sweeps
    rec["backend"], rec["backend_version"] = gs.backend, gs.backend_version
    if "Sz" in obs:
        rec["Sz"] = np.asarray(obs["Sz"], dtype=float).tolist()
        rec["SzSz"] = np.asarray(obs["SzSz"], dtype=float).tolist()
    if req.get("measure_pm"):
        rec["SpSm"] = cplx(gs.psi.correlation_function("Sp", "Sm"))
        rec["SmSp"] = cplx(gs.psi.correlation_function("Sm", "Sp"))
    if req.get("gap"):
        st, info = excited_converged(sym, int(req.get("sector") or 0), 2)
        rec["levels"] = [float(g.energy) for g in st]
        rec["levels_sweeps"] = [g.sweeps[-2:] for g in st]
        rec["levels_rounds"] = info
elif task == "spectrum":
    rec["sectors"] = []
    for tz in req["sectors"]:
        sym = "U1:Sz" if tz is not None else "none"
        st, info = excited_converged(sym, int(tz) if tz is not None else 0, int(req["levels"]))
        rec["sectors"].append({"twoSz": tz, "energies": [float(g.energy) for g in st],
                               "last_sweeps": [g.sweeps[-2:] for g in st],
                               "overlaps": [g.extra.get("overlaps") for g in st], **info})
elif task == "thermodynamics":
    from dmrg_suite import thermal
    cfg = evolution() if req.get("method") else thermal.default_cooling(spec, chi=int(req["evo_chi"]),
                                                                         dt=float(req["dt"]))

    def thermo(th):
        return {"beta": np.asarray(th.beta, dtype=float).tolist(),
                "energy": np.asarray(th.energy, dtype=float).tolist(),
                "logZ": np.asarray(th.logZ, dtype=float).tolist(),
                "entropy": np.asarray(th.entropy, dtype=float).tolist(),
                "heat_capacity": None if th.heat_capacity is None else np.asarray(th.heat_capacity,
                                                                                  dtype=float).tolist(),
                "Sz": np.asarray(th.Sz, dtype=float).tolist(),
                "records": [pick(r, ("beta", "tau", "chi", "trunc_err", "log_norm")) for r in th.records],
                "config": th.config}

    rec.update(thermo(thermal.cool(spec, req["betas"], cfg, symmetry=req["symmetry"], observables=("Sz", "C"))))
    if req.get("partner_chi"):
        from dmrg_suite.evolve import Evolution
        cfg2 = Evolution(**{**cfg.to_dict(), "chi": int(req["partner_chi"])})
        rec["partner"] = thermo(thermal.cool(spec, req["betas"], cfg2, symmetry=req["symmetry"],
                                             observables=("Sz", "C")))
elif task == "dynamics":
    from dmrg_suite import dynamics
    sym = req["symmetry"]
    gs, _ = gs_run(req.get("sector"), sym)
    rec["gs_energy"] = float(gs.energy)
    rec["gs_sweeps"] = gs.sweeps[-2:]
    times = np.asarray(req["times"], dtype=float)
    rec["G"], rec["S"], rec["records"] = [], [], []
    for c in req["coeffs"]:
        cor = dynamics.correlator(spec, gs, times, evolution(), A="Sz", B="Sz", coeffs=np.asarray(c, dtype=float),
                                  energy=gs.energy, symmetry=sym)
        G = np.asarray(cor.G, dtype=complex)[:, 0]
        S = dynamics.spectrum_from_time(cor.t, G, np.asarray(req["omegas"], dtype=float), sigma_t=req["sigma_t"])
        rec["t"] = np.asarray(cor.t, dtype=float).tolist()
        rec["G"].append(cplx(G))
        rec["S"].append(np.asarray(S, dtype=float).tolist())
        rec["records"].append([pick(r, ("t", "chi", "trunc_err")) for r in cor.records][-3:])
        rec["config"] = cor.config
elif task == "quench":
    from dmrg_suite import evolve as ev
    sym = req["symmetry"]
    times = np.asarray(req["times"], dtype=float)
    kw = {"symmetry": sym, "sector": int(req.get("sector") or 0), "observables": ("Sz",)}
    if req.get("partner"):
        cert = ev.certify(spec, req["start"], times, evolution(), keys=("Sz",), **kw)
        tr = cert["main"]
        rec["Sz_t_partner"] = np.asarray(cert["partner"].series("Sz"), dtype=float).tolist()
        rec["partner_config"] = {k: cert["partner_config"].get(k) for k in ("method", "chi", "dt", "order")}
        rec["partner_max_diff"] = cert["max_diff"]
    else:
        tr = ev.evolve(spec, req["start"], times, evolution(), **kw)
    rec["t"] = np.asarray(tr.t, dtype=float).tolist()
    rec["Sz_t"] = np.asarray(tr.series("Sz"), dtype=float).tolist()
    rec["records"] = [pick(r, ("t", "chi", "trunc_err")) for r in tr.records]
else:
    raise SystemExit(f"dmrg_run: no task {task!r}")
rec["wall_s"] = round(time.time() - t0, 2)
with open(out, "w") as f:
    json.dump(rec, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
