"""Adapter for dmrg_suite (DMRG: matrix-product states). From main 2147f15 dmrg_suite answers support/1 itself
(``dmrg_suite.spinmodel.support_answer``): ``DmrgAdapter`` passes that answer on
unchanged. ``translate`` below is the stage-U1 reading of the older per-check answers (``spinmodel.support``,
``evolve.support``, the purification and correction-vector checks) with the adapter's own task table, kept for builds
before 2147f15 (``probe = "dmrg_support.py"``); in it only the table is the adapter's: every verdict and every reason
is dmrg_suite's, verbatim."""
from __future__ import annotations

from .. import support as sup
from ..tasks import TASK_NAMES
from .base import Adapter, AdapterError

CODE = "dmrg_suite"
# task -> which of dmrg_suite's answers decide it (in order of preference within each)
#   gs:<backends>   the ground-state rows of spinmodel.support for those backends (engine "<backend>/<symmetry>")
#   realtime        the real-time evolve.support rows (engine "<backend>/<method>")
#   purification    the finite-temperature path (engine "tenpy/purification")
#   ddmrg           the correction-vector path (engine "ddmrg")
TASK_SOURCES = {
    "ground_state": ("gs:tenpy,block2,itensors",),
    # finite MPS: DMRG state by state, each orthogonal to those below (tenpy, block2); infinite MPS: tenpy's
    # excitation ansatz; lowest level per S^z sector via the sector of the ground-state search
    "spectrum": ("gs:tenpy,block2",),
    "thermodynamics": ("purification",),
    "dynamics": ("realtime", "ddmrg"),
    "quench": ("realtime",),
}
NO_ENGINE = {
    "classical_order": "dmrg_suite simulates quantum spins, not their classical limit",
}
assert set(TASK_SOURCES) | set(NO_ENGINE) == set(TASK_NAMES)


def engine_verdicts(native: dict) -> dict:
    """{source: {engine: {"can", "reason"}}} from the probe's record (insertion order = dmrg_suite's order)."""
    gs = {}
    for r in native.get("ground_state", []):
        gs.setdefault(r["backend"], {})[f"{r['backend']}/{r['symmetry']}"] = {"can": bool(r["claims"]),
                                                                              "reason": str(r["reason"])}
    out = {"gs": gs,
           "realtime": {r["engine"]: {"can": bool(r["claims"]), "reason": str(r["reason"])}
                        for r in native.get("realtime", [])}}
    if "purification" in native:
        p = native["purification"]
        out["purification"] = {"tenpy/purification": {"can": bool(p["claims"]), "reason": str(p["reason"])}}
    if "ddmrg" in native:
        out["ddmrg"] = {"ddmrg": {"can": bool(native["ddmrg"]["claims"]), "reason": str(native["ddmrg"]["reason"])}}
    return out


def task_engines(ev: dict, task: str) -> dict:
    mine = {}
    for src in TASK_SOURCES[task]:
        if src.startswith("gs:"):
            for b in src[3:].split(","):
                mine.update(ev["gs"].get(b, {}))
        else:
            mine.update(ev.get(src, {}))
    return mine


def translate(native: dict, adapter_version: str) -> dict:
    """support/1 from the probe's record of dmrg_suite's answers (pure; unit-tested on recorded answers)."""
    tasks = {}
    if native.get("refused"):
        for t in TASK_NAMES:
            tasks[t] = sup.cannot(NO_ENGINE[t] if t in NO_ENGINE else f"dmrg_suite: {native['refused']}")
        model_hash = native.get("model_hash_suite")
    else:
        ev = engine_verdicts(native)
        model_hash = native["spin_model_hash"]
        for t in TASK_NAMES:
            if t in NO_ENGINE:
                tasks[t] = sup.cannot(NO_ENGINE[t])
                continue
            mine = task_engines(ev, t)
            claiming = [e for e, v in mine.items() if v["can"]]
            if claiming:
                tasks[t] = sup.can(claiming[0], engines=mine)
            elif mine:
                tasks[t] = sup.cannot([f"{e}: {v['reason']}" for e, v in mine.items()], engines=mine)
            else:
                tasks[t] = sup.cannot(f"dmrg_suite reported none of its engines for {t}")
    return sup.make(code=CODE, version=native.get("version", "unknown"),
                    commit=str(native.get("commit", "unknown")) + ("-dirty" if native.get("dirty") else ""),
                    model_hash=model_hash, spin_model_version=native.get("spin_model_version", "unknown"),
                    tasks=tasks, answered_by=f"spin_suite {adapter_version} adapter of dmrg_suite's support checks")


class DmrgAdapter(Adapter):
    """dmrg_suite through its native support/1 answer (main 2147f15 and later)."""
    code = CODE
    method = "DMRG"
    probe = "dmrg_support1.py"

    def support(self, ref, profile):
        native = self.call_probe(ref, profile)
        if native.get("schema") != "support/1":
            raise AdapterError("dmrg_suite gave no support/1 answer (a build before main 2147f15?)")
        return native


# ---- running (stage U2) -------------------------------------------------------------------------------------------
# The adapter writes a request, dmrg_suite's own functions run in its environment (runners/dmrg_run.py), and the
# read_* functions below turn dmrg_suite's numbers into the vocabulary's. Defaults suit tier 0's small clusters
# (exact bond dimension for N <= 16 spins 1/2); every one is an option (spin-suite run --option dmrg_suite.chi=512).
# Excited states (spectrum, the gap) are re-run with twice the final sweeps, up to ``sweep_rounds`` times, until the
# last two sweeps of every state agree to GS_CONVERGED. Thermodynamics runs a partner purification at bond dimension
# evo_chi * thermal_partner (0: none); the change from it is each value's ``error`` (estimator "truncated").
# A quench from a product state runs TEBD when dmrg_suite says TEBD can: two-site TDVP cannot grow the bond dimension
# across a term between sites far apart in the MPS order (a periodic chain's closing bond), so from a product state it
# misses that term (tier 0, 2026-12-10: 2e-2 error on the 12-site ring); it runs with a partner at dt/2 and chi x 2
# (dmrg_suite's evolve.certify), whose change is each value's ``error``.
DEFAULTS = {"chi": 256, "final_sweeps": 6, "sweep_rounds": 3, "evo_chi": 256, "dt": 0.05, "order": 4,
            "thermal_dt": 0.025, "thermal_partner": 0.5, "quench_partner": True, "t_max": 20.0, "dt_meas": 0.1,
            "timeout_s": 3600}
GS_CONVERGED = 1e-10          # |E| change over the last two sweeps (relative to max(1, |E|)), and discarded weight


def _sz_conserved(model) -> bool:
    import spin_model
    return bool(spin_model.checks.conserves_sz(model))


def _converged(sweeps) -> tuple:
    """(converged?, |dE| over the last two sweeps, last max discarded weight)."""
    if len(sweeps) < 2:
        return False, float("nan"), float("nan")
    e1, e2 = float(sweeps[-2]["energy"]), float(sweeps[-1]["energy"])
    dE = abs(e2 - e1)
    dw = float(sweeps[-1].get("max_discarded_weight") or 0.0)
    return dE <= GS_CONVERGED * max(1.0, abs(e2)) and dw <= GS_CONVERGED, dE, dw


def _cplx(d):
    import numpy as np
    return np.asarray(d["re"], dtype=float) + 1j * np.asarray(d["im"], dtype=float)


def read_ground_state(native: dict, task, model, chi: int):
    """A Point from the runner's ground_state record (total energy, Sz, SzSz, Sp Sm)."""
    import numpy as np
    from .. import geometry
    from .. import result as R
    N = int(native["N"])
    ctl = {"chi": chi, "sweeps": len(native["sweeps"])}
    obs = [R.Observable("energy_per_site", native["energy"] / N, {"kind": "variational_upper_bound", "control": ctl})]
    if "levels" in native:
        lv = native["levels"]
        obs.append(R.Observable("gap", lv[1] - lv[0], {"kind": "truncated", "control": ctl},
                                note="E_1 - E_0 of the searched sector, from dmrg_suite run.excited (2 states)"))
    want = set(task.observables)
    if "SzSz" in native:
        zz = np.asarray(native["SzSz"], dtype=float)
        Cs = {"zz": zz}
        if "SpSm" in native:
            tot = zz + 0.5 * (_cplx(native["SpSm"]) + _cplx(native["SmSp"]))
            Cs["total"] = tot.real if np.all(np.abs(tot.imag) < 1e-10) else tot
        est = {"kind": "truncated", "control": ctl}
        ij = {"i": np.arange(N), "j": np.arange(N)}
        if "correlations" in want:
            for c, M in Cs.items():
                obs.append(R.Observable("spin_correlation", M, est, component=c, axes=ij,
                                        note="dmrg_suite: SzSz measured; total = SzSz + (SpSm + SmSp)/2 from TeNPy's "
                                             "correlation_function"))
        if "structure_factor" in want:
            qs = np.asarray(task.wavevectors, dtype=float)
            for c, M in Cs.items():
                obs.append(R.Observable("structure_factor", geometry.structure_factor(model, M, qs), est,
                                        component=c, axes={"q": qs},
                                        note="Fourier sum by spin_suite of dmrg_suite's correlations"))
        if "order_parameters" in want:
            sz = np.asarray(native["Sz"], dtype=float)
            obs.append(R.Observable("magnetization", float(sz.mean()), est, component="z"))
            obs.append(R.Observable("local_magnetization", sz, est, component="z", axes={"site": np.arange(N)}))
    ok, dE, dw = _converged(native["sweeps"])
    how = f"|dE| over the last two sweeps {dE:.1e}, max discarded weight {dw:.1e} at chi {chi}"
    lr = native.get("levels_rounds")
    if lr is not None:
        ok = ok and bool(lr.get("converged"))
        how += (f"; second level {'converged' if lr.get('converged') else 'NOT converged'} after "
                f"{lr.get('rounds')} run(s), {lr.get('final_sweeps')} final sweeps")
    val = R.validated("converged in sweeps: " + how) if ok else R.unvalidated("not converged: " + how)
    return R.Point(task=task.to_dict(), observables=obs, validation=val,
                   parameters={"backend": native.get("backend"), "chi": chi},
                   convergence={"sweeps": native["sweeps"][-3:], "levels": native.get("levels"),
                                "levels_rounds": lr, "backend_version": native.get("backend_version")})


def read_spectrum(native: dict, task, chi: int):
    import numpy as np
    from .. import result as R
    rows = native["sectors"]
    E = np.full((len(rows), task.levels), np.nan)
    for k, r in enumerate(rows):
        e = r["energies"][:task.levels]
        E[k, :len(e)] = e
    ctl = {"chi": chi}
    e0 = np.nanmin(E[:, 0])
    obs = [R.Observable("level_energies", E, {"kind": "variational_upper_bound", "control": ctl},
                        axes={"sector": np.arange(len(rows)), "level": np.arange(task.levels)},
                        note="sector axis: index into the task's sectors; states by orthogonality (run.excited)"),
           R.Observable("sector_gap", E[:, 0] - e0, {"kind": "truncated", "control": ctl},
                        axes={"sector": np.arange(len(rows))},
                        note="E_0(sector) - the lowest E_0 over the task's sectors")]
    conv = [bool(r.get("converged")) for r in rows]
    how = (f"excited states by orthogonality at chi {chi}; last two sweeps of every state agree to "
           f"{GS_CONVERGED:g} in {sum(conv)} of {len(conv)} sectors (final sweeps "
           f"{', '.join(str(r.get('final_sweeps')) for r in rows)})")
    val = R.validated("converged in sweeps: " + how) if all(conv) else R.unvalidated("not converged: " + how)
    return R.Point(task=task.to_dict(), observables=obs, validation=val, parameters={"chi": chi},
                   convergence={"sectors": rows})


def read_thermo(native: dict, task, cfg: dict):
    import numpy as np
    from .. import result as R
    N = int(native["N"])
    beta = np.asarray(native["beta"], dtype=float)
    T = np.asarray(task.temperatures, dtype=float)
    idx = []
    for t in T:
        k = int(np.argmin(np.abs(beta - 1.0 / t)))
        if abs(beta[k] - 1.0 / t) > 1e-9 * max(1.0, 1.0 / t):
            raise AdapterError(f"dmrg_suite returned no beta = 1/{t:g}")
        idx.append(k)
    part = native.get("partner")
    if part is not None and np.max(np.abs(np.asarray(part["beta"], dtype=float) - beta)) > 1e-12:
        raise AdapterError("dmrg_suite's partner purification has other betas")

    def values(src):
        sel = lambda key: np.asarray(src[key], dtype=float)[idx]    # noqa: E731
        v = {"energy_per_site": sel("energy") / N, "entropy": sel("entropy") / N,
             "free_energy": -sel("logZ") / (beta[idx] * N)}
        if src.get("heat_capacity") is not None:
            v["heat_capacity"] = sel("heat_capacity") / N
        if src.get("Sz") is not None:
            v["magnetization"] = np.asarray(src["Sz"], dtype=float)[idx].mean(axis=1)
        return v

    main = values(native)
    other = values(part) if part is not None else {}
    est = {"kind": "truncated", "control": cfg}
    ax = {"T": T}
    notes = {"free_energy": "-ln Z / (beta N) from dmrg_suite's logZ"}
    obs = [R.Observable(k, v, est, axes=ax, component="z" if k == "magnetization" else None,
                        error=np.abs(v - other[k]) if k in other else None,
                        note=notes.get(k, "") + ("; error: |change from the partner at chi "
                                                  f"{cfg['partner']['chi']}|" if k in other else ""))
           for k, v in main.items()]
    if part is not None:
        worst = max(float(np.max(np.abs(v - other[k]))) for k, v in main.items() if k in other)
        val = R.unvalidated(f"purification at chi {cfg['chi']}; the largest change from the partner at chi "
                            f"{cfg['partner']['chi']} is {worst:.1e} (each value's error)")
    else:
        val = R.unvalidated("purification at one bond dimension and step; no partner run")
    return R.Point(task=task.to_dict(), observables=obs, validation=val,
                   parameters=cfg, convergence={"records": native.get("records", [])[-5:],
                                                "partner_records": (part or {}).get("records", [])[-2:],
                                                "config": native.get("config"),
                                                "not_given": ["susceptibility"]})


def read_dynamics(native: dict, task, cfg: dict):
    import numpy as np
    from .. import result as R
    S = np.asarray(native["S"], dtype=float)              # (n_q, n_omega)
    qs = np.asarray(task.wavevectors, dtype=float)
    om = np.asarray(task.frequencies, dtype=float)
    est = {"kind": "truncated", "control": cfg}
    obs = [R.Observable("dynamical_structure_factor", S, est, component="zz", axes={"q": qs, "omega": om},
                        note="dmrg_suite dynamics.correlator (coeffs = exp(-i q.r_j)/sqrt(N), real) and "
                             "spectrum_from_time (Gaussian window)")]
    G0 = [float(_cplx(g)[0].real) for g in native["G"]]
    return R.Point(task=task.to_dict(), observables=obs,
                   validation=R.unvalidated("one time evolution; no partner run (chi x2, dt/2)"),
                   parameters=cfg, convergence={"G0_static_Sq": G0, "gs_energy": native.get("gs_energy"),
                                                "gs_sweeps": native.get("gs_sweeps"),
                                                "records": native.get("records")})


def read_quench(native: dict, task, model, cfg: dict, m0):
    import numpy as np
    from .. import result as R
    N = model.N
    t = np.asarray(native["t"], dtype=float)
    T = np.asarray(task.times, dtype=float)
    if len(t) != len(T) or np.max(np.abs(t - T)) > 1e-9 * max(1.0, T[-1]):
        raise AdapterError("dmrg_suite's times differ from the task's")
    sz = np.asarray(native["Sz_t"], dtype=float)          # (n_t, N)
    js = [task.site] if task.site is not None else list(range(N))
    C = np.stack([sz * m0[j] for j in js], axis=2).astype(complex)
    err = err_c = None
    if native.get("Sz_t_partner") is not None:
        err = np.abs(sz - np.asarray(native["Sz_t_partner"], dtype=float))
        err_c = np.stack([err * abs(m0[j]) for j in js], axis=2)
    est = {"kind": "truncated", "control": cfg}
    pnote = "; error: |change from the partner run (chi x 2, dt / 2)|" if err is not None else ""
    obs = [R.Observable("local_expectation", sz, est, axes={"t": T, "site": np.arange(N)}, error=err,
                        note="A = Sz" + pnote),
           R.Observable("two_time_correlator", C, est, axes={"t": T, "i": np.arange(N), "j": np.asarray(js)},
                        error=err_c,
                        note="<S^z_i(t) S^z_j(0)> = m_j <S^z_i(t)>: the start is a product of S^z eigenstates "
                             "(S^z_j |start> = m_j |start>), <S^z_i(t)> from dmrg_suite evolve" + pnote)]
    val = (R.unvalidated(f"one time evolution; the largest change from the partner run (chi x 2, dt / 2) is "
                         f"{float(err.max()):.1e}") if err is not None else
           R.unvalidated("one time evolution; no partner run (chi x2, dt/2)"))
    return R.Point(task=task.to_dict(), observables=obs, validation=val, parameters=cfg,
                   convergence={"records": native.get("records", [])[-3:],
                                "partner_max_diff": native.get("partner_max_diff")})


def _run_task(self, req, task, profile):
    import numpy as np
    from .base import NotRun
    o = {**DEFAULTS, **req.options}
    ts = req.answer.tasks[task.name]
    engine = ts.engine or ""
    backend = engine.split("/")[0] if "/" in engine else "tenpy"
    model = req.ref.model
    cons = _sz_conserved(model)
    base = {"model": req.ref.path, "cluster": req.ref.cluster, "task": task.to_dict(), "backend": backend,
            "chi": int(o["chi"]), "final_sweeps": int(o["final_sweeps"])}
    if task.name == "ground_state":
        if task.sector is not None and set(task.sector) != {"Sz"}:
            raise NotRun("the adapter passes S^z sectors only")
        want = set(task.observables)
        meas = bool(want & {"correlations", "structure_factor", "order_parameters"})
        if meas and backend != "tenpy":
            raise NotRun(f"correlations come from TeNPy states; the chosen engine is {engine}")
        r = {**base, "symmetry": "U1:Sz" if task.sector is not None else "none",
             "sector": int(round(2 * task.sector["Sz"])) if task.sector is not None else None,
             "measure": meas, "measure_pm": meas, "gap": "gap" in want, "sweep_rounds": int(o["sweep_rounds"])}
        nat = self.call_runner(req, task, profile, r, "dmrg-ground_state", timeout_s=o["timeout_s"])
        return read_ground_state(nat, task, model, int(o["chi"]))
    if task.name == "spectrum":
        secs = task.sectors if task.sectors is not None else [None]
        if any(s is not None and set(s) != {"Sz"} for s in secs):
            raise NotRun("the adapter passes S^z sectors only")
        r = {**base, "levels": task.levels, "sweep_rounds": int(o["sweep_rounds"]),
             "sectors": [None if s is None else int(round(2 * s["Sz"])) for s in secs]}
        nat = self.call_runner(req, task, profile, r, "dmrg-spectrum", timeout_s=o["timeout_s"])
        return read_spectrum(nat, task, int(o["chi"]))
    if task.name == "thermodynamics":
        if engine and engine != "tenpy/purification":
            raise NotRun(f"the adapter runs purification (thermal.cool); dmrg_suite's engine here is {engine}")
        betas = sorted(1.0 / t for t in task.temperatures)
        cfg = {"method": o.get("thermal_method"), "dt": float(o["thermal_dt"]), "evo_chi": int(o["evo_chi"])}
        pchi = int(round(cfg["evo_chi"] * float(o["thermal_partner"])))
        r = {**base, **cfg, "betas": betas, "symmetry": "U1:Sz" if cons else "none", "partner_chi": pchi or None}
        nat = self.call_runner(req, task, profile, r, "dmrg-thermodynamics", timeout_s=o["timeout_s"])
        ctl = {"chi": cfg["evo_chi"], "dtau": cfg["dt"], "method": cfg["method"] or "dmrg_suite default_cooling"}
        if pchi:
            ctl["partner"] = {"chi": pchi}
        return read_thermo(nat, task, ctl)
    if task.name == "dynamics":
        if engine and not engine.startswith("tenpy/"):
            raise NotRun(f"the adapter runs TeNPy's real-time evolution only; dmrg_suite's engine here is {engine}")
        if task.temperature != 0:
            raise NotRun("finite-temperature dynamics is not passed to dmrg_suite in this stage")
        if set(task.components) != {"zz"}:
            raise NotRun("only the zz component (dmrg_suite's coeffs correlator is S^z only)")
        from .. import geometry
        P = geometry.phases(model, task.wavevectors)                 # exp(i q.r_j)
        C = np.conj(P) / np.sqrt(model.N)
        if np.max(np.abs(C.imag)) > 1e-12:
            raise NotRun("a wavevector with complex Fourier coefficients (dmrg_suite's coeffs are real)")
        tmax, dtm = float(o["t_max"]), float(o["dt_meas"])
        times = (np.arange(int(round(tmax / dtm)) + 1) * dtm).tolist()
        method = engine.split("/")[1] if "/" in engine else "tdvp"
        cfg = {"method": method, "dt": float(o["dt"]), "evo_chi": int(o["evo_chi"]), "order": int(o["order"])}
        r = {**base, **cfg, "symmetry": "U1:Sz" if cons else "none", "sector": 0 if cons else None,
             "times": times, "coeffs": C.real.tolist(), "omegas": list(task.frequencies), "sigma_t": tmax / 5}
        nat = self.call_runner(req, task, profile, r, "dmrg-dynamics", timeout_s=o["timeout_s"])
        ctl = {"kernel": {"kind": "gaussian", "sigma": 5.0 / tmax}, "t_max": tmax, "chi": cfg["evo_chi"],
               "dt": cfg["dt"], "method": method}
        return read_dynamics(nat, task, ctl)
    if task.name == "quench":
        if task.A != "Sz" or task.B != "Sz":
            raise NotRun("only A = B = Sz (the adapter reads <S^z_i(t)> from dmrg_suite.evolve)")
        ini = task.initial
        if ini["kind"] != "product":
            raise NotRun("only product starts (a ground-state start is not passed to dmrg_suite in this stage)")
        S = np.array(model.twoS) / 2
        st = ini["state"]
        m0 = (S if st == "up" else np.array([S[i] if i % 2 == 0 else -S[i] for i in range(model.N)])
              if st == "neel" else np.asarray(st, dtype=float))
        verdicts = ts.engines or {}
        if (verdicts.get("tenpy/tebd") or {}).get("can"):
            engine = "tenpy/tebd"                     # a product start: TEBD (see DEFAULTS)
        elif not engine.startswith("tenpy/"):
            raise NotRun(f"the adapter runs TeNPy's real-time evolution only; dmrg_suite's engine here is {engine}")
        method = engine.split("/")[1]
        cfg = {"method": method, "dt": float(o["dt"]), "evo_chi": int(o["evo_chi"]), "order": int(o["order"])}
        r = {**base, **cfg, "symmetry": "U1:Sz" if cons else "none",
             "sector": int(round(2 * m0.sum())) if cons else None, "times": list(task.times),
             "start": "neel" if st == "neel" else m0.tolist(), "partner": bool(o["quench_partner"])}
        nat = self.call_runner(req, task, profile, r, "dmrg-quench", timeout_s=o["timeout_s"])
        ctl = {"chi": cfg["evo_chi"], "dt": cfg["dt"], "method": method}
        if method == "tebd":
            ctl["order"] = cfg["order"]
        if r["partner"]:
            ctl["partner"] = nat.get("partner_config") or {"chi": 2 * cfg["evo_chi"], "dt": cfg["dt"] / 2}
        pt = read_quench(nat, task, model, ctl, m0)
        pt.engine = engine
        return pt
    raise NotRun(f"dmrg_suite has no {task.name}")


DmrgAdapter.runner = "dmrg_run.py"
DmrgAdapter.run_task = _run_task
