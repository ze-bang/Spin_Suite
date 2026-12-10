"""Adapter for qmc_suite (quantum Monte Carlo). qmc_suite's own answer, ``qmc_suite.spinmodel.support(model)``, says
for each engine whether it claims the model and why the others refuse it; this adapter turns it into support/1 with
the task table below. Only the table is the adapter's: every verdict and every reason is qmc_suite's, verbatim
(``engines`` of each task keeps them; a "cannot" lists them as reasons, each prefixed by its engine)."""
from __future__ import annotations

from .. import support as sup
from ..tasks import TASK_NAMES
from .base import Adapter, AdapterError

CODE = "qmc_suite"
LOW_T = ("ground state as the low-temperature limit of finite-temperature sampling (the temperature must lie "
         "below the finite-size gap)")
FIXED_NODE = "fixed-node upper bound on the ground-state energy (qmc_suite's sign certificate finds a sign problem)"

# task -> qmc_suite engines that compute it, in order of preference
TASK_ENGINES = {
    "ground_state": ("gfmc", "qmc-gsse", "qmc-sse"),
    "thermodynamics": ("qmc-gsse", "qmc-sse"),
}
# tasks no qmc_suite engine computes, and why
NO_ENGINE = {
    "spectrum": "qmc_suite has no engine for excited levels: quantum Monte Carlo samples thermal averages (qmc-gsse "
                "gives the weight of each total-S^z sector, from which the lowest gap per sector follows, as part of "
                "thermodynamics)",
    "dynamics": "qmc_suite has no real-frequency dynamics: it samples in imaginary time and does no analytic "
                "continuation",
    "quench": "qmc_suite has no real-time evolution",
    "classical_order": "qmc_suite simulates quantum spins, not their classical limit",
}
assert set(TASK_ENGINES) | set(NO_ENGINE) == set(TASK_NAMES)


def engine_verdicts(native_support: dict) -> dict:
    """{engine: {"can", "reason"}} for every engine in qmc_suite's support() answer."""
    return {k: {"can": bool(v["claims"]), "reason": str(v["reason"])} for k, v in native_support.items()
            if isinstance(v, dict) and "claims" in v}


def translate(native: dict, adapter_version: str) -> dict:
    """support/1 from the probe's record of qmc_suite's answers (pure; unit-tested on recorded answers)."""
    tasks = {}
    if native.get("refused"):
        for t in TASK_NAMES:
            tasks[t] = sup.cannot(NO_ENGINE[t] if t in NO_ENGINE else f"qmc_suite: {native['refused']}")
        model_hash = native.get("model_hash_suite")
    else:
        ev = engine_verdicts(native["support"])
        model_hash = native["support"]["spin_model_hash"]
        sign_free = bool(native.get("sign_free"))
        for t in TASK_NAMES:
            if t in NO_ENGINE:
                tasks[t] = sup.cannot(NO_ENGINE[t])
                continue
            mine = {e: ev[e] for e in TASK_ENGINES[t] if e in ev}
            order = list(TASK_ENGINES[t])
            if t == "ground_state" and not sign_free:       # GFMC exact only when sign-free: prefer the SSEs then
                order = [e for e in order if e != "gfmc"] + ["gfmc"]
            claiming = [e for e in order if e in mine and mine[e]["can"]]
            if claiming:
                e = claiming[0]
                approx = None
                if t == "ground_state":
                    approx = (None if sign_free else FIXED_NODE) if e == "gfmc" else LOW_T
                tasks[t] = sup.can(e, approximation=approx, engines=mine)
            elif mine:
                tasks[t] = sup.cannot([f"{e}: {v['reason']}" for e, v in mine.items()], engines=mine)
            else:
                tasks[t] = sup.cannot(f"qmc_suite reported none of its engines for {t} "
                                      f"({', '.join(TASK_ENGINES[t])})")
    return sup.make(code=CODE, version=native.get("version", "unknown"),
                    commit=native.get("commit", "unknown") + ("-dirty" if native.get("dirty") else ""),
                    model_hash=model_hash, spin_model_version=native.get("spin_model_version", "unknown"),
                    tasks=tasks, answered_by=f"spin_suite {adapter_version} adapter of qmc_suite.spinmodel.support")


class QmcAdapter(Adapter):
    """qmc_suite through its native support/1 answer (``qmc_suite.spinmodel.support_answer``, main 36d4bfe and later).
    ``translate`` above is the stage-U1 reading of the older per-engine answer,
    kept for codes built before that commit (``probe = "qmc_support.py"``)."""
    code = CODE
    method = "QMC"
    probe = "qmc_support1.py"
    runner = "qmc_run.py"

    def support(self, ref, profile):
        native = self.call_probe(ref, profile)
        if native.get("schema") != "support/1":
            raise AdapterError("qmc_suite gave no support/1 answer (a build before main 36d4bfe?)")
        return native

    def run_task(self, req, task, profile):
        return _run_task(self, req, task, profile)


# ---- running (stage U2) -------------------------------------------------------------------------------------------
# qmc-gsse is run once per seed (independent streams), so that each observable has per-seed means: the value is their
# mean, the error their standard error, and ``samples`` keeps them for the joint (Hotelling T^2) test. Defaults suit
# tier 0's small clusters; every one is an option (spin-suite run --option qmc_suite.seeds=16).
DEFAULTS = {"seeds": 8, "sweeps": 50000, "therm": 10000, "bin": 100, "gs_T": 0.02, "spectrum_T": 0.25,
            "gfmc_walkers": 1024, "gfmc_n_eq": 100, "gfmc_n_meas": 400, "timeout_s": 3600}
# ground_engine (no default): run the ground state with this engine of qmc_suite's answer instead of its first
# choice (e.g. "qmc-gsse" for a sign-free model whose first choice is GFMC), when the answer lets that engine run it


def _seed_stats(runs, key):
    """(per-seed means (n_seeds x n_T), mean, standard error) of column ``key`` over the seeds."""
    import numpy as np
    X = np.array([[np.nan if v is None else v for v in r["mean"][key]] for r in runs], dtype=float)
    n = X.shape[0]
    return X, X.mean(axis=0), (X.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(X.shape[1], np.nan))


def _sector_key(m) -> str:
    """qmc-gsse's column suffix for total S^z = m: "0", "1", "-1", "0.5"."""
    return str(int(m)) if float(m).is_integer() else f"{m:g}"


def read_gsse_thermo(native, task, ctl):
    import numpy as np
    from .. import result as R
    runs = native["runs"]
    T = np.asarray(task.temperatures, dtype=float)
    for r in runs:
        if len(r["T"]) != len(T) or np.max(np.abs(np.asarray(r["T"]) - T)) > 1e-9 * T.max():
            raise AdapterError("qmc-gsse's temperatures differ from the task's")
    est = {"kind": "statistical", "control": ctl}
    obs = []
    for name, key, comp in (("energy_per_site", "E", None), ("heat_capacity", "C", None),
                            ("susceptibility", "chiz", None), ("magnetization", "M", "z")):
        if key not in runs[0]["mean"]:
            continue
        X, mu, se = _seed_stats(runs, key)
        obs.append(R.Observable(name, mu, est, axes={"T": T}, error=se, samples=X, component=comp))
    flags = sorted({f for r in runs for f in r["flags"] if f})
    val = (R.unvalidated("qmc-gsse flags: " + ", ".join(flags)) if flags else
           R.unvalidated("statistical estimate; checked against exact values only in the suite's tier 0"))
    return R.Point(task=task.to_dict(), observables=obs, validation=val, engine="qmc-gsse", parameters=ctl,
                   convergence={"seeds": [r["seed"] for r in runs], "flags": flags,
                                "build": runs[0].get("build"), "gauge": runs[0].get("gauge"),
                                "per_seed_error_E": [r["error"].get("E") for r in runs][:2],
                                "not_given": ["entropy", "free_energy"]})


def read_gsse_spectrum(native, task, ctl, N):
    import numpy as np
    from .. import result as R
    runs = native["runs"]
    sectors = task.sectors
    n_s = len(sectors)
    X = np.full((len(runs), n_s, task.levels), np.nan)
    P = np.full((len(runs), n_s), np.nan)
    for k, s in enumerate(sectors):
        key = _sector_key(s["Sz"])
        Xe, _, _ = _seed_stats(runs, "E" + key)
        X[:, k, 0] = Xe[:, 0] * N
        Pp, _, _ = _seed_stats(runs, "P" + key)
        P[:, k] = Pp[:, 0]
    mu = X.mean(axis=0)
    se = X.std(axis=0, ddof=1) / np.sqrt(len(runs))
    est = {"kind": "statistical", "control": ctl}
    obs = [R.Observable("level_energies", mu, est, error=se, samples=X,
                        axes={"sector": np.arange(n_s), "level": np.arange(task.levels)},
                        note=f"level 0 only: N x qmc-gsse's E<m>, the thermal energy inside sector m at T = "
                             f"{ctl['T']:g} (-> the sector's lowest level as T -> 0); higher levels not given")]
    return R.Point(task=task.to_dict(), observables=obs, engine="qmc-gsse", parameters=ctl,
                   validation=R.unvalidated(f"finite-temperature estimate (T = {ctl['T']:g}) of each sector's lowest "
                                            "level"),
                   convergence={"sector_weights": P.mean(axis=0).tolist(),
                                "flags": sorted({f for r in runs for f in r["flags"] if f})})


def sf_plan(model, wavevectors):
    """Which wavevectors qmc-gsse's moments give S^zz(q) at (pure): those whose phases exp(i q.r_j) are +-1 on every
    site. A uniform q (all +1 or all -1) is <M^2>/N (qmc-gsse's M2); one staggering pattern s_j = +-1 per run is
    <M_s^2>/N with M_s = sum_j s_j S^z_j (qmc-gsse's Ms2, pattern=file:). Returns (kept indices, keys "M2"/"Ms2",
    the pattern or None, {index: why not})."""
    import numpy as np
    from .. import geometry
    P = geometry.phases(model, wavevectors)
    keep, keys, pattern, skipped = [], [], None, {}
    for k, row in enumerate(P):
        if np.max(np.abs(row.imag)) > 1e-9 or np.max(np.abs(np.abs(row.real) - 1.0)) > 1e-9:
            skipped[k] = "the phases exp(i q.r_j) are not all +-1 (qmc-gsse measures uniform and staggered moments)"
            continue
        sgn = np.where(row.real > 0, 1.0, -1.0)
        if np.all(sgn == sgn[0]):
            keep.append(k)
            keys.append("M2")
        elif pattern is None or np.all(sgn == pattern) or np.all(sgn == -pattern):
            pattern = sgn if pattern is None else pattern
            keep.append(k)
            keys.append("Ms2")
        else:
            skipped[k] = "a second staggering pattern (one qmc-gsse run measures one)"
    return keep, keys, (None if pattern is None else pattern.tolist()), skipped


def read_gsse_ground(native, task, ctl, N, sf=None):
    """The low-temperature ground-state point; ``sf`` = (kept indices, keys) from ``sf_plan`` adds S^zz(q) at the kept
    wavevectors from the per-seed means of M2 / Ms2 (both per site: <M^2>/N, <M_s^2>/N)."""
    import numpy as np
    from .. import result as R
    runs = native["runs"]
    key = "E" if task.sector is None else "E" + _sector_key(task.sector["Sz"])
    X, mu, se = _seed_stats(runs, key)
    est = {"kind": "statistical", "control": ctl}
    obs = [R.Observable("energy_per_site", float(mu[0]), est, error=float(se[0]), samples=X[:, 0],
                        note=f"qmc-gsse {key} at T = {ctl['T']:g}: the ground state as the low-temperature limit")]
    not_given = [o for o in task.observables if o not in ("energy", "structure_factor")]
    conv = {"flags": sorted({f for r in runs for f in r["flags"] if f})}
    if sf is not None and "structure_factor" in task.observables:
        keep, keys = sf
        if task.sector is not None:
            raise AdapterError("S^zz(q) is read from the whole ensemble; with a sector the adapter asks for none")
        if keep:
            cols = []
            for k in keys:
                if k not in runs[0]["mean"]:
                    raise AdapterError(f"qmc-gsse's record has no {k} (pattern not passed?)")
                cols.append(_seed_stats(runs, k)[0][:, 0])
            S = np.stack(cols, axis=1)                                  # seeds x kept wavevectors
            qs = np.asarray(task.wavevectors, dtype=float)[keep]
            obs.append(R.Observable("structure_factor", S.mean(axis=0), est, component="zz", axes={"q": qs},
                                    error=S.std(axis=0, ddof=1) / np.sqrt(S.shape[0]), samples=S,
                                    note=f"qmc-gsse M2 (uniform q) and Ms2 (staggered q) at T = {ctl['T']:g}: "
                                         "S^zz(q) = <|sum_j exp(i q.r_j) S^z_j|^2>/N for phases +-1"))
        conv["structure_factor_wavevectors"] = {"given": keep, "keys": keys}
        if len(keep) < len(task.wavevectors):
            not_given.append("structure_factor at wavevectors " +
                             str([i for i in range(len(task.wavevectors)) if i not in keep]))
    conv["not_given"] = not_given
    return R.Point(task=task.to_dict(), observables=obs, engine="qmc-gsse", parameters=ctl,
                   validation=R.unvalidated(f"low-temperature estimate at T = {ctl['T']:g}; the gap is not checked"),
                   convergence=conv)


def read_gfmc(native, task, ctl, N, approximation):
    from .. import result as R
    g = native["gfmc"]
    row = max(g["E"], key=lambda r: r["L"])
    kind = "variational_upper_bound" if approximation else "statistical"
    obs = [R.Observable("energy_per_site", row["E"] / N, {"kind": kind, "control": {**ctl, "L": row["L"]}},
                        error=row["err"] / N if row.get("err") is not None else None,
                        note="GFMC total energy / N at the longest window L (20-block jackknife error)")]
    flags = list(g.get("flags") or [])
    return R.Point(task=task.to_dict(), observables=obs, engine="gfmc", parameters=ctl,
                   validation=(R.unvalidated("GFMC flags: " + ", ".join(flags)) if flags else
                               R.unvalidated("one GFMC run; population bias not checked against more walkers")),
                   convergence={"E_by_L": g["E"], "flags": flags, "estimate_kind": g.get("estimate_kind"),
                                "seconds": g.get("seconds"), "gauge": g.get("gauge"),
                                "not_given": [o for o in task.observables if o != "energy"]})


def _run_task(self, req, task, profile):
    from .base import NotRun
    o = {**DEFAULTS, **req.options}
    N = req.ref.model.N
    ts = req.answer.tasks[task.name]
    base = {"model": req.ref.path, "cluster": req.ref.cluster, "task": task.to_dict(),
            "seeds": list(range(1, int(o["seeds"]) + 1)), "sweeps": int(o["sweeps"]), "therm": int(o["therm"]),
            "bin": int(o["bin"])}
    ctl = {"error_from": f"{int(o['seeds'])} independent seeds", "sweeps": int(o["sweeps"]),
           "therm": int(o["therm"])}
    if task.name == "thermodynamics":
        nat = self.call_runner(req, task, profile, {**base, "mode": "gsse", "T": list(task.temperatures),
                                                    "sectors": None}, "qmc-thermodynamics", timeout_s=o["timeout_s"])
        return read_gsse_thermo(nat, task, ctl)
    if task.name == "spectrum":
        if task.sectors is None or any(set(s) != {"Sz"} for s in task.sectors):
            raise NotRun("qmc-gsse resolves total-S^z sectors only; the task must list them")
        T = float(o["spectrum_T"])
        nat = self.call_runner(req, task, profile, {**base, "mode": "gsse", "T": [T],
                                                    "sectors": [s["Sz"] for s in task.sectors]},
                               "qmc-spectrum", timeout_s=o["timeout_s"])
        return read_gsse_spectrum(nat, task, {**ctl, "T": T}, N)
    if task.name == "ground_state":
        if task.sector is not None and set(task.sector) != {"Sz"}:
            raise NotRun("qmc_suite resolves total-S^z sectors only")
        engine = ts.engine
        forced = o.get("ground_engine")
        if forced and forced != engine:
            v = (ts.engines or {}).get(forced) or {}
            if not v.get("can"):
                raise NotRun(f"option ground_engine={forced}: qmc_suite's answer does not let that engine run this "
                             f"model ({v.get('reason', 'not listed')})")
            engine = forced
        if engine == "gfmc":
            import spin_model
            if ts.approximation:
                raise NotRun("fixed-node GFMC needs a node guide; the adapter passes none in this stage")
            cons = bool(spin_model.checks.conserves_sz(req.ref.model))
            if task.sector is not None and abs(task.sector["Sz"]) > 1e-12:
                raise NotRun("GFMC's walkers start at S^z = 0 (the adapter passes no other sector)")
            if task.sector is None and cons:
                raise NotRun("GFMC finds the lowest level of the S^z = 0 sector of an S^z-conserving model: give the "
                             "task sector {'Sz': 0}")
            g = {"walkers": int(o["gfmc_walkers"]), "n_eq": int(o["gfmc_n_eq"]), "n_meas": int(o["gfmc_n_meas"]),
                 "seed": 1}
            nat = self.call_runner(req, task, profile, {**base, "mode": "gfmc", "gfmc": g}, "qmc-ground_state",
                                   timeout_s=o["timeout_s"])
            return read_gfmc(nat, task, g, N, ts.approximation)
        if engine == "qmc-gsse":
            T = float(o["gs_T"])
            r = {**base, "mode": "gsse", "T": [T], "sectors": None if task.sector is None else [task.sector["Sz"]]}
            sf = None
            if "structure_factor" in task.observables:
                if task.sector is not None:
                    raise NotRun("S^zz(q) is read from qmc-gsse's whole ensemble: ask for the structure factor without "
                                 "a sector")
                keep, keys, pattern, _ = sf_plan(req.ref.model, task.wavevectors)
                sf = (keep, keys)
                if pattern is not None:
                    from pathlib import Path
                    d = Path(req.workdir) / "qmc-ground_state"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "pattern.txt").write_text("\n".join(f"{x:g}" for x in pattern) + "\n")
                    r["pattern"] = f"file:{(d / 'pattern.txt').resolve()}"
            nat = self.call_runner(req, task, profile, r, "qmc-ground_state", timeout_s=o["timeout_s"])
            pt = read_gsse_ground(nat, task, {**ctl, "T": T}, N, sf=sf)
            if forced:
                pt.approximation = LOW_T + f" (option ground_engine=qmc-gsse, at T = {T:g})"
            return pt
        raise NotRun(f"the ground state by {engine} is not passed to qmc_suite in this stage")
    raise NotRun(f"qmc_suite has no {task.name}")
