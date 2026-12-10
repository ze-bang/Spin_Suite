"""Compare the methods' answers to one request (``spin-suite compare``; docs/compare.md).

    from spin_suite import compare
    cmp = compare.compare(["res/xxz-dmrg_suite.h5", "res/xxz-qmc_suite.h5", "res/xxz-reference.h5"], ref=model_ref)
    cmp.write("res/xxz-compare")       # -> xxz-compare.csv, .json, .png

Results are grouped by model hash and task (name and parameters); within a group every observable is lined up
with the exact answer (the reference ED's file), point by point along its axes. The verdict of each method's
observable:
- ``agree`` / ``DISAGREE``: within / beyond the method's tolerance (``TOLERANCES``; statistical estimators by a
  Hotelling T^2 test over the per-seed means, as qmc_suite does, or a z test without samples);
- ``not compared``: no exact answer, a different control (kernel, temperature) the reference could not match,
  a degenerate ground state (correlations are not unique), or outside the method's stated window (NLCE at low T, or
  on a reference cluster too small to stand for the infinite lattice at high T: ``NLCE_MIN_WINDING``).
A truncated estimator with an ``error`` (the change from a partner run at a coarser setting) is compared within
max(tolerance, ``PARTNER_FACTOR`` x that change).
When the method's estimator names a broadening kernel (dynamics) or a temperature (a finite-T estimate of a level),
the exact answer is recomputed with the same kernel or temperature (``ref``, the ModelRef, is needed for that).
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import result as R

# ---- tolerances (docs/compare.md; tier 0) -----------------------------------------------------------------------
# absolute, in the observable's units, for non-statistical estimators: (method, observable) -> tol; "*" = any method
TOLERANCES = {
    ("*", "energy_per_site"): 1e-9,
    ("*", "gap"): 1e-7,
    ("*", "level_energies"): 1e-7,
    ("*", "sector_gap"): 1e-7,
    ("*", "spin_correlation"): 1e-6,
    ("*", "structure_factor"): 1e-6,
    ("*", "magnetization"): 1e-6,
    ("*", "local_magnetization"): 1e-6,
    ("*", "local_expectation"): 1e-5,
    ("*", "two_time_correlator"): 1e-5,
    # DMRG purification at one bond dimension and step: per-site thermodynamics
    ("DMRG", "energy_per_site@T"): 1e-5, ("DMRG", "entropy"): 1e-5, ("DMRG", "free_energy"): 1e-5,
    ("DMRG", "heat_capacity"): 1e-4, ("DMRG", "magnetization@T"): 1e-5,
}
DSF_REL = 2e-3                # dynamical structure factor: |diff| <= DSF_REL * max |S_exact| over the frequency grid
NLCE_T_MIN = 16.0             # NLCE vs ED of a finite cluster: only where T >= NLCE_T_MIN * J (J the coupling scale)
NLCE_RTOL = {"energy_per_site": 1e-3, "free_energy": 1e-3, "heat_capacity": 1e-2, "entropy": 1e-3}
# NLCE gives the infinite lattice; the reference ED a finite cluster, which equals the infinite lattice at high T only
# through the cumulant of H of order k - 1, k the number of terms it takes to wrap around the cluster
# (geometry.winding_bound): the first finite-size term is relative order (J/T)^(k-2) in e(T). NLCE is compared only on
# clusters periodic in every direction with k >= NLCE_MIN_WINDING (then that term is below NLCE_RTOL at T >= 16 J).
NLCE_MIN_WINDING = 5
# a truncated estimator that gives an error (the change from its partner run at a coarser setting, e.g. half the bond
# dimension) is compared within max(tolerance, PARTNER_FACTOR x that change): PARTNER_FACTOR x the change bounds the
# run's remaining error when that error is at most 1/1.5 of the partner's (errors of one sign, falling with the setting)
PARTNER_FACTOR = 2.0
P_MIN, Z_MAX = 1e-4, 5.0      # statistical: agree when Hotelling p >= P_MIN and every |z| <= Z_MAX


def tolerance(method: str, name: str, thermal: bool) -> float:
    for key in ((method, f"{name}@T" if thermal else name), (method, name), ("*", name)):
        if key in TOLERANCES:
            return TOLERANCES[key]
    return 1e-6


def coupling_scale(model) -> float:
    """J: the largest |coefficient| of H's canonical terms times the largest S^2 (the energy scale of tolerances)."""
    terms, _ = model.canonical()
    S = max(model.twoS) / 2
    return max([abs(c) for c, ops in terms] or [1.0]) * max(S * S, S)


# ---- statistics ---------------------------------------------------------------------------------------------------
def hotelling(X, ref, atol: float = 0.0) -> dict:
    """Hotelling T^2 of per-seed means X (n x k) against exact values ref (k). A column with zero variance (every
    seed gave the same value, e.g. S^zz(q = 0) = 0 in a singlet) has no error bar: it is compared as an exact value,
    within ``atol`` (the observable's tolerance for exact estimators, which absorbs the reference's rounding), and
    dropped from the test; z is 0 for it when within atol, inf otherwise. {tsq, p, k, n, z}: z the per-column
    (mean - ref) / standard error."""
    from scipy import stats
    X = np.asarray(X, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
        ref = ref.reshape(1)
    n = X.shape[0]
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    flat_ok = np.abs(mu - ref) <= atol
    z = np.where(sd > 0, (mu - ref) / np.where(sd > 0, sd / math.sqrt(n), 1.0), np.where(flat_ok, 0.0, np.inf))
    live = sd > 0
    k = int(live.sum())
    out = {"n": n, "k": k, "flat": int(X.shape[1] - k), "flat_ok": bool(np.all(flat_ok[~live])), "z": z.tolist(),
           "tsq": float("nan"), "p": float("nan")}
    if k == 0:
        out["p"] = 1.0 if np.all(flat_ok) else 0.0
        return out
    if n <= k:
        out["p"] = float(2 * stats.norm.sf(np.max(np.abs(z[live]))) * k)     # Bonferroni over z tests
        out["note"] = f"n = {n} seeds <= k = {k}: Bonferroni z tests instead of Hotelling"
        return out
    d = (mu - ref)[live]
    Sm = np.atleast_2d(np.cov(X[:, live], rowvar=False))
    tsq = float(n * d @ np.linalg.solve(Sm, d))
    F = (n - k) / (k * (n - 1)) * tsq
    out["tsq"], out["p"] = tsq, float(stats.f.sf(F, k, n - k))
    return out


# ---- the comparison -----------------------------------------------------------------------------------------------
@dataclass
class Row:
    model: str
    hash: str
    task: str
    observable: str
    method: str
    code: str
    estimator: str
    verdict: str
    detail: str
    max_abs_diff: float = float("nan")
    tolerance: float = float("nan")
    p: float = float("nan")
    n_points: int = 0


@dataclass
class Comparison:
    rows: list = field(default_factory=list)
    series: list = field(default_factory=list)      # for the figure: (group, observable, method, x, y, err, is_ref)

    def counts(self) -> dict:
        c = {}
        for r in self.rows:
            c[r.verdict] = c.get(r.verdict, 0) + 1
        return c

    def write(self, stem) -> dict:
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        cols = list(Row.__dataclass_fields__)
        with open(f"{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in self.rows:
                w.writerow([getattr(r, c) for c in cols])
        Path(f"{stem}.json").write_text(json.dumps({"rows": [r.__dict__ for r in self.rows],
                                                    "counts": self.counts()}, indent=1, default=float))
        out = {"csv": f"{stem}.csv", "json": f"{stem}.json"}
        fig = figure(self, f"{stem}.png")
        if fig:
            out["png"] = fig
        return out

    def table(self) -> str:
        lines = [f"{'task':<15} {'observable':<34} {'method':<22} {'verdict':<13} detail"]
        for r in self.rows:
            lines.append(f"{r.task:<15} {r.observable:<34} {r.method[:22]:<22} {r.verdict:<13} {r.detail}")
        return "\n".join(lines)


def _load(x):
    return x if isinstance(x, R.Result) else R.read(x)


def _task_key(pt) -> str:
    return json.dumps(pt.task, sort_keys=True)


def compare(results, ref=None) -> Comparison:
    """Compare every method's points with the reference ED's, per model hash and task. ``results``: paths or
    Results (one of them the reference's, method "reference ED"); ``ref``: the ModelRef, to recompute exact answers
    for a method's own kernel or temperature."""
    res = [_load(x) for x in results]
    cmp = Comparison()
    by_hash = {}
    for r in res:
        by_hash.setdefault(r.model["hash"], []).append(r)
    for h, rs in by_hash.items():
        refs = [r for r in rs if r.run["method"] == "reference ED"]
        ref_pts = {_task_key(p): p for r in refs for p in r.points}
        model_ok = ref is not None and ref.hash == h
        for r in rs:
            if r.run["method"] == "reference ED":
                for p in r.points:
                    for o in p.observables:
                        cmp.series.append((f"{r.model['name']}|{p.task['task']}", o.key, "exact (reference ED)",
                                           o, True))
                continue
            for p in r.points:
                rp = ref_pts.get(_task_key(p))
                for o in p.observables:
                    row = _compare_obs(r, p, o, rp, ref if model_ok else None)
                    cmp.rows.append(row)
                    cmp.series.append((f"{r.model['name']}|{p.task['task']}", o.key, f"{r.run['method']} "
                                       f"({r.run['code']})", o, False))
    return cmp


def _row(res, pt, ob, verdict, detail, **kw) -> Row:
    return Row(model=res.model["name"], hash=res.model["hash"][:12], task=pt.task["task"], observable=ob.key,
               method=res.run["method"], code=res.run["code"], estimator=ob.estimator["kind"], verdict=verdict,
               detail=detail, **kw)


def _exact_for(r, p, o, rp, ref):
    """The exact observable to compare ``o`` with: from the reference point, or recomputed for o's own kernel or
    temperature; (Observable or None, why not)."""
    from . import reference as refmod
    from . import tasks as T
    ctl = o.estimator.get("control") or {}
    task = T.from_dict(p.task)
    if o.name == "dynamical_structure_factor" and "kernel" in ctl:
        if ref is None:
            return None, "the method's kernel differs from the reference file's; no model to recompute"
        try:
            obs, _ = refmod.dynamics(ref.model, task, kernel=ctl["kernel"])
        except refmod.ReferenceError as e:
            return None, str(e)
        return next((x for x in obs if x.key == o.key), None), "component not in the reference"
    if o.name == "level_energies" and "T" in ctl:
        if ref is None:
            return None, "a finite-temperature level estimate needs the model to compute the exact sector energies"
        try:
            return refmod.sector_thermal_energies(ref.model, task, float(ctl["T"])), ""
        except refmod.ReferenceError as e:
            return None, str(e)
    if rp is None:
        return None, "no reference point for this task"
    for x in rp.observables:
        if x.key == o.key:
            return x, ""
    return None, "the reference has no such observable"


def _compare_obs(r, p, o, rp, ref) -> Row:
    ex, why = _exact_for(r, p, o, rp, ref)
    if ex is None:
        return _row(r, p, o, "not compared", why)
    if o.name in ("spin_correlation", "structure_factor", "magnetization", "local_magnetization") and \
            p.task["task"] == "ground_state" and rp is not None and rp.convergence.get("degeneracy", 1) > 1:
        return _row(r, p, o, "not compared",
                    f"degenerate ground state ({rp.convergence['degeneracy']} states): correlations are not unique")
    v = np.asarray(o.value)
    e = np.asarray(ex.value)
    # align along shared axes: same coordinates required (to 1e-9), else compare on the common ones
    sel_m, sel_e, why = _align(o, ex)
    if sel_m is None:
        return _row(r, p, o, "not compared", why)
    v, e = np.atleast_1d(v[sel_m]), np.atleast_1d(e[sel_e])
    thermal = "T" in o.axes
    if r.run["method"] == "NLCE":
        if ref is None:
            return _row(r, p, o, "not compared", "NLCE needs the model's coupling scale (no model given)")
        lw, lw_why = _winding(ref)
        if lw is None or lw < NLCE_MIN_WINDING:
            return _row(r, p, o, "not compared",
                        f"the reference cluster stands for the infinite lattice only to low order in J/T: {lw_why}"
                        + ("" if lw is None else f" (NLCE is compared when it is >= {NLCE_MIN_WINDING})"))
        J = coupling_scale(ref.model)
        Tm = np.asarray(o.axes["T"])[sel_m[0]] if isinstance(sel_m, tuple) else np.asarray(o.axes["T"])
        hi = Tm >= NLCE_T_MIN * J
        if not np.any(hi):
            return _row(r, p, o, "not compared", f"no temperature >= {NLCE_T_MIN:g} J (NLCE's high-T window)")
        rt = NLCE_RTOL.get(o.name)
        if rt is None:
            return _row(r, p, o, "not compared", "no NLCE tolerance for this observable")
        d = np.abs(v[hi] - e[hi])
        tol = rt * np.abs(e[hi]) + 1e-12
        ok = bool(np.all(d <= tol))
        return _row(r, p, o, "agree" if ok else "DISAGREE",
                    f"T >= {NLCE_T_MIN:g} J ({int(hi.sum())} temperatures): max |diff| {d.max():.2e}, "
                    f"max rel {np.max(d / np.maximum(np.abs(e[hi]), 1e-300)):.2e} (tol rel {rt:g})",
                    max_abs_diff=float(d.max()), tolerance=float(rt), n_points=int(hi.sum()))
    finite = np.isfinite(v) & np.isfinite(e)
    if not np.any(finite):
        return _row(r, p, o, "not compared", "no finite values to compare")
    kind = o.estimator["kind"]
    if kind == "statistical":
        if o.samples is not None:
            X = np.asarray(o.samples)[(slice(None),) + (sel_m if isinstance(sel_m, tuple) else ())]
            X = X.reshape(X.shape[0], -1)[:, finite.ravel()]
            atol = tolerance(r.run["method"], o.name, thermal)
            hz = hotelling(X, e[finite].ravel(), atol=atol)
            zmax = float(np.max(np.abs(hz["z"]))) if hz["z"] else 0.0
            ok = hz["p"] >= P_MIN and zmax <= Z_MAX
            flat = (f"; {hz['flat']} without spread over the seeds, compared as exact values (tol {atol:.1e}): "
                    + ("equal" if hz["flat_ok"] else "DIFFERENT")) if hz["flat"] else ""
            return _row(r, p, o, "agree" if ok else "DISAGREE",
                        f"Hotelling T^2 = {hz['tsq']:.3g}, p = {hz['p']:.3g}, max |z| = {zmax:.2f} over "
                        f"{hz['k']} values, {hz['n']} seeds" + (f" ({hz['note']})" if "note" in hz else "") + flat,
                        max_abs_diff=float(np.max(np.abs(v[finite] - e[finite]))), p=float(hz["p"]),
                        n_points=int(finite.sum()))
        err = np.atleast_1d(np.asarray(o.error)[sel_m]) if o.error is not None else None
        if err is None or not np.all(np.isfinite(err[finite])) or np.any(err[finite] <= 0):
            return _row(r, p, o, "not compared", "statistical estimate without samples or error bars")
        z = np.abs(v[finite] - e[finite]) / err[finite]
        ok = float(z.max()) <= Z_MAX
        return _row(r, p, o, "agree" if ok else "DISAGREE", f"max |z| = {z.max():.2f} (no samples: z test)",
                    max_abs_diff=float(np.max(np.abs(v[finite] - e[finite]))), n_points=int(finite.sum()))
    d = np.abs(v[finite] - e[finite])
    if o.name == "dynamical_structure_factor":
        tol = DSF_REL * float(np.max(np.abs(e[finite])))
    else:
        tol = tolerance(r.run["method"], o.name, thermal)
    tols = np.full(d.shape, tol)
    how = f"tol {tol:.1e}"
    if kind == "truncated" and o.error is not None:
        err = np.atleast_1d(np.asarray(o.error, dtype=float)[sel_m])[finite]
        if np.all(np.isfinite(err)):
            tols = np.maximum(tol, PARTNER_FACTOR * np.abs(err))
            how = (f"tol max({tol:.1e}, {PARTNER_FACTOR:g} x the change from the partner run, up to "
                   f"{PARTNER_FACTOR * np.abs(err).max():.1e})")
    ok = bool(np.all(d <= tols))
    if kind == "variational_upper_bound" and o.name == "energy_per_site":
        below = v[finite] - e[finite] < -tol
        if np.any(below):
            ok = False
    return _row(r, p, o, "agree" if ok else "DISAGREE", f"max |diff| {d.max():.2e} ({how})",
                max_abs_diff=float(d.max()), tolerance=float(np.max(tols)), n_points=int(finite.sum()))


_WINDING = {}


def _winding(ref) -> tuple:
    """geometry.winding_bound of the reference's model and cluster (cached per model file and cluster)."""
    from . import geometry
    key = (ref.path, json.dumps(ref.cluster, sort_keys=True))
    if key not in _WINDING:
        try:
            _WINDING[key] = geometry.winding_bound(ref.path, ref.cluster)
        except Exception as e:  # noqa: BLE001 - no bound: not compared, with the reason
            _WINDING[key] = (None, f"no winding bound ({type(e).__name__}: {e})")
    return _WINDING[key]


def _align(o, ex):
    """Index tuples selecting the common grid of two observables with the same axis names (coordinates equal to
    1e-9), or (None, None, why)."""
    if list(o.axes) != list(ex.axes):
        return None, None, f"axes differ: {list(o.axes)} vs {list(ex.axes)}"
    sm, se = [], []
    for a in o.axes:
        x, y = np.asarray(o.axes[a], dtype=float), np.asarray(ex.axes[a], dtype=float)
        if x.ndim == 1:
            im = [i for i, xv in enumerate(x) if np.any(np.abs(y - xv) <= 1e-9 * max(1.0, abs(xv)))]
            ie = [int(np.argmin(np.abs(y - x[i]))) for i in im]
        else:
            im = [i for i in range(len(x)) if np.any(np.all(np.abs(y - x[i]) <= 1e-9, axis=1))]
            ie = [int(np.argmin(np.sum(np.abs(y - x[i]), axis=1))) for i in im]
        if not im:
            return None, None, f"no common {a} values"
        sm.append(im)
        se.append(ie)
    if not sm:
        return (), (), ""
    return np.ix_(*sm), np.ix_(*se), ""


# ---- figure -------------------------------------------------------------------------------------------------------
def figure(cmp: Comparison, path) -> str | None:
    """One figure: a panel per (task, observable) with a 1-D axis or a scalar (the first row of a 2-D observable),
    every method's values with error bars, the exact answer as a black line. None when matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    panels = {}
    for group, key, label, o, is_ref in cmp.series:
        panels.setdefault((group, key), []).append((label, o, is_ref))
    panels = {k: v for k, v in panels.items() if len(v) > 1}
    if not panels:
        return None
    keys = sorted(panels)[:12]
    nc = min(3, len(keys))
    nr = math.ceil(len(keys) / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.6 * nr), squeeze=False)
    for ax, k in zip(axs.ravel(), keys):
        group, key = k
        for i, (label, o, is_ref) in enumerate(panels[k]):
            x, y, err, xlab = _curve(o)
            if is_ref:
                ax.plot(x, y, "k-", lw=1.2, label=label, zorder=1)
            else:
                ax.errorbar(x, y, yerr=err, fmt="o", ms=3.5, capsize=2, label=label, zorder=2 + i, alpha=0.85)
        ax.set_title(f"{group.split('|')[1]}: {key}", fontsize=9)
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel(f"{key} [{panels[k][0][1].units}]", fontsize=8)
        if xlab.startswith("T"):
            ax.set_xscale("log")
        ax.legend(fontsize=6)
        ax.tick_params(labelsize=7)
    for ax in axs.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle(f"{cmp.series[0][0].split('|')[0]}: every method against exact diagonalization", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def _curve(o):
    v = np.asarray(o.value)
    v = v.real if np.iscomplexobj(v) else v
    err = None if o.error is None else np.asarray(o.error)
    if not o.axes:
        return np.array([0.0]), np.atleast_1d(v), None if err is None else np.atleast_1d(err), "(scalar)"
    names = list(o.axes)
    last = names[-1] if names[-1] in ("omega", "T", "t", "level") else names[0]
    k = names.index(last)
    x = np.asarray(o.axes[last], dtype=float)
    idx = tuple(slice(None) if i == k else 0 for i in range(v.ndim))
    desc = {"T": "T, temperature [E]", "omega": "omega, frequency [E]", "t": "t, time [1/E]",
            "level": "level index", "sector": "sector index", "q": "wavevector index", "i": "site i",
            "site": "site"}.get(last, last)
    if x.ndim > 1:
        x = np.arange(len(x))
    return x, v[idx], None if err is None else err[idx], desc
