"""Cross-method checks beyond exact diagonalization (tier 1; docs/tier1.md): one method's answer against another's,
where physics says they must agree, and side-by-side tables and figures of every method (``spin-suite crosscheck``).

The checks are declared in the campaign file before the runs (``[[checks]]``), each with its physics reason:

    [[checks]]
    id = "sq-e0-dmrg-qmc"
    kind = "agree"          # agree: |a - b| within the allowance; bound: a <= b + allowance; show: no verdict
    why = "the same 72-site cylinder: DMRG (variational, bond dimension 1024) and QMC at T = 0.01 J"
    a = {run = "sq-dmrg-gs", observable = "energy_per_site", partner = "sq-dmrg-gs-half"}
    b = {run = "sq-qmc-cyl", observable = "energy_per_site"}
    rtol = 0.0              # an extra relative allowance, for a stated physics limit (finite size)
    atol = 0.0

A side names a run of the campaign (``run``; ``code`` when the run has several), an ``observable`` (and its
``component``), and optionally:
- ``partner``: a run of the same method at a coarser setting (half the bond dimension); the side's systematic error
  is then at least |value - partner's value|;
- ``bulk = [long run, short run]`` instead of ``run``: the per-site value of the bulk, (N_L x_L - N_S x_S) /
  (N_L - N_S), from two lengths of one cylinder (open ends cancel);
- ``window = {T_min, T_max}``: the temperatures to compare;
- ``converged_rtol``: compare only where the side's own error (the change from the previous NLCE order, or from the
  partner run) is at most this fraction of |value| (outside: "not converged", reported, not compared).

Each point's allowance: Z_MAX sqrt(sigma_a^2 + sigma_b^2) + PARTNER_FACTOR (delta_a + delta_b) + rtol max(|a|, |b|)
+ atol, with sigma a statistical standard error and delta a systematic error (truncated estimators: the change from
the partner run or previous order; ``partner`` above). The constants are spin_suite.compare's (Z_MAX = 5,
PARTNER_FACTOR = 2)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import result as R
from .compare import PARTNER_FACTOR, Z_MAX

KINDS = ("agree", "bound", "show")
SIDE_KEYS = ("run", "code", "task", "observable", "component", "partner", "bulk", "window", "converged_rtol", "label")
CHECK_KEYS = ("id", "kind", "why", "a", "b", "rtol", "atol", "title")


class CheckError(ValueError):
    pass


def validate_checks(checks, run_ids) -> list:
    out = []
    ids = set()
    for i, c in enumerate(checks or []):
        where = f"checks[{i}]"
        bad = sorted(set(c) - set(CHECK_KEYS))
        if bad:
            raise CheckError(f"{where}: unknown keys {bad}")
        if not isinstance(c.get("id"), str) or c["id"] in ids:
            raise CheckError(f"{where}: needs a unique id")
        ids.add(c["id"])
        if c.get("kind") not in KINDS:
            raise CheckError(f"{c['id']}: kind must be one of {KINDS}")
        if not isinstance(c.get("why"), str) or not c["why"].strip():
            raise CheckError(f"{c['id']}: every check states why (the physics)")
        for s in ("a", "b"):
            side = c.get(s)
            if not isinstance(side, dict):
                raise CheckError(f"{c['id']}: side {s} missing")
            bad = sorted(set(side) - set(SIDE_KEYS))
            if bad:
                raise CheckError(f"{c['id']}.{s}: unknown keys {bad}")
            if not isinstance(side.get("observable"), str):
                raise CheckError(f"{c['id']}.{s}: no observable")
            runs = list(side.get("bulk") or []) + ([side["run"]] if "run" in side else [])
            if side.get("partner"):
                runs.append(side["partner"])
            if ("run" in side) == ("bulk" in side):
                raise CheckError(f"{c['id']}.{s}: give run or bulk = [long, short]")
            if "bulk" in side and len(side["bulk"]) != 2:
                raise CheckError(f"{c['id']}.{s}: bulk names two runs")
            for r in runs:
                if r not in run_ids:
                    raise CheckError(f"{c['id']}.{s}: no run {r!r} in the campaign")
        out.append(dict(c))
    return out


# ---- reading a side -------------------------------------------------------------------------------------------------
@dataclass
class Series:
    """One side's values along an axis (None: a scalar): value, statistical sigma, systematic delta, and labels."""
    label: str
    axis: str | None
    x: np.ndarray
    v: np.ndarray
    sigma: np.ndarray
    delta: np.ndarray
    units: str = ""
    estimator: str = ""
    note: list = field(default_factory=list)
    mask: np.ndarray | None = None          # points this side allows to be compared
    mask_why: str = ""


def result_files(campaign_dir: Path, run_id: str) -> list:
    return sorted((campaign_dir / "results" / run_id).glob(f"{run_id}-*.h5"))


def _load_result(campaign_dir: Path, run_id: str, code: str | None):
    files = result_files(campaign_dir, run_id)
    if code:
        files = [f for f in files if f.name == f"{run_id}-{code}.h5"]
    if not files:
        raise CheckError(f"run {run_id}: no result file" + (f" for {code}" if code else ""))
    if len(files) > 1:
        raise CheckError(f"run {run_id}: several result files; name the code")
    return R.read(files[0])


def _find_obs(res, name: str, component, task=None):
    for p in res.points:
        if task and p.task.get("task") != task:
            continue
        for o in p.observables:
            if o.name == name and o.component == component:
                return p, o
    raise CheckError(f"{res.run['code']}: no observable {name}" + (f"[{component}]" if component else "")
                     + (f" in its {task} point" if task else ""))


def scalar_like(o) -> bool:
    """No axis, or only a 'config' axis of length 1 (the classical annealing answer's best configuration)."""
    return not o.axes or (list(o.axes) == ["config"] and len(o.axes["config"]) == 1)


def _axis(o):
    if scalar_like(o):
        return None, np.zeros((1, 1))
    if len(o.axes) != 1:
        raise CheckError(f"{o.key}: cross-checks take observables with one axis or none (have {list(o.axes)})")
    (a, x), = o.axes.items()
    x = np.asarray(x, dtype=float)
    return a, (x[:, None] if x.ndim == 1 else x)


def _errors(o, n):
    """(sigma, delta): statistical and systematic errors of an observable, by its estimator kind."""
    kind = o.estimator.get("kind")
    err = np.zeros(n) if o.error is None else np.abs(np.atleast_1d(np.asarray(o.error, dtype=float))).ravel()
    err = np.where(np.isfinite(err), err, np.inf)
    if kind == "statistical":
        return err, np.zeros(n)
    return np.zeros(n), err


def read_side(campaign_dir: Path, side: dict) -> Series:
    comp = side.get("component")
    if "bulk" in side:
        (rl, rs) = side["bulk"]
        sub = {k: v for k, v in side.items() if k not in ("bulk", "partner", "window", "label")}
        sl, ss = read_side(campaign_dir, {**sub, "run": rl}), read_side(campaign_dir, {**sub, "run": rs})
        resl = _load_result(campaign_dir, rl, side.get("code"))
        ress = _load_result(campaign_dir, rs, side.get("code"))
        NL, NS = int(resl.model["N"]), int(ress.model["N"])
        if NL <= NS:
            raise CheckError(f"bulk: the first run must be the longer ({rl}: N = {NL}, {rs}: N = {NS})")
        il, is_ = _match(sl.x, ss.x)
        if not len(il):
            raise CheckError(f"bulk: {rl} and {rs} share no {sl.axis} values")
        f = 1.0 / (NL - NS)
        v = (NL * sl.v[il] - NS * ss.v[is_]) * f
        sig = np.sqrt((NL * sl.sigma[il]) ** 2 + (NS * ss.sigma[is_]) ** 2) * f
        dl = (NL * sl.delta[il] + NS * ss.delta[is_]) * f
        m = None
        if sl.mask is not None or ss.mask is not None:
            ml = sl.mask[il] if sl.mask is not None else np.ones(len(il), bool)
            ms = ss.mask[is_] if ss.mask is not None else np.ones(len(il), bool)
            m = ml & ms
        lab = side.get("label") or f"{sl.label.split(' [')[0]} bulk (N = {NL} minus N = {NS})"
        s = Series(lab, sl.axis, sl.x[il], v, sig, dl, sl.units, sl.estimator,
                   [f"bulk per-site value (N_L x_L - N_S x_S)/(N_L - N_S) from {rl} and {rs}"], m,
                   " / ".join(x for x in (sl.mask_why, ss.mask_why) if x))
        return _window(s, side)
    res = _load_result(campaign_dir, side["run"], side.get("code"))
    p, o = _find_obs(res, side["observable"], comp, side.get("task"))
    axis, x = _axis(o)
    v = np.atleast_1d(np.asarray(o.value, dtype=float)).ravel()
    sig, dl = _errors(o, len(v))
    note = []
    if side.get("partner"):
        pres = _load_result(campaign_dir, side["partner"], side.get("code"))
        _, po = _find_obs(pres, side["observable"], comp, side.get("task"))
        pax, px = _axis(po)
        pv = np.atleast_1d(np.asarray(po.value, dtype=float)).ravel()
        i, j = _match(x, px)
        ch = np.full(len(v), np.inf)
        ch[i] = np.abs(v[i] - pv[j])
        dl = np.maximum(dl, ch)
        pc = (po.estimator.get("control") or {})
        note.append(f"systematic error >= the change from the partner run {side['partner']} ({_ctl(pc)})")
    ctl = o.estimator.get("control") or {}
    lab = side.get("label") or f"{res.run['method']} ({res.run['code']}), {_cluster_text(res.model)}" + \
        (f" [{_ctl(ctl)}]" if ctl else "")
    s = Series(lab, axis, x, v, sig, dl, o.units or "", o.estimator.get("kind", ""), note)
    unknown = ~np.isfinite(sig) | ~np.isfinite(dl)
    if np.any(unknown):                     # an error that is not known is never read as a wide allowance
        s.mask = ~unknown
        s.mask_why = "no finite error (or no partner value)"
    if side.get("converged_rtol") is not None:
        rt = float(side["converged_rtol"])
        err = np.maximum(sig, dl)
        conv = err <= rt * np.abs(v)
        s.mask = conv if s.mask is None else (s.mask & conv)
        why = f"own error > {rt:g} x |value| (not converged)"
        s.mask_why = why if not s.mask_why else f"{s.mask_why}, or {why}"
    return _window(s, side)


def _window(s: Series, side: dict) -> Series:
    w = side.get("window")
    if not w:
        return s
    if s.axis != "T":
        raise CheckError("window applies to the temperature axis")
    T = s.x[:, 0]
    m = np.ones(len(T), bool)
    if "T_min" in w:
        m &= T >= float(w["T_min"]) * (1 - 1e-12)
    if "T_max" in w:
        m &= T <= float(w["T_max"]) * (1 + 1e-12)
    s.mask = m if s.mask is None else (s.mask & m)
    why = f"outside the window {w}"
    s.mask_why = why if not s.mask_why else f"{s.mask_why}, or {why}"
    return s


def _ctl(c: dict) -> str:
    keep = ("chi", "order", "T", "seeds", "evo_chi", "expansion")
    return ", ".join(f"{k} {c[k]}" for k in keep if k in c) or ""


def _cluster_text(model: dict) -> str:
    c = model.get("cluster")
    if not c:
        return f"N = {model['N']}"
    bc = c.get("bc")
    bc = "/".join(bc) if isinstance(bc, list) else bc
    return f"{'x'.join(str(x) for x in c.get('L', []))} {bc}, N = {model['N']}"


def _match(xa, xb, tol=1e-9):
    """Indices of the rows of xa and xb that coincide (to tol, relative)."""
    ia, ib = [], []
    for i, r in enumerate(xa):
        d = np.max(np.abs(xb - r) / np.maximum(1.0, np.abs(r)), axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol:
            ia.append(i)
            ib.append(j)
    return np.array(ia, int), np.array(ib, int)


# ---- one check --------------------------------------------------------------------------------------------------------
@dataclass
class Outcome:
    id: str
    kind: str
    verdict: str            # agree, DISAGREE, holds, VIOLATED, shown, no data, not compared
    detail: str
    why: str
    a: str = ""
    b: str = ""
    observable: str = ""
    n_compared: int = 0
    max_diff: float = float("nan")
    max_ratio: float = float("nan")         # max |diff| / allowance over the compared points
    rows: list = field(default_factory=list)  # (x, a, a_err, b, b_err, allowance, compared?) for the report


def run_check(campaign_dir: Path, c: dict) -> Outcome:
    obs = c["a"]["observable"] + (f"[{c['a']['component']}]" if c["a"].get("component") else "")
    try:
        A = read_side(campaign_dir, c["a"])
        B = read_side(campaign_dir, c["b"])
    except (CheckError, OSError, KeyError, ValueError) as e:
        return Outcome(c["id"], c["kind"], "no data", f"{type(e).__name__}: {e}", c["why"], observable=obs)
    out = Outcome(c["id"], c["kind"], "", "", c["why"], A.label, B.label, obs)
    if A.axis != B.axis:
        out.verdict, out.detail = "no data", f"axes differ: {A.axis} vs {B.axis}"
        return out
    ia, ib = _match(A.x, B.x)
    if not len(ia):
        out.verdict, out.detail = "no data", f"no common {A.axis} values"
        return out
    va, vb = A.v[ia], B.v[ib]
    allow = (Z_MAX * np.sqrt(A.sigma[ia] ** 2 + B.sigma[ib] ** 2) + PARTNER_FACTOR * (A.delta[ia] + B.delta[ib])
             + float(c.get("rtol", 0.0)) * np.maximum(np.abs(va), np.abs(vb)) + float(c.get("atol", 0.0)))
    m = np.isfinite(va) & np.isfinite(vb)
    excluded = []
    for S, idx in ((A, ia), (B, ib)):
        if S.mask is not None:
            if np.any(~S.mask[idx] & m):
                excluded.append(f"{S.label.split(',')[0]}: {S.mask_why}")
            m &= S.mask[idx]
    diff = va - vb
    for k in range(len(ia)):
        x = A.x[ia[k]]
        out.rows.append((x.tolist() if x.size > 1 else float(x[0]), float(va[k]),
                         float(max(A.sigma[ia[k]] * Z_MAX, A.delta[ia[k]] * PARTNER_FACTOR)), float(vb[k]),
                         float(max(B.sigma[ib[k]] * Z_MAX, B.delta[ib[k]] * PARTNER_FACTOR)), float(allow[k]),
                         bool(m[k])))
    if c["kind"] == "show":
        out.verdict = "shown"
        out.detail = (f"{len(ia)} common points; max |a - b| {np.nanmax(np.abs(diff)):.3g} (not judged: "
                      f"{c['why']})")
        return out
    out.n_compared = int(m.sum())
    if not np.any(m):
        out.verdict = "not compared"
        out.detail = "no point inside both sides' windows: " + "; ".join(excluded)
        return out
    d = diff[m]
    al = allow[m]
    if c["kind"] == "agree":
        ok = bool(np.all(np.abs(d) <= al))
        out.verdict = "agree" if ok else "DISAGREE"
        out.max_diff = float(np.max(np.abs(d)))
        out.max_ratio = float(np.max(np.abs(d) / np.where(al > 0, al, np.inf)))
        out.detail = (f"{out.n_compared} points: max |a - b| {out.max_diff:.3g}, at most {out.max_ratio:.2f} x the "
                      f"allowance (largest allowance {al.max():.3g})")
    else:  # bound: a <= b
        ok = bool(np.all(d <= al))
        out.verdict = "holds" if ok else "VIOLATED"
        out.max_diff = float(np.max(d))
        out.detail = f"{out.n_compared} points: max (a - b) {out.max_diff:.3g} (allowance {al.max():.3g})"
    if excluded:
        out.detail += "; excluded: " + "; ".join(excluded)
    return out


# ---- the report ---------------------------------------------------------------------------------------------------------
FAILING = ("DISAGREE", "VIOLATED", "no data")


def run_all(campaign_dir, out=None) -> dict:
    """Every check of the campaign (spec.json's checks), the side-by-side tables, a figure per model, and the
    acceptance: PASS when no check is DISAGREE, VIOLATED or without data and every agree/bound check compared at
    least one point. Writes crosscheck.json, crosscheck.md and <model>.png into ``out`` (default
    <campaign_dir>/report/; another folder re-renders a campaign without replacing the report its after job wrote)."""
    from .provenance import suite_commit
    cd = Path(campaign_dir)
    spec = json.loads((cd / "spec.json").read_text())
    checks = validate_checks(spec.get("checks", []), {r["id"] for r in spec["runs"]})
    outs = [run_check(cd, c) for c in checks]
    rd = Path(out) if out is not None else cd / "report"
    rd.mkdir(parents=True, exist_ok=True)
    runs = _run_table(cd, spec)
    result = "PASS" if not _failing(outs) else "FAIL"
    figs = figures(cd, spec, rd)
    doc = {"campaign": spec["campaign"], "suite": spec.get("suite"), "report_suite": suite_commit(),
           "result": result, "checks": [o.__dict__ for o in outs], "runs": runs, "figures": figs}
    (rd / "crosscheck.json").write_text(json.dumps(doc, indent=1, default=float))
    (rd / "crosscheck.md").write_text(markdown(spec, outs, runs, figs, result, report_suite=doc["report_suite"]))
    return doc


def _run_table(cd: Path, spec: dict) -> list:
    out = []
    for r in spec["runs"]:
        rep_f = cd / "results" / r["id"] / f"{r['id']}.json"
        rep = json.loads(rep_f.read_text()) if rep_f.exists() else None
        row = {"id": r["id"], "model": r.get("model_ref"), "cluster": r["cluster"], "codes": r["codes"],
               "status": "no report (did the job run?)" if rep is None else
               ("ran" if not rep.get("problems") else "problems: " + "; ".join(rep["problems"])[:400]),
               "wall_s": None if rep is None else rep.get("wall_s"), "job": None if rep is None else rep.get("job"),
               "commits": {}}
        for f in result_files(cd, r["id"]):
            try:
                res = R.read(f)
                row["commits"][res.run["code"]] = {"commit": res.run.get("code_commit"),
                                                   "version": res.run.get("code_version"),
                                                   "release_match": (res.run.get("environment") or {}).get(
                                                       "release_match"),
                                                   "hash": res.model["hash"][:16]}
            except Exception as e:  # noqa: BLE001
                row["commits"][f.name] = {"error": str(e)[:200]}
        out.append(row)
    return out


def _fmt(v, e=None):
    if v is None or not np.isfinite(v):
        return "-"
    s = f"{v:.6g}"
    return s + (f" ± {e:.2g}" if e is not None and np.isfinite(e) and e > 0 else "")


def _failing(outs) -> list:
    return [o for o in outs if o.verdict in FAILING or (o.kind != "show" and o.verdict == "not compared")]


def _tally(outs) -> str:
    """': 15 of 15 checks fail (no data 15)' for the report's result line, or '' when none fails."""
    bad = _failing(outs)
    if not bad:
        return ""
    n = {}
    for o in bad:
        n[o.verdict] = n.get(o.verdict, 0) + 1
    return f": {len(bad)} of {len(outs)} checks fail (" + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + ")"


def short_commit(c) -> str:
    """A commit for the Runs table: a bare hex hash cut to 10 characters; anything else (a ``git describe`` string
    such as v1.1-14-g02b8d6f, a short hash) in full, so the hash it carries is never cut off."""
    s = str(c)
    return s[:10] if re.fullmatch(r"[0-9a-f]{11,}", s) else s


def markdown(spec, outs, runs, figs, result, report_suite=None) -> str:
    rs = "" if report_suite in (None, spec.get("suite", {}).get("commit")) else \
        f" (report written by suite {report_suite})"
    L = [f"# Cross-method comparison: campaign {spec['campaign']['name']}", "",
         spec["campaign"].get("description", ""), "",
         f"Suite commit {spec.get('suite', {}).get('commit')}{rs}. Result: **{result}**{_tally(outs)}. PASS needs every "
         "check to have data, none DISAGREE or VIOLATED, and every agree or bound check to compare at least one "
         "point.", "",
         "Units: energies and temperatures in the model's energy unit J (k_B = 1), per site; heat capacity per site "
         "(k_B = 1); S(q) = (1/N) sum_ij exp(i q.(r_i - r_j)) <S^a_i S^a_j>, spin operators (not Pauli), q in "
         "reduced coordinates (q = q_1 b_1 + q_2 b_2).", "",
         "Allowance per point: 5 sqrt(sigma_a^2 + sigma_b^2) (statistical standard errors) + 2 (delta_a + delta_b) "
         "(systematic: change from a partner run or the previous NLCE order) + rtol max(|a|, |b|) (a stated physics "
         "limit, per check). Error columns below show max(5 sigma, 2 delta) of each side.", "",
         "## Checks", "", "| check | kind | observable | a | b | verdict | detail | why |",
         "|---|---|---|---|---|---|---|---|"]
    for o in outs:
        L.append(f"| {o.id} | {o.kind} | {o.observable} | {o.a} | {o.b} | **{o.verdict}** | {o.detail} | {o.why} |")
    for o in outs:
        if not o.rows:
            continue
        L += ["", f"### {o.id}: {o.observable}", "", f"a = {o.a}; b = {o.b}", "",
              "| x | a | a error | b | b error | |a - b| | allowance | compared |", "|---|---|---|---|---|---|---|---|"]
        for x, va, ea, vb, eb, al, cm in o.rows:
            xs = (f"({', '.join(f'{t:.4g}' for t in x)})" if isinstance(x, list) else f"{x:.4g}")
            L.append(f"| {xs} | {_fmt(va)} | {_fmt(ea)} | {_fmt(vb)} | {_fmt(eb)} | {_fmt(abs(va - vb))} | "
                     f"{_fmt(al)} | {'yes' if cm else 'no'} |")
    L += ["", "## Runs", "", "| run | model | cluster | codes | status | wall (s) | job | code commits |",
          "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        cm = "; ".join(f"{k} {short_commit(v.get('commit'))} ({v.get('release_match')})" for k, v in r["commits"].items())
        L.append(f"| {r['id']} | {r['model']} | {json.dumps(r['cluster'])} | {', '.join(r['codes'])} | {r['status']} "
                 f"| {r['wall_s']} | {r['job']} | {cm} |")
    if figs:
        L += ["", "## Figures", ""] + [f"- {Path(f).name}" for f in figs]
    return "\n".join(L) + "\n"


# ---- figures -----------------------------------------------------------------------------------------------------------
FIG_OBS = (("energy per site e [J]", ("energy_per_site", "classical_energy_per_site"), "T"),
           ("heat capacity per site c [k_B]", ("heat_capacity", "classical_heat_capacity"), "T"),
           ("structure factor S(q) (zz) [1]", ("structure_factor",), "q"),
           ("ground-state energy per site e_0 [J]", ("energy_per_site", "classical_energy_per_site"), None))


def drawable(value, error, frac: float = 0.5):
    """Which points of a temperature series the figures draw: those without an error, or whose own error is at most
    ``frac`` of |value|. A series outside its convergence range (NLCE below about 1 J, values up to 1e2-1e3) would
    otherwise set the axis range and flatten every other method (tier 1 r2). The tables keep every point."""
    v = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    ok = np.isfinite(v)
    if error is None:
        return ok
    e = np.atleast_1d(np.asarray(error, dtype=float)).ravel()
    return ok & ~(np.isfinite(e) & (e > frac * np.abs(v)))


def figures(cd: Path, spec: dict, rd: Path) -> list:
    """One figure per model of the campaign: e(T), c(T), S^zz(q) and e_0, every run's values with error bars."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    by_model = {}
    for r in spec["runs"]:
        by_model.setdefault(r.get("model_ref") or Path(r["model"]).stem, []).append(r)
    out = []
    for mname, rs in by_model.items():
        series = {k: [] for k in range(len(FIG_OBS))}
        for r in rs:
            for f in result_files(cd, r["id"]):
                try:
                    res = R.read(f)
                except Exception:  # noqa: BLE001
                    continue
                lab = f"{res.run['method']}, {_cluster_text(res.model)} ({r['id']})"
                for p in res.points:
                    for o in p.observables:
                        for k, (_, names, ax) in enumerate(FIG_OBS):
                            if o.name not in names or (o.component not in (None, "zz")):
                                continue
                            if (ax is None) != scalar_like(o):
                                continue
                            if ax is not None and list(o.axes) != [ax]:
                                continue
                            series[k].append((lab + (" classical" if o.name.startswith("classical") else ""), o))
        panels = [k for k in series if series[k]]
        qlist = []                          # the union of wavevectors on the S(q) panel, in order of appearance
        for _, o in series.get(2, []):
            for q in np.asarray(o.axes["q"], dtype=float):
                if not any(np.allclose(q, u) for u in qlist):
                    qlist.append(q)
        if not panels:
            continue
        fig, axs = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.2), squeeze=False)
        for axp, k in zip(axs[0], panels):
            title, _, ax = FIG_OBS[k]
            for i, (lab, o) in enumerate(series[k]):
                v = np.atleast_1d(np.asarray(o.value, dtype=float)).ravel()
                e = None if o.error is None else np.atleast_1d(np.asarray(o.error, dtype=float)).ravel()
                if ax == "T":
                    x = np.asarray(o.axes["T"], dtype=float)
                    m = drawable(v, e)
                    if not m.all():
                        lab = lab + f" ({int((~m).sum())} points with error > |value|/2 not drawn)"
                        x, v, e = x[m], v[m], (None if e is None else e[m])
                elif ax == "q":
                    x = np.array([next(j for j, u in enumerate(qlist) if np.allclose(q, u))
                                  for q in np.asarray(o.axes["q"], dtype=float)], dtype=float) + 0.08 * i
                else:
                    x = np.array([i], dtype=float)
                axp.errorbar(x, v, yerr=e, fmt="o-" if ax == "T" else "o", ms=3.5, capsize=2, lw=0.8,
                             label=lab, alpha=0.85)
            if ax == "T":
                axp.set_xscale("log")
                axp.set_xlabel("temperature T [J]")
            elif ax == "q":
                axp.set_xticks(range(len(qlist)))
                axp.set_xticklabels([f"({', '.join(f'{t:.3g}' for t in q)})" for q in qlist], fontsize=7)
                axp.set_xlabel("wavevector q (reduced: q1, q2)")
            else:
                axp.set_xticks([])
                axp.set_xlabel("method (see legend)")
            axp.set_ylabel(title)
            axp.legend(fontsize=6)
            axp.tick_params(labelsize=7)
        fig.suptitle(f"{mname}: every method of campaign {spec['campaign']['name']}", fontsize=10)
        fig.tight_layout()
        p = rd / f"{mname}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        out.append(str(p))
    return out


def summary_lines(doc: dict) -> list:
    lines = [f"RESULT check {c['id']}: {c['verdict']} ({c['detail']})" for c in doc["checks"]]
    lines.append(f"RESULT crosscheck: {doc['result']}")
    return lines
