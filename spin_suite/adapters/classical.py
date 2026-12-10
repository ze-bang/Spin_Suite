"""Adapter for Classical_MCMC_Spin: the C++ program ``spin_solver`` (MPI), which runs a spin_model/1 file in its
classical limit (each spin a vector of length S, or sqrt(S(S+1))). Its docs/SPIN_MODEL.md is the reference for what is
read here.

- ``support``: ``spin_solver --support FILE`` prints the code's own support/1 answer (no MPI, no run). The adapter
  passes it on unchanged, except that it adds the model hash when spin_solver refused the file before hashing it.
- ``run_task``: one ``spin_solver`` run per piece of work, each in its own folder ``req.workdir/classical-<task>/<run>``
  with its parameter file ``run.param`` (``key = value`` lines; spin_solver refuses unknown keys) and its output there:
    ground_state           simulated annealing (``sa``), then K fixed-configuration runs (``fixed<k>``: annealing_steps
                           = 0 evaluates the energy of a configuration the suite drew) that check spin_solver's energy
                           function against spin_model's;
    thermodynamics,        parallel tempering (``pt``), one replica per MPI rank on the task's temperatures (they must
    classical_order        form a geometric ladder, as spin_solver builds it); classical_order without temperatures
                           (ground states only) runs the annealing path;
    dynamics               molecular dynamics with S(q, omega) from Langevin-sampled thermal states (``md``).
  spin_solver reads the expanded model (the task's cluster) as an explicit-form file, written by spin_model.

Conventions of spin_solver that the reading depends on (commit 4cad0a0):
- spins_final.txt and initial_spin_config hold one row of three numbers per site, in the site's LOCAL frame;
- energies are per site and include the file's constant ("Energy Density: <e>", trial_summary.txt);
- pt_summary.txt has one row per temperature, coldest first (energy and heat capacity per site, with errors);
- the cell is the whole cluster (cell vectors = the cluster periods), so dssf_q_points are in units of the cluster's
  reciprocal vectors; dssf.h5 holds S^{ab}(q, w) = (1/2 pi) int dt e^{iwt} <A^a_q(t) A^b_q(0)*>,
  A_q = N^{-1/2} sum_i e^{-i q.r_i} S_i with GLOBAL-frame spins. The adapter asks for -q, which turns spin_solver's
  phase convention into the vocabulary's exp(+i q.(r_i - r_j)).

The read_* and parse_* functions are pure (text or arrays in, records or a Point out) and are unit-tested without the
code (tests/test_adapter_classical.py). The only physics the suite computes here is a check: spin_model's classical
energy of the configurations spin_solver evaluated."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import spin_model

from .. import geometry as geo
from .. import profile as prof
from .. import result as R
from .base import Adapter, AdapterError, NotRun

CODE = "Classical_MCMC_Spin"
TIMEOUT_S = 1800.0
# spin_solver's own approximation sentences (support_query.cpp), per model_spin_length
APPROX = {"S": "classical limit (spins as vectors of length S)",
          "quantum": "classical limit (spins as vectors of length √(S(S+1)))"}
FIXED_SEED = 20261209            # fixed configuration k is drawn with numpy default_rng(FIXED_SEED + k)
ENERGY_RTOL = 1e-12              # spin_solver's energy vs spin_model's, relative to max(1, |e|)
LADDER_RTOL = 1e-9               # task temperatures vs spin_solver's geometric ladder (pt_summary prints 10 digits)
SUM_RULE_RTOL = 0.02             # int dw S(q, w) vs S(q)
PT_BASE_COLUMNS = ("k", "T", "e", "de", "c", "dc", "tau_int_E[steps]", "n_samples", "acc_local", "sigma", "f_up")
SPIN_INDEX = {"xx": 0, "yy": 1, "zz": 2}
NO_TASK = {
    "spectrum": "spin_solver has no quantum energy levels: it treats every spin as a classical vector",
    "quench": "spin_solver has no quantum time evolution: its dynamics is classical Landau-Lifshitz precession",
}


# ---- small pure helpers ---------------------------------------------------------------------------------------------
def spin_lengths(model, length: str = "S") -> np.ndarray:
    """l_i per site: S_i (``length="S"``) or sqrt(S_i (S_i + 1)) (``"quantum"``), as spin_model.classical."""
    S = np.array([t / 2 for t in model.twoS], dtype=float)
    if length == "S":
        return S
    if length == "quantum":
        return np.sqrt(S * (S + 1))
    raise ValueError(f"spin length must be 'S' or 'quantum', not {length!r}")


def energy_scale(model, length: str = "S") -> float:
    """J: the largest single-term energy of the classical limit, max_t |c_t| prod_(factors) l_s (identity factors
    count 1), e.g. |J| S^2 for an exchange J S_i . S_j. It sets the default temperatures and times, so that they
    follow the model's energy unit; 1 for a model without terms."""
    lv = spin_lengths(model, length)
    J = 0.0
    for c, ops in model.terms:
        x = abs(complex(c))
        for o, s in ops:
            if o != "Id":
                x *= lv[int(s) % model.N]
        J = max(J, x)
    return float(J) if J > 0 else 1.0


def has_frames(model) -> bool:
    """True when some site's frame is not the identity (its spin components are not the global ones)."""
    if model.frames is None:
        return False
    return any(not np.allclose(np.asarray(f, dtype=float), np.eye(3), rtol=0, atol=1e-12) for f in model.frames)


def fixed_configuration(n_sites: int, k: int) -> np.ndarray:
    """Fixed configuration k of the energy check: N unit vectors, isotropic, from numpy's default_rng(20261209 + k);
    read by spin_solver as directions in each site's LOCAL frame."""
    v = np.random.default_rng(FIXED_SEED + int(k)).normal(size=(int(n_sites), 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def spins_text(spins) -> str:
    """A configuration as spin_solver reads it (initial_spin_config): one row "x y z" per site, full precision."""
    return "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in np.asarray(spins, dtype=float))


def _fmt(key, v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if not math.isfinite(x):
            raise ValueError(f"{key} = {x}: not a finite number")
        return repr(x)
    if isinstance(v, (list, tuple, np.ndarray)):
        return ",".join(_fmt(key, x) for x in np.asarray(v, dtype=float).ravel())
    s = str(v)
    if "#" in s or "\n" in s or not s.strip():
        raise AdapterError(f"{key} = {s!r}: spin_solver's parameter files cannot hold an empty value, '#' (a "
                           "comment) or a line break")
    return s


def param_text(params: dict) -> str:
    """spin_solver's parameter file: ``key = value`` lines (booleans true/false, floats at full precision, lists
    comma-separated)."""
    return ("# spin_solver parameters, written by spin_suite's Classical_MCMC_Spin adapter\n" +
            "".join(f"{k} = {_fmt(k, v)}\n" for k, v in params.items()))


def _num(tok: str) -> float:
    try:
        return float(tok)
    except ValueError:
        raise AdapterError(f"spin_solver's output has {tok!r} where a number belongs") from None


def _clean(x):
    """JSON-plain copy: numpy to Python, NaN and infinities to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return _clean(x.item())
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


# ---- parsers of spin_solver's output (pure) -------------------------------------------------------------------------
def parse_support(stdout: str, suite_hash: str) -> dict:
    """spin_solver's support/1 document from the stdout of ``spin_solver --support`` (text a profile's setup lines
    print before it is skipped). When spin_solver refused the file before hashing it (model_hash null, every task
    "cannot"), the suite's hash of the file it wrote is added and ``answered_by`` says so; nothing else changes."""
    i = stdout.find('{"schema"')
    i = stdout.find("{") if i < 0 else i
    if i < 0:
        raise AdapterError(f"{CODE}: spin_solver --support printed no JSON document (stdout: {stdout[-300:]!r})")
    try:
        doc, _ = json.JSONDecoder().raw_decode(stdout[i:])
    except json.JSONDecodeError as e:
        raise AdapterError(f"{CODE}: spin_solver --support printed malformed JSON ({e})") from None
    if not isinstance(doc, dict):
        raise AdapterError(f"{CODE}: spin_solver --support printed {type(doc).__name__}, not a JSON object")
    tasks = doc.get("tasks")
    if doc.get("model_hash") is None and isinstance(tasks, dict) and tasks and \
            all(isinstance(t, dict) and not t.get("can") for t in tasks.values()):
        doc["model_hash"] = suite_hash
        doc["answered_by"] = ("native; model_hash added by the spin_suite adapter (spin_solver refused the file "
                              "before hashing it)")
    return doc


def parse_run_info(text: str) -> dict:
    """The ``# key: value`` header lines of output_dir/run_info.txt (git, model_hash, seed, mpi_size, ...)."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("#"):
            continue
        body = line[1:].strip()
        if ":" in body:
            k, v = body.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def parse_trial_summary(text: str) -> list:
    """Rows of output_dir/trial_summary.txt: ``trial  rank  energy_per_site  result`` after '#' header lines."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(None, 3)
        if len(parts) < 3:
            raise AdapterError(f"{CODE}: trial_summary.txt row {line!r} is not 'trial rank energy file'")
        try:
            trial, rank = int(parts[0]), int(parts[1])
        except ValueError:
            raise AdapterError(f"{CODE}: trial_summary.txt row {line!r} is not 'trial rank energy file'") from None
        rows.append({"trial": trial, "rank": rank, "energy_per_site": _num(parts[2]),
                     "file": parts[3].strip() if len(parts) > 3 else ""})
    if not rows:
        raise AdapterError(f"{CODE}: trial_summary.txt lists no trial")
    return rows


def best_trial(rows: list) -> dict:
    """The trial with the lowest finite energy per site."""
    ok = [r for r in rows if math.isfinite(r["energy_per_site"])]
    if not ok:
        raise AdapterError(f"{CODE}: no trial of trial_summary.txt has a finite energy")
    return min(ok, key=lambda r: (r["energy_per_site"], r["trial"]))


def parse_final_energy(text: str) -> float:
    """The energy per site in sample_<k>/final_energy.txt ("Energy Density: <e>")."""
    m = re.search(r"Energy Density:\s*(\S+)", text)
    if not m:
        raise AdapterError(f"{CODE}: final_energy.txt has no 'Energy Density:' line ({text[:200]!r})")
    return _num(m.group(1))


def parse_spins(text: str, n_sites: int) -> np.ndarray:
    """(N, 3) array from a spin file of spin_solver (one row per site, '#' comments allowed)."""
    rows = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            rows.append([_num(x) for x in s.split()])
    if len(rows) != n_sites or any(len(r) != 3 for r in rows):
        raise AdapterError(f"{CODE}: the spin file has {len(rows)} rows (of widths {sorted({len(r) for r in rows})}); "
                           f"{n_sites} rows of 3 numbers expected")
    return np.asarray(rows, dtype=float)


def geometric_ladder(temps, rtol: float = LADDER_RTOL) -> bool:
    """True when ``temps`` (ascending, > 0) is the geometric ladder spin_solver builds between its end points,
    T_k = T_min (T_max / T_min)^(k / (K - 1)), to ``rtol`` relative; two temperatures always are."""
    t = np.asarray(temps, dtype=float)
    if t.ndim != 1 or t.size < 2 or np.any(t <= 0) or np.any(np.diff(t) <= 0):
        return False
    k = np.arange(t.size) / (t.size - 1)
    ideal = t[0] * (t[-1] / t[0]) ** k
    return bool(np.all(np.abs(t - ideal) <= rtol * t))


def match_temperatures(reported, requested, rtol: float = LADDER_RTOL):
    """AdapterError unless spin_solver's temperatures equal the task's (relative ``rtol``)."""
    a, b = np.asarray(reported, dtype=float), np.asarray(requested, dtype=float)
    if a.shape != b.shape or np.any(np.abs(a - b) > rtol * np.abs(b)):
        raise AdapterError(f"{CODE}: spin_solver ran the temperatures {a.tolist()}, not the task's {b.tolist()}")


_PT_INFO = (("replicas", r"replicas (\d+)", int), ("equilibration_steps", r"equilibration (\d+) steps", int),
            ("measurement_steps", r"measurement (\d+) steps", int), ("exchange_every", r"exchange every (\d+)", int),
            ("probe_every", r"probe every (\d+)", int), ("exchange_rounds", r"exchange rounds (\d+)", int),
            ("round_trips", r"round trips (\d+)", int), ("round_trip_rate", r"measured rate (\S+) / round", float),
            ("predicted_round_trip_rate", r"predicted \(Syed et al\. 2022\) (\S+) / round", float),
            ("barrier", r"barrier Lambda (\S+)", float))


def parse_pt_summary(text: str) -> dict:
    """sample_<trial>/pt_summary.txt of parallel tempering (parallel_tempering.h, write_pt_summary_text): '#' header
    lines (replicas, steps, exchange rounds, round trips, acceptance bookkeeping), the column line
    ``# k  T  e  de  c  dc  tau_int_E[steps]  n_samples  acc_local  sigma  f_up`` followed by six columns per order
    parameter (``|m|  d|m|  chi_m  dchi_m  U4_m  dU4_m``), one row per temperature (coldest first), then '#' rows of
    the exchange edges. Returns {column name: array}, plus "columns", "info" and "edges"."""
    header, rows, edges, info, in_edges = None, [], [], {}, False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            toks = body.split()
            if toks[:3] == ["k", "T", "e"]:
                header, in_edges = body, False
            elif toks[:1] == ["edge"]:
                in_edges = True
            elif in_edges and len(toks) == 6:
                try:
                    v = [float(x) for x in toks]
                except ValueError:
                    continue
                edges.append({"edge": int(v[0]), "T_k": v[1], "T_k+1": v[2], "attempts": int(v[3]),
                              "accepts": int(v[4]), "acceptance": v[5]})
            else:
                for key, pat, typ in _PT_INFO:
                    m = re.search(pat, body)
                    if m:
                        try:
                            info[key] = typ(m.group(1))
                        except ValueError:
                            info[key] = m.group(1)
                m = re.search(r"acceptance bookkeeping (\S+)", body)
                if m:
                    info["bookkeeping_consistent"] = m.group(1) == "consistent"
            continue
        rows.append([_num(x) for x in line.split()])
    if header is None:
        raise AdapterError(f"{CODE}: pt_summary.txt has no column line '# k  T  e ...'")
    if not rows:
        raise AdapterError(f"{CODE}: pt_summary.txt has no temperature rows")
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise AdapterError(f"{CODE}: pt_summary.txt rows have different widths {sorted(widths)}")
    ncol = widths.pop()
    names = re.split(r"\s{2,}", header)          # the writer separates columns by two spaces
    if len(names) != ncol:
        names = header.split()
    if len(names) != ncol:
        raise AdapterError(f"{CODE}: pt_summary.txt names {len(names)} columns, its rows have {ncol}")
    if tuple(names[:len(PT_BASE_COLUMNS)]) != PT_BASE_COLUMNS:
        raise AdapterError(f"{CODE}: pt_summary.txt columns {names[:len(PT_BASE_COLUMNS)]} are not "
                           f"{list(PT_BASE_COLUMNS)}")
    a = np.asarray(rows, dtype=float)
    out = {n: a[:, j] for j, n in enumerate(names)}
    if np.any(np.diff(out["T"]) <= 0):
        raise AdapterError(f"{CODE}: pt_summary.txt temperatures are not ascending: {out['T'].tolist()}")
    if "replicas" in info and info["replicas"] != len(rows):
        raise AdapterError(f"{CODE}: pt_summary.txt says {info['replicas']} replicas but has {len(rows)} rows")
    out.update(columns=names, info=info, edges=edges)
    return out


# ---- wavevectors ----------------------------------------------------------------------------------------------------
def t1_cell_vectors(model) -> np.ndarray:
    """(3, 3) rows: spin_solver's cell vectors for the model (spin_model_file.cpp, read_geometry): the cluster periods,
    rows of geometry.cluster.supercell times the primitive vectors, else L_k a_k, the remaining directions unit
    vectors; the identity when the file has no lattice vectors or cluster."""
    g = model.geometry or {}
    vec, cl = g.get("vectors"), g.get("cluster")
    eye = np.eye(3)
    if not isinstance(vec, (list, tuple)) or not 1 <= len(vec) <= 3 or not isinstance(cl, dict):
        return eye
    d = len(vec)
    try:
        a = np.zeros((d, 3))
        for k, v in enumerate(vec):
            if not 1 <= len(v) <= 3:
                return eye
            a[k, :len(v)] = np.asarray(v, dtype=float)
        sc, L = cl.get("supercell"), cl.get("L")
        if isinstance(sc, (list, tuple)) and len(sc) == d:
            M = np.asarray(sc, dtype=float)
            if M.shape != (d, d):
                return eye
            P = list(M @ a)
        elif isinstance(L, (list, tuple)) and len(L) == d:
            P = [float(L[k]) * a[k] for k in range(d)]
        else:
            return eye
    except (TypeError, ValueError):
        return eye
    P += [eye[k] for k in range(d, 3)]
    P = np.asarray(P, dtype=float)
    if not np.all(np.isfinite(P)) or not abs(np.linalg.det(P)) > 1e-12:
        return eye
    return P


def cartesian_wavevectors(model, qs) -> np.ndarray:
    """(n_q, 3) Cartesian q = sum_k q_k b_k (b_k . a_l = 2 pi delta_kl) for reduced wavevectors (docs/tasks.md);
    GeometryError when the model has no lattice vectors and positions."""
    try:
        geo.fractional(model)                                    # GeometryError without positions and vectors
        A = np.asarray(model.geometry["vectors"], dtype=float)  # rows a_k
        B = 2 * np.pi * np.linalg.inv(A).T                      # rows b_k
    except np.linalg.LinAlgError as e:
        raise geo.GeometryError(f"the lattice vectors of {model.name!r} do not span its space ({e})") from None
    d = A.shape[1]
    out = np.zeros((len(qs), 3))
    for k, q in enumerate(qs):
        q = np.asarray(q, dtype=float)
        if q.size > d:
            if np.any(q[d:] != 0):
                raise geo.GeometryError(f"wavevector {list(q)} has {q.size} components for a {d}-dimensional "
                                        "lattice")
            q = q[:d]
        Q = np.zeros(d)
        Q[:q.size] = q
        out[k, :d] = Q @ B
    return out


def t1_q_points(model, qs):
    """(hkl, q_cart): the dssf_q_points to give spin_solver for the task's reduced wavevectors ``qs`` (n_q x 3, in
    units of spin_solver's reciprocal cell vectors), and the Cartesian wavevectors spin_solver should then report in
    dssf.h5. Both are for -q: spin_solver's A_q carries exp(-i q.r_i), so S_T1(-q, w) is the vocabulary's S(q, w)."""
    qc = -cartesian_wavevectors(model, qs)
    hkl = qc @ t1_cell_vectors(model).T / (2 * np.pi)
    return hkl, qc


# ---- readers: spin_solver's output -> Point (pure) ------------------------------------------------------------------
def read_sa(task, trial_summary: str, best_spins: str, fixed: list, *, energy_of, n_sites: int,
            control: dict, parameters: dict | None = None, approximation: str | None = None,
            engine: str = "simulated_annealing", rtol: float = ENERGY_RTOL) -> R.Point:
    """The annealing answer of ground_state (or classical_order without temperatures).

    ``trial_summary``: output_dir/trial_summary.txt; ``best_spins``: spins_final.txt of its lowest trial (local
    frames); ``fixed``: [{"spins_local": N x 3, "energy_per_site": spin_solver's e}] of the fixed-configuration runs;
    ``energy_of(spins_local)``: spin_model's classical energy per site (the check). Validated when spin_solver's
    energies of the fixed configurations and of the annealed one equal spin_model's to ``rtol`` x max(1, |e|)."""
    rows = parse_trial_summary(trial_summary)
    best = best_trial(rows)
    spins = parse_spins(best_spins, n_sites)
    unit = spins / np.linalg.norm(spins, axis=1)[:, None]
    e_best = best["energy_per_site"]

    def dev(e_code, spins_local):
        e_ref = float(energy_of(np.asarray(spins_local, dtype=float)))
        return abs(float(e_code) - e_ref), rtol * max(1.0, abs(e_ref)), e_ref

    checks = [dev(f["energy_per_site"], f["spins_local"]) for f in fixed]
    d_best, tol_best, e_ref_best = dev(e_best, spins)
    bad = [k for k, (d, t, _) in enumerate(checks) if not d <= t]
    energies = [r["energy_per_site"] for r in rows]
    finite = [e for e in energies if math.isfinite(e)]
    spread = max(finite) - min(finite)
    dmax = max([d for d, _, _ in checks], default=0.0)
    n_trials = control.get("trials", len(rows))
    obs = [
        R.Observable("classical_energy_per_site", value=[e_best], axes={"config": [0]},
                     estimator={"kind": "variational_upper_bound", "control": dict(control)},
                     note=f"spin_solver's lowest energy per site over {len(rows)} annealing trials (trial "
                          f"{best['trial']}), the file's constant included"),
        R.Observable("classical_configuration", value=unit[None, :, :],
                     axes={"config": [0], "site": np.arange(n_sites), "xyz": [0, 1, 2]},
                     estimator={"kind": "truncated", "control": dict(control)},
                     note="spin_solver's spins_final.txt of the lowest trial, normalised; each site's own frame"),
    ]
    conv = {"trial_energies_per_site": energies, "best_trial": best["trial"], "trial_energy_spread": spread,
            "fixed_configurations": [{"spins_local": np.asarray(f["spins_local"], dtype=float).tolist(),
                                      "energy_per_site": float(f["energy_per_site"])} for f in fixed],
            "energy_check": {"tolerance": f"{rtol:g} x max(1, |e|)",
                             "fixed_max_abs_deviation": dmax, "annealed_abs_deviation": d_best,
                             "annealed_energy_per_site_spin_model": e_ref_best}}
    what = (f"spin_solver's classical energy per site against spin_model.classical_energy (the reference reader; "
            f"local frames) on {len(fixed)} random configurations and on the annealed one")
    if not bad and d_best <= tol_best:
        val = R.validated(f"{what}: equal to {rtol:g} x max(1, |e|) (largest deviation {max(dmax, d_best):.1e}). "
                          f"The annealed energy is an upper bound on the classical ground-state energy, the lowest of "
                          f"{n_trials} trials (their spread {spread:.3e}); that it is the minimum is not checked")
    else:
        parts = [f"configuration {k}: spin_solver {float(fixed[k]['energy_per_site'])!r}, spin_model "
                 f"{checks[k][2]!r}" for k in bad]
        if not d_best <= tol_best:
            parts.append(f"annealed configuration: spin_solver {float(e_best)!r}, spin_model {e_ref_best!r}")
        val = R.unvalidated(f"{what} differ beyond {rtol:g} x max(1, |e|): " + "; ".join(parts))
    return R.Point(task=task.to_dict(), observables=obs, validation=val, engine=engine, approximation=approximation,
                   parameters=_clean(parameters or {}), convergence=_clean(conv),
                   label=f"{task.name}: simulated annealing, {n_trials} trials")


def read_pt(table: dict, task, *, parameters: dict | None = None, approximation: str | None = None,
            engine: str = "parallel_tempering") -> R.Point:
    """The parallel-tempering answer of thermodynamics or classical_order from ``parse_pt_summary``'s table.

    thermodynamics: classical_energy_per_site and classical_heat_capacity at the task's temperatures (those the task
    asks for). classical_order: classical_heat_capacity; ordering_temperature (the grid temperature of the largest
    heat capacity) if asked; for "ground_states" the energy per site at the lowest temperature (a thermal mean)."""
    temps = np.asarray(task.temperatures, dtype=float)
    match_temperatures(table["T"], temps)
    info = table.get("info", {})
    e, de, c, dc = (np.asarray(table[k], dtype=float) for k in ("e", "de", "c", "dc"))
    ctl = {k: info[k] for k in ("equilibration_steps", "measurement_steps", "probe_every", "exchange_every")
           if k in info}
    est_e = {"kind": "statistical", "control": {**ctl, "error_from": "spin_solver's autocorrelation analysis of "
                                                                     "the energy series (Wolff's gamma method)"}}
    est_c = {"kind": "statistical", "control": {**ctl, "error_from": "spin_solver's blocked jackknife of the energy "
                                                                     "variance"}}
    note = "spin_solver parallel tempering (pt_summary.txt), per site, the file's constant included"
    obs, not_reported = [], {}
    if task.name == "thermodynamics":
        if "energy" in task.observables:
            obs.append(R.Observable("classical_energy_per_site", value=e, error=de, axes={"T": temps},
                                    estimator=est_e, note=note))
        if "heat_capacity" in task.observables:
            obs.append(R.Observable("classical_heat_capacity", value=c, error=dc, axes={"T": temps},
                                    estimator=est_c, note=note))
        for q in task.observables:
            if q not in ("energy", "heat_capacity"):
                not_reported[q] = "spin_solver's pt_summary.txt has no classical counterpart in the vocabulary"
        if not obs:
            raise NotRun(f"{CODE}: the adapter reads only the energy and heat capacity of parallel tempering; the "
                         f"task asks {list(task.observables)}")
    elif task.name == "classical_order":
        obs.append(R.Observable("classical_heat_capacity", value=c, error=dc, axes={"T": temps}, estimator=est_c,
                                note=note))
        if "ordering_temperature" in task.quantities:
            k = int(np.nanargmax(c))
            where = ("the maximum lies at the edge of the grid, so T_c may lie outside it" if k in (0, len(temps) - 1)
                     else f"resolution: between the neighbouring grid points {temps[k - 1]:g} and {temps[k + 1]:g}")
            obs.append(R.Observable("ordering_temperature", value=float(temps[k]),
                                    estimator={"kind": "truncated", "control": {"criterion": "c_peak",
                                                                                "grid": temps.tolist()}},
                                    note=f"the task's temperature of spin_solver's largest heat capacity "
                                         f"(c = {c[k]:.6g} +- {dc[k]:.2g}); {where}"))
        if "ground_states" in task.quantities:
            obs.append(R.Observable("classical_energy_per_site", value=e[:1], error=de[:1], axes={"T": temps[:1]},
                                    estimator=est_e, note=note + "; the thermal mean at the lowest temperature, "
                                                                 "not a configuration"))
    else:
        raise NotRun(f"{CODE}: parallel tempering answers thermodynamics and classical_order, not {task.name}")
    extra = [n for n in table["columns"] if n not in PT_BASE_COLUMNS]
    tau = np.asarray(table["tau_int_E[steps]"], dtype=float)
    ns = np.asarray(table["n_samples"], dtype=float)
    pe = float(info.get("probe_every", 1) or 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = ns * pe / (2 * tau)                     # independent energy samples per temperature
    conv = {"temperatures_spin_solver": table["T"], "tau_int_E_steps": tau, "n_samples": ns,
            "n_independent_energy_samples": n_eff, "acc_local": table["acc_local"], "f_up": table["f_up"],
            "exchange": info, "edges": table.get("edges", []),
            "order_parameters": {n: table[n] for n in extra}}
    if not_reported:
        conv["not_reported"] = not_reported
    k_min = int(np.nanargmin(n_eff)) if np.any(np.isfinite(n_eff)) else 0
    why = ("no exact limit or independent estimate is checked by the adapter; errors are spin_solver's own "
           f"(gamma method for e, blocked jackknife for c); fewest independent energy samples "
           f"n_samples x probe_every / (2 tau_int) = {n_eff[k_min]:.3g} at T = {temps[k_min]:g}")
    if info.get("bookkeeping_consistent") is False:
        why += "; spin_solver reports INCONSISTENT replica-exchange bookkeeping"
    return R.Point(task=task.to_dict(), observables=obs, validation=R.unvalidated(why), engine=engine,
                   approximation=approximation, parameters=_clean(parameters or {}), convergence=_clean(conv),
                   label=f"{task.name}: parallel tempering, {len(temps)} replicas")


def _component(a: np.ndarray, comp: str) -> np.ndarray:
    """[..., a, b] -> the aa component, or the sum over a = b for "total"."""
    if comp == "total":
        return a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
    i = SPIN_INDEX[comp]
    return a[..., i, i]


def read_dssf(arrays: dict, task, *, q_expected=None, parameters: dict | None = None,
              approximation: str | None = None, engine: str = "molecular_dynamics",
              rtol: float = SUM_RULE_RTOL) -> R.Point:
    """classical_dynamical_structure_factor per requested component from spin_solver's dssf.h5 (``arrays``: q
    [n_q, 3] Cartesian, omega [n_w], S_re, S_im, S_err [n_q, n_w, 3, 3], S_static_re, S_static_im [n_q, 3, 3], and the
    attributes temperature, n_samples, dt_sample, t_max). Axes: the task's wavevectors and spin_solver's own
    frequency grid (both signs). ``q_expected``: the Cartesian wavevectors spin_solver was asked for (t1_q_points);
    AdapterError if it reports others. Validation: the sum rule int dw S(q, w) (trapezoid on spin_solver's grid)
    = S(q) (its equal-time correlation) within ``rtol``, per wavevector and component."""
    bad = [c for c in task.components if c not in SPIN_INDEX and c != "total"]
    if bad:
        raise NotRun(f"{CODE}: the adapter passes the components zz, xx, yy and total, not {bad}")
    q = np.asarray(arrays["q"], dtype=float)
    w = np.asarray(arrays["omega"], dtype=float)
    S, err = np.asarray(arrays["S_re"], dtype=float), np.asarray(arrays["S_err"], dtype=float)
    Ss = np.asarray(arrays["S_static_re"], dtype=float)
    nq, nw = len(task.wavevectors), w.size
    if q.shape != (nq, 3) or S.shape != (nq, nw, 3, 3) or err.shape != S.shape or Ss.shape != (nq, 3, 3):
        raise AdapterError(f"{CODE}: dssf.h5 shapes q {q.shape}, S {S.shape}, S_err {err.shape}, S_static "
                           f"{Ss.shape} do not fit {nq} wavevectors and {nw} frequencies")
    if nw < 2 or np.any(np.diff(w) <= 0):
        raise AdapterError(f"{CODE}: dssf.h5 frequencies are not increasing")
    if q_expected is not None:
        qe = np.asarray(q_expected, dtype=float)
        if qe.shape != q.shape or np.any(np.abs(q - qe) > 1e-9 * np.maximum(1.0, np.abs(qe))):
            raise AdapterError(f"{CODE}: spin_solver computed S(q, w) at the Cartesian wavevectors {q.tolist()}, "
                               f"not the requested {qe.tolist()}")
    n_samples = int(round(float(arrays.get("n_samples", 0))))
    T_used = float(arrays.get("temperature", float("nan")))
    t_max, dt = float(arrays.get("t_max", float("nan"))), float(arrays.get("dt_sample", float("nan")))
    control = {"error_from": "standard error of the mean over spin_solver's independent thermal samples (total: the "
                             "sum of the three components' errors, a bound)",
               "n_samples": n_samples, "temperature": T_used,
               "kernel": {"kind": "hann_window", "t_max": t_max, "dt_sample": dt}}
    note = ("spin_solver (Landau-Lifshitz dynamics of Langevin-sampled thermal states): S^{ab}(q, w) = (1/2 pi) int dt "
            "e^{iwt} <A^a_q(t) A^b_q(0)*>, A_q = N^{-1/2} sum_i e^{-i q.r_i} S_i, |S_i| = l_i; computed at -q, which "
            "is the vocabulary's S(q, w); resolution: a Hann window of length t_max (no Lorentzian); frequencies are "
            "spin_solver's FFT grid")
    obs, checks = [], []
    dwq = np.diff(w)
    for comp in task.components:
        v = _component(S, comp)
        e = (err[..., 0, 0] + err[..., 1, 1] + err[..., 2, 2]) if comp == "total" else _component(err, comp)
        obs.append(R.Observable("classical_dynamical_structure_factor", value=v, error=e if n_samples >= 2 else None,
                                component=comp, axes={"q": np.asarray(task.wavevectors, dtype=float), "omega": w},
                                estimator={"kind": "statistical", "control": control}, note=note))
        integral = np.sum(0.5 * (v[:, 1:] + v[:, :-1]) * dwq, axis=1)
        static = _component(Ss, comp)
        floor = 1e-12 * max(1e-300, float(np.max(np.abs(static))))
        rel = np.abs(integral - static) / np.maximum(np.abs(static), floor)
        checks.append({"component": comp, "integral": integral, "S_static": static, "relative_difference": rel})
    worst = max(float(np.max(ch["relative_difference"])) for ch in checks)
    conv = {"n_samples": n_samples, "temperature": T_used, "t_max": t_max, "dt_sample": dt, "n_omega": nw,
            "q_cartesian_spin_solver": q, "sum_rule": checks}
    rule = (f"sum rule int dw S(q, w) = S(q) (trapezoid on spin_solver's {nw}-point grid against its equal-time "
            f"correlation) at {nq} wavevectors and components {list(task.components)}: largest relative difference "
            f"{worst:.2e}")
    if worst <= rtol:
        val = R.validated(rule + f" (<= {rtol:g}). spin_solver's estimator obeys this by construction (Parseval), so "
                                 "it checks the reading, normalisation and frequency range, not the dynamics")
    else:
        val = R.unvalidated(rule + f" (> {rtol:g})")
    if n_samples < 2:
        conv["note"] = "one thermal sample: no statistical error"
    return R.Point(task=task.to_dict(), observables=obs, validation=val, engine=engine, approximation=approximation,
                   parameters=_clean(parameters or {}), convergence=_clean(conv),
                   label=f"dynamics: molecular dynamics, {n_samples} thermal samples at T = {T_used:g}")


def load_dssf(path) -> dict:
    """The /dssf group of spin_solver's dssf.h5 as arrays (h5py, imported here: the suite's environment has it)."""
    import h5py
    try:
        with h5py.File(str(path), "r") as f:
            g = f["dssf"]
            out = {k: g[k][()] for k in ("q", "omega", "S_re", "S_im", "S_err", "S_static_re", "S_static_im")}
            for a in ("temperature", "n_samples", "dt_sample", "t_max"):
                out[a] = float(np.asarray(g.attrs[a]))
    except (OSError, KeyError) as e:
        raise AdapterError(f"{CODE}: cannot read {path}: {type(e).__name__}: {e}") from None
    return out


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        raise AdapterError(f"{CODE}: spin_solver wrote no {Path(path).name} in {Path(path).parent}") from None


# ---- the adapter ----------------------------------------------------------------------------------------------------
class ClassicalAdapter(Adapter):
    code = CODE
    method = "classical Monte Carlo"

    # ---- support ----
    def support(self, ref, profile):
        """spin_solver's own support/1 answer for the expanded model (the task's cluster), written as an explicit
        file into a temporary folder (under $SLURM_TMPDIR when set)."""
        ce = profile.env_for(self.code)
        with tempfile.TemporaryDirectory(prefix="spin_suite_t1_", dir=os.environ.get("SLURM_TMPDIR") or None) as tmp:
            ref.model.save(str(Path(tmp) / "model.json"))
            script = ': "${SPIN_SOLVER:?the cluster profile must set SPIN_SOLVER to the spin_solver binary}"\n' \
                     '"$SPIN_SOLVER" --support model.json'
            try:
                r = prof.call_shell(ce, script, tmp)
            except prof.CallError as e:
                raise AdapterError(str(e)) from None
        return parse_support(r.stdout, ref.hash)

    # ---- running ----
    def run_task(self, req, task, profile):
        name = task.name
        if name in NO_TASK:
            raise NotRun(f"{CODE} does not run {name} ({NO_TASK[name]})")
        if name == "ground_state":
            pt = self._anneal(req, task, profile, self._length(req))
            if task.sector is not None:     # the classical limit has no S^z sectors: say so, do not refuse
                pt.convergence["sector"] = (f"the task's sector {task.sector} has no classical counterpart: annealing "
                                            "searched every configuration")
            return pt
        if name == "thermodynamics":
            return self._temper(req, task, profile, self._length(req))
        if name == "classical_order":
            if "barriers" in task.quantities:
                raise NotRun(f"{CODE}: the adapter does not pass energy barriers (spin_solver's kinetic_barrier mode) "
                             "yet")
            if task.temperatures is None:
                return self._anneal(req, task, profile, task.spin_length)
            return self._temper(req, task, profile, task.spin_length)
        if name == "dynamics":
            return self._dynamics(req, task, profile, self._length(req))
        raise NotRun(f"{CODE}: no task {name!r}")

    @staticmethod
    def _length(req) -> str:
        length = req.opt("spin_length", "S")
        if length not in APPROX:
            raise ValueError(f"{CODE} option spin_length: 'S' or 'quantum', not {length!r}")
        return length

    @staticmethod
    def _task_dir(req, task) -> Path:
        base = Path(req.workdir).resolve() / f"classical-{task.name}"
        d, i = base, 2
        while d.exists():
            d, i = base.with_name(f"{base.name}-{i}"), i + 1
        d.mkdir(parents=True)
        return d

    @staticmethod
    def _model_file(req) -> str:
        """The expanded model (the task's cluster) as an explicit-form file, spin_model's own writer."""
        p = Path(req.workdir).resolve() / "model-explicit.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        req.ref.model.save(str(p))
        return str(p)

    def _common(self, req, mode: str, length: str, out: Path) -> dict:
        return {"system": "spin_model", "model_file": self._model_file(req), "model_spin_length": length,
                "simulation_mode": mode, "output_dir": str(out), "seed": int(req.opt("seed", 1))}

    def _run(self, req, profile, folder: Path, params: dict, ranks: int) -> str:
        """spin_solver on ``folder``/run.param under MPI (``ranks`` ranks); its log (spin_solver.log) as text."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.param").write_text(param_text(params))
        script = "\n".join([
            ': "${SPIN_SOLVER:?the cluster profile must set SPIN_SOLVER to the spin_solver binary}"',
            f'${{SPIN_SUITE_MPIEXEC:-mpiexec}} -np {int(ranks)} "$SPIN_SOLVER" run.param > spin_solver.log 2>&1',
            "rc=$?", "tail -n 40 spin_solver.log >&2", "exit $rc"])
        try:
            prof.call_shell(profile.env_for(self.code), script, str(folder),
                            timeout_s=float(req.opt("timeout_s", TIMEOUT_S)))
        except prof.CallError as e:
            raise AdapterError(f"spin_solver in {folder}: {e}") from None
        return _read(folder / "spin_solver.log")

    def _build(self, out: Path, ref) -> str:
        """The build (``git:`` line) from run_info.txt; AdapterError if spin_solver hashed another model."""
        info = parse_run_info(_read(out / "run_info.txt"))
        h = info.get("model_hash")
        if h != ref.hash:
            raise AdapterError(f"{CODE}: spin_solver ran the model with hash {h}, not {ref.hash}")
        return info.get("git", "unknown")

    def _anneal(self, req, task, profile, length: str) -> R.Point:
        m = req.ref.model
        J = energy_scale(m, length)
        base = self._task_dir(req, task)
        trials, sweeps = int(req.opt("trials", 4)), int(req.opt("sweeps", 2000))
        sa = {**self._common(req, "simulated_annealing", length, base / "sa" / "out"), "num_trials": trials,
              "T_start": float(req.opt("T_start", 2.0 * J)), "T_end": float(req.opt("T_end", 1e-3 * J)),
              "cooling_rate": 0.9, "annealing_steps": sweeps, "T_zero": True, "n_deterministics": 1000,
              "save_observables": False}
        self._run(req, profile, base / "sa", sa, ranks=int(req.opt("sa_ranks", 1)))
        out = base / "sa" / "out"
        summary = _read(out / "trial_summary.txt")
        best = best_trial(parse_trial_summary(summary))
        best_spins = _read(out / f"sample_{best['trial']}" / "spins_final.txt")
        build = self._build(out, req.ref)
        fixed, p_fixed = [], None
        for k in range(int(req.opt("fixed_configs", 3))):
            d = base / f"fixed{k}"
            d.mkdir(parents=True, exist_ok=True)
            n = fixed_configuration(m.N, k)
            (d / "spins_in.txt").write_text(spins_text(n))
            p_fixed = {**self._common(req, "simulated_annealing", length, d / "out"), "num_trials": 1,
                       "annealing_steps": 0, "initial_spin_config": str(d / "spins_in.txt"),
                       "save_observables": False}
            self._run(req, profile, d, p_fixed, ranks=1)
            fixed.append({"spins_local": n, "energy_per_site":
                          parse_final_energy(_read(d / "out" / "sample_0" / "final_energy.txt"))})

        def energy_of(spins):
            return spin_model.classical_energy(m, spins, length=length, frame="local") / m.N

        params = {"sa": sa, "fixed": p_fixed, "fixed_configs": len(fixed),
                  "fixed_config_draw": f"numpy default_rng({FIXED_SEED} + k).normal(size=(N, 3)), normalised; local "
                                       "frames", "build": build}
        pt = read_sa(task, summary, best_spins, fixed, energy_of=energy_of, n_sites=m.N,
                     control={"trials": trials, "sweeps": sweeps}, parameters=params, approximation=APPROX[length])
        if task.name == "ground_state":
            other = {o: "the annealing answer is the classical energy and configuration" for o in task.observables
                     if o != "energy"}
            if other:
                pt.convergence["not_reported"] = other
        return pt

    def _temper(self, req, task, profile, length: str) -> R.Point:
        temps = list(task.temperatures)
        if len(temps) < 2:
            raise NotRun(f"{CODE}: spin_solver's parallel tempering runs one replica per temperature and needs at "
                         f"least two (the task has {temps})")
        if not geometric_ladder(temps):
            raise NotRun("the task's temperatures are not a geometric ladder; spin_solver's PT ladder is geometric "
                         f"(T_k = T_min (T_max/T_min)^(k/(K-1)) to {LADDER_RTOL:g}; the task has {temps})")
        if task.name == "thermodynamics" and not {"energy", "heat_capacity"} & set(task.observables):
            raise NotRun(f"{CODE}: the adapter reads only the energy and heat capacity of parallel tempering; the "
                         f"task asks {list(task.observables)}")
        base = self._task_dir(req, task)
        p = {**self._common(req, "parallel_tempering", length, base / "pt" / "out"), "num_trials": 1,
             "T_start": float(max(temps)), "T_end": float(min(temps)), "pt_optimize_temperatures": False,
             "annealing_steps": int(req.opt("pt_sweeps", 20000)),
             "pt_exchange_frequency": int(req.opt("pt_exchange_frequency", 10)),
             "probe_rate": int(req.opt("probe_rate", 10))}
        self._run(req, profile, base / "pt", p, ranks=len(temps))
        out = base / "pt" / "out"
        table = parse_pt_summary(_read(out / "sample_0" / "pt_summary.txt"))
        return read_pt(table, task, parameters={"pt": p, "build": self._build(out, req.ref)},
                       approximation=APPROX[length])

    def _dynamics(self, req, task, profile, length: str) -> R.Point:
        bad = [c for c in task.components if c not in SPIN_INDEX and c != "total"]
        if bad:
            raise NotRun(f"{CODE}: the adapter passes the components zz, xx, yy and total, not {bad}")
        m = req.ref.model
        if has_frames(m):
            raise NotRun("Classical_MCMC_Spin's S(q,w) uses global-frame spins; the vocabulary's are the sites' own frames")
        try:
            hkl, q_expected = t1_q_points(m, task.wavevectors)
        except geo.GeometryError as e:
            raise NotRun(f"{CODE}: wavevectors need the model's lattice geometry: {e}") from None
        J = energy_scale(m, length)
        T = float(task.temperature) if task.temperature > 0 else float(req.opt("dssf_T_zero", 0.05 * J))
        base = self._task_dir(req, task)
        p = {**self._common(req, "molecular_dynamics", length, base / "md" / "out"), "num_trials": 1,
             "T_start": max(2.0 * J, T), "T_end": T, "cooling_rate": 0.9,
             "annealing_steps": int(req.opt("md_anneal_sweeps", 1000)),
             "md_time_end": float(req.opt("md_time_end", 100.0 / J)),
             "md_timestep": float(req.opt("md_timestep", 0.02 / J)),
             "md_save_interval": int(req.opt("md_save_interval", 5)),
             "md_integrator": str(req.opt("md_integrator", "spherical_midpoint")),
             "dssf_samples": int(req.opt("dssf_samples", 8)), "dssf_q_points": hkl.ravel().tolist(),
             "dssf_temperature": T, "dssf_t_equilibrate": float(req.opt("dssf_t_equilibrate", 50.0 / J)),
             "dssf_t_decorrelate": float(req.opt("dssf_t_decorrelate", 10.0 / J))}
        log = self._run(req, profile, base / "md", p, ranks=1)
        if "positions: not given" in log:
            raise AdapterError(f"{CODE}: spin_solver read no site positions from the model file, so its "
                               "wavevectors are meaningless")
        out = base / "md" / "out"
        approx = APPROX[length]
        if task.temperature <= 0:
            approx += (f"; the task's T = 0 is sampled at T = {T:g} (a classical state at T = 0 does not move: "
                       "classical spins have no zero-point fluctuations)")
        params = {"md": p, "build": self._build(out, req.ref), "temperature_used": T,
                  "dssf_q_points_meaning": "-q in units of spin_solver's reciprocal cell vectors (the cell is the "
                                           "cluster)"}
        return read_dssf(load_dssf(out / "sample_0" / "dssf.h5"), task, q_expected=q_expected, parameters=params,
                         approximation=approx)
