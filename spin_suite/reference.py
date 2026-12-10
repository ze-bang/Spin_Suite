"""The reference: exact diagonalization of small clusters with ``spin_model.ed`` (the shared model file's own
reference solver, any S), the yardstick every method is checked against in tier 0 (docs/validation.md). It is not one of
the methods the planner offers.

    from spin_suite import reference, model, tasks
    pt = reference.solve(model.load("m.json", cluster), tasks.make("thermodynamics", temperatures=[0.5, 1.0]))
    res = reference.result(ref, [task, ...])     # a suite.result/1 Result (method "reference ED", code spin_model)

What it computes, from H's eigenvalues and eigenvectors (all in the vocabulary's units, docs/observables.md):
- ground_state: e_0 = E_0/N, the gap E_1 - E_0 (in the task's S^z sector, or the whole space), and, averaged over the
  ground-state manifold (the T -> 0 limit; ``convergence.degeneracy`` says how many states), <S^a_i S^b_j> (zz and
  total), S(q), the magnetization;
- spectrum: the lowest levels of each S^z sector (other sector kinds are refused: ReferenceError);
- thermodynamics: e, c, s, f, m^z and the Kubo susceptibility from the full spectrum (per S^z sector when total S^z
  is conserved);
- dynamics: S^{ab}(q, w) from the Lehmann sum, convolved with a Lorentzian or a Gaussian kernel (the method's own,
  so that the two are compared like for like), at T = 0 or T > 0;
- quench: <A_i(t)> and <A_i(t) B_j(0)> by exact time evolution from a product state or another model's ground state.
Limits: the full spectrum is dense, so thermodynamics, dynamics and quench need at most DENSE_MAX states (per sector
where total S^z is conserved).
"""
from __future__ import annotations

import time

import numpy as np

import spin_model
from spin_model import ed

from . import geometry
from . import result as R
from .tasks import Task


# spin_model 1.0.0 (31e2ddd): ed.sector_dim raises "operands could not be broadcast" when a site's 2S exceeds the number
# K = (sum 2S - 2 S^z) / 2 of spin flips by 2 or more (e.g. a spin-2 chain near full polarization), so every call that
# lists the sectors (ed.ground_energy, ed.sectors) fails for such models. Where the original raises, the same count
# with the loop bounded by K is used; wherever the original returns, its answer is kept. spin_model
# fixes this after 1.0.0; drop the workaround when the suite pins that fix.
_SECTOR_DIM = ed.sector_dim


def _sector_dim(model, twoSz=None) -> int:
    try:
        return _SECTOR_DIM(model, twoSz)
    except ValueError:
        K2 = sum(model.twoS) - twoSz
        K = K2 // 2
        ways = np.zeros(K + 1, dtype=object)
        ways[0] = 1
        for t in model.twoS:
            new = np.zeros(K + 1, dtype=object)
            for k in range(min(t, K) + 1):
                new[k:] += ways[:K + 1 - k]
            ways = new
        return int(ways[K])


ed.sector_dim = _sector_dim

METHOD = "reference ED"
CODE = "spin_model"
DENSE_MAX = 4096
DEGENERATE = 1e-9            # levels closer than this (times max(1, |E0|)) are one degenerate level


class ReferenceError(ValueError):
    """The reference cannot compute this (size, sector kind, missing geometry)."""


# ---- operators ------------------------------------------------------------------------------------------------------
def site_operator(model, op: str, s: int):
    """Sparse matrix of S^op_s (op in Sz, Sp, Sm, Sx, Sy) on the whole space, in spin_model.ed's basis order."""
    import scipy.sparse as sp
    if op == "Sx":
        return 0.5 * (site_operator(model, "Sp", s) + site_operator(model, "Sm", s))
    if op == "Sy":
        return -0.5j * (site_operator(model, "Sp", s) - site_operator(model, "Sm", s))
    n = model.hilbert_dim()
    d, pw = ed._radix(model)
    codes = np.arange(n, dtype=np.int64)
    S = model.twoS[s] / 2
    m = (codes // pw[s]) % d[s]
    sz = S - m
    if op == "Sz":
        return sp.diags(sz.astype(float), format="csr")
    if op == "Sp":
        ok = m > 0
        amp = np.sqrt(np.maximum(S * (S + 1) - sz * (sz + 1), 0.0))
        return sp.csr_matrix((amp[ok], (codes[ok] - pw[s], codes[ok])), shape=(n, n))
    if op == "Sm":
        ok = m < d[s] - 1
        amp = np.sqrt(np.maximum(S * (S + 1) - sz * (sz - 1), 0.0))
        return sp.csr_matrix((amp[ok], (codes[ok] + pw[s], codes[ok])), shape=(n, n))
    raise ReferenceError(f"unknown operator {op!r}")


ADJ = {"Sx": "Sx", "Sy": "Sy", "Sz": "Sz", "Sp": "Sm", "Sm": "Sp"}
# component -> (a, b) of <S^a_i S^b_j>; "total" = xx + yy + zz
PAIRS = {"zz": ("Sz", "Sz"), "xx": ("Sx", "Sx"), "yy": ("Sy", "Sy"), "+-": ("Sp", "Sm"), "-+": ("Sm", "Sp")}


def _full(model):
    if model.infinite:
        raise ReferenceError("the reference diagonalizes finite clusters only")
    H, _ = ed.hamiltonian(model, None)
    return H


def _dense_eigh(H, what):
    if H.shape[0] > DENSE_MAX:
        raise ReferenceError(f"{what}: {H.shape[0]} states exceed the reference's dense limit {DENSE_MAX}")
    return np.linalg.eigh(H.toarray())


_EIGH = {}


def full_eigh(model, what):
    """(w, v): the full spectrum and eigenvectors of H on the whole space, kept per model hash (thermodynamics,
    dynamics and quench of one model share one diagonalization)."""
    if model.hash not in _EIGH:
        if model.hilbert_dim() > DENSE_MAX:
            raise ReferenceError(f"{what}: {model.hilbert_dim()} states exceed the reference's dense limit "
                                 f"{DENSE_MAX}")
        _EIGH.clear()
        _EIGH[model.hash] = _dense_eigh(_full(model), what)
    return _EIGH[model.hash]


def _scale(E0) -> float:
    return DEGENERATE * max(1.0, abs(E0))


def correlations(model, vecs, components) -> dict:
    """{component: N x N matrix <S^a_i S^b_j>} averaged over the columns of ``vecs`` (an orthonormal set):
    zz, +-, -+ directly; xx = (++ + +- + -+ + --)/4, yy = (+- + -+ - ++ - --)/4, total = zz + (+- + -+)/2."""
    N = model.N
    ops = {o: [site_operator(model, o, i) for i in range(N)] for o in ("Sz", "Sp", "Sm")}
    acc = {}
    for k in range(vecs.shape[1]):
        v = vecs[:, k]
        app = {o: np.stack([ops[o][i] @ v for i in range(N)]) for o in ("Sz", "Sp", "Sm")}

        def C(a, b):          # <v| S^a_i S^b_j |v> = (S^{a+}_i v)^dagger (S^b_j v)
            return app[ADJ[a]].conj() @ app[b].T

        for c in components:
            if c == "total":
                M = C("Sz", "Sz") + 0.5 * (C("Sp", "Sm") + C("Sm", "Sp"))
            elif c in ("xx", "yy"):
                pm = C("Sp", "Sm") + C("Sm", "Sp")
                pp = C("Sp", "Sp") + C("Sm", "Sm")
                M = 0.25 * (pm + pp) if c == "xx" else 0.25 * (pm - pp)
            else:
                M = C(*PAIRS[c])
            acc[c] = acc.get(c, 0) + M
    out = {}
    for c, M in acc.items():
        M = M / vecs.shape[1]
        out[c] = M.real if np.all(np.abs(M.imag) < 1e-12) else M
    return out


# ---- the tasks ------------------------------------------------------------------------------------------------------
def _sector_twoSz(sector):
    if sector is None:
        return None
    bad = set(sector) - {"Sz"}
    if bad:
        raise ReferenceError(f"the reference resolves S^z sectors only, not {sorted(bad)}")
    return int(round(2 * sector["Sz"]))


def _space(model, twoSz):
    """(H dense eigensystem restricted to the sector, embedding of the sector's states into the full basis)."""
    if twoSz is None:
        H = _full(model)
        return H, None
    H, states = ed.hamiltonian(model, twoSz)
    return H, states


def ground_state(model, task):
    tz = _sector_twoSz(task.sector)
    if tz is not None and not spin_model.checks.conserves_sz(model):
        raise ReferenceError("a S^z sector was asked for a model that does not conserve total S^z")
    H, states = _space(model, tz)
    n = H.shape[0]
    if n <= DENSE_MAX:
        w, v = np.linalg.eigh(H.toarray())
    else:
        import scipy.sparse.linalg as sla
        k = min(8, n - 1)
        w, v = sla.eigsh(H, k=k, which="SA", tol=1e-13, ncv=max(40, 2 * k + 1))
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    E0 = float(w[0])
    deg = int(np.sum(w - E0 <= _scale(E0)))
    if deg == len(w) and n > len(w):
        raise ReferenceError("ground manifold larger than the levels computed")
    gap = float(w[deg] - E0) if deg < len(w) else float("nan")
    gap_any = float(w[1] - E0) if len(w) > 1 else float("nan")
    N = model.N
    obs = [R.Observable("energy_per_site", E0 / N, {"kind": "exact"}),
           R.Observable("gap", gap_any, {"kind": "exact"},
                        note="E_1 - E_0 with degeneracy counted (0 for a degenerate ground state)")]
    vecs = v[:, :deg]
    if states is not None:                     # embed the sector's vectors into the full basis
        full = np.zeros((model.hilbert_dim(), deg), dtype=vecs.dtype)
        full[states, :] = vecs
        vecs = full
    want = set(task.observables)
    if want & {"correlations", "structure_factor", "order_parameters"}:
        if model.hilbert_dim() > 2_000_000:
            raise ReferenceError("correlations: the full space is too large for the reference")
        comps = ("zz", "total")
        Cs = correlations(model, vecs, comps)
        if "correlations" in want:
            for c in comps:
                obs.append(R.Observable("spin_correlation", Cs[c], {"kind": "exact"}, component=c,
                                        axes={"i": np.arange(N), "j": np.arange(N)}))
        if "structure_factor" in want:
            qs = np.asarray(task.wavevectors, dtype=float)
            for c in comps:
                obs.append(R.Observable("structure_factor", geometry.structure_factor(model, Cs[c], qs),
                                        {"kind": "exact"}, component=c, axes={"q": qs}))
        if "order_parameters" in want:
            mz = np.array([np.real(np.vdot(vecs[:, k], site_operator(model, "Sz", i) @ vecs[:, k]))
                           for i in range(N) for k in range(deg)]).reshape(N, deg).mean(axis=1)
            obs.append(R.Observable("magnetization", float(mz.mean()), {"kind": "exact"}, component="z"))
            obs.append(R.Observable("local_magnetization", mz, {"kind": "exact"}, component="z",
                                    axes={"site": np.arange(N)}))
    conv = {"levels_computed": int(len(w)), "degeneracy": deg, "gap_above_manifold": gap,
            "dense": bool(n <= DENSE_MAX), "states": int(n)}
    return obs, conv


def spectrum(model, task):
    sectors = task.sectors if task.sectors is not None else (None,)
    E = np.full((len(sectors), task.levels), np.nan)
    tzs = [_sector_twoSz(s) for s in sectors]
    if any(t is not None for t in tzs) and not spin_model.checks.conserves_sz(model):
        raise ReferenceError("S^z sectors were asked for a model that does not conserve total S^z")
    for k, tz in enumerate(tzs):
        try:
            w = ed.ground_state(model, tz, k=task.levels)
        except ed.SectorError:
            continue
        E[k, :len(w)] = w
    g = ed.ground_energy(model)["E0"]
    obs = [R.Observable("level_energies", E, {"kind": "exact"},
                        axes={"sector": np.arange(len(sectors)), "level": np.arange(task.levels)},
                        note="sector axis: index into the task's sectors"),
           R.Observable("sector_gap", E[:, 0] - g, {"kind": "exact"}, axes={"sector": np.arange(len(sectors))},
                        note="E_0(sector) - E_0 of the whole space")]
    return obs, {"E0_global": float(g)}


def sector_thermal_energies(model, task, T: float):
    """level_energies with level 0 = the thermal energy inside each S^z sector of ``task.sectors`` at temperature T,
    Tr_s[H exp(-H/T)] / Tr_s exp(-H/T) (total energy; higher levels NaN): the exact counterpart of a
    finite-temperature estimate of each sector's lowest level (qmc-gsse's E<m>)."""
    if not spin_model.checks.conserves_sz(model):
        raise ReferenceError("sector energies need a model that conserves total S^z")
    E = np.full((len(task.sectors), task.levels), np.nan)
    for k, s in enumerate(task.sectors):
        tz = _sector_twoSz(s)
        H, _ = ed.hamiltonian(model, tz)
        if H.shape[0] > DENSE_MAX:
            raise ReferenceError(f"sector 2Sz={tz}: {H.shape[0]} states exceed {DENSE_MAX}")
        w = np.linalg.eigvalsh(H.toarray())
        x = np.exp(-(w - w[0]) / T)
        E[k, 0] = float(x @ w / x.sum())
    return R.Observable("level_energies", E, {"kind": "exact", "control": {"T": T}},
                        axes={"sector": np.arange(len(task.sectors)), "level": np.arange(task.levels)},
                        note=f"level 0: the thermal energy inside each sector at T = {T:g}")


def _thermal_spectrum(model):
    """[(energies, M^z eigenvalue per level or None, eigenvectors or None)] for thermodynamics: per S^z sector when
    total S^z is conserved (M^z diagonal), else the whole space with vectors (for the Kubo susceptibility)."""
    if spin_model.checks.conserves_sz(model):
        out = []
        for tz in ed.sectors(model):
            H, _ = ed.hamiltonian(model, tz)
            if H.shape[0] > DENSE_MAX:
                raise ReferenceError(f"sector 2Sz={tz}: {H.shape[0]} states exceed {DENSE_MAX}")
            w = np.linalg.eigvalsh(H.toarray())
            out.append((w, np.full(len(w), tz / 2), None))
        return out, True
    w, v = full_eigh(model, "thermodynamics")
    return [(w, None, v)], False


def thermodynamics(model, task):
    blocks, conserved = _thermal_spectrum(model)
    N = model.N
    T = np.asarray(task.temperatures, dtype=float)
    E = np.concatenate([b[0] for b in blocks])
    Emin = E.min()
    out = {k: np.zeros(len(T)) for k in ("e", "c", "s", "f", "m", "chi")}
    if not conserved:
        w, v = blocks[0][0], blocks[0][2]
        Mz = sum(site_operator(model, "Sz", i) for i in range(N))
        Mnm = v.conj().T @ (Mz @ v)
    for k, t in enumerate(T):
        b = 1.0 / t
        x = np.exp(-b * (E - Emin))
        Z = x.sum()
        p = x / Z
        u = p @ E
        out["e"][k] = u / N
        out["c"][k] = (p @ (E - u) ** 2) * b * b / N
        lnZ = np.log(Z) - b * Emin
        out["s"][k] = (lnZ + b * u) / N
        out["f"][k] = -t * lnZ / N
        if conserved:
            M = np.concatenate([b_[1] for b_ in blocks])
            mm = p @ M
            out["m"][k] = mm / N
            out["chi"][k] = b * (p @ M ** 2 - mm ** 2) / N
        else:
            mm = float(np.real(np.sum(p * np.diag(Mnm))))
            out["m"][k] = mm / N
            dE = w[:, None] - w[None, :]
            pn = p[:, None]
            pm = p[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                K = np.where(np.abs(dE) > 1e-10, (pm - pn) / np.where(np.abs(dE) > 1e-10, dE, 1.0), b * pn)
            out["chi"][k] = (np.real(np.sum(np.abs(Mnm) ** 2 * K)) - b * mm ** 2) / N
    ax = {"T": T}
    ex = {"kind": "exact"}
    obs = [R.Observable("energy_per_site", out["e"], ex, axes=ax),
           R.Observable("heat_capacity", out["c"], ex, axes=ax),
           R.Observable("entropy", out["s"], ex, axes=ax),
           R.Observable("free_energy", out["f"], ex, axes=ax),
           R.Observable("magnetization", out["m"], ex, axes=ax, component="z"),
           R.Observable("susceptibility", out["chi"], ex, axes=ax,
                        note="Kubo; = fluctuation formula since M^z is conserved" if conserved else "Kubo")]
    return obs, {"levels": int(len(E)), "by_sector": conserved}


def kernel_values(kernel: dict, x):
    k = kernel.get("kind", "lorentzian")
    if k == "lorentzian":
        eta = float(kernel["eta"])
        return (eta / np.pi) / (x ** 2 + eta ** 2)
    if k == "gaussian":
        s = float(kernel["sigma"])
        return np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))
    raise ReferenceError(f"unknown kernel {kernel!r}")


def default_kernel(task) -> dict:
    return {"kind": "lorentzian", "eta": float(task.broadening if task.broadening is not None else 0.1)}


def dynamics(model, task, kernel: dict | None = None):
    kernel = kernel or default_kernel(task)
    w, v = full_eigh(model, "dynamics")
    N = model.N
    qs = np.asarray(task.wavevectors, dtype=float)
    P = geometry.phases(model, qs)                    # exp(i q.r_j)
    om = np.asarray(task.frequencies, dtype=float)
    E0 = w[0]
    if task.temperature == 0:
        deg = int(np.sum(w - E0 <= _scale(E0)))
        p = np.zeros(len(w))
        p[:deg] = 1.0 / deg
    else:
        if len(w) > 2048:
            raise ReferenceError("dynamics at T > 0: the reference's limit is 2048 states")
        x = np.exp(-(w - E0) / task.temperature)
        p = x / x.sum()
    live = np.nonzero(p > 1e-14)[0]
    ops = {o: [site_operator(model, o, j) for j in range(N)] for o in ("Sz", "Sp", "Sm")}
    comps = [c for c in task.components]
    out = {}
    for c in comps:
        parts = ("zz", "xx", "yy") if c == "total" else (c,)
        S = np.zeros((len(qs), len(om)))
        for part in parts:
            b_op = {"zz": "Sz", "xx": "Sx", "yy": "Sy", "+-": "Sm", "-+": "Sp"}[part]
            for kq in range(len(qs)):
                # Y = N^-1/2 sum_j exp(-i q.r_j) S^b_j
                if b_op in ("Sx", "Sy"):
                    Yp = sum(np.conj(P[kq, j]) * ops["Sp"][j] for j in range(N))
                    Ym = sum(np.conj(P[kq, j]) * ops["Sm"][j] for j in range(N))
                    Y = 0.5 * (Yp + Ym) if b_op == "Sx" else -0.5j * (Yp - Ym)
                else:
                    Y = sum(np.conj(P[kq, j]) * ops[b_op][j] for j in range(N))
                Y = Y / np.sqrt(N)
                A = v.conj().T @ (Y @ v[:, live])     # <n|Y|m> for the populated m
                wt = (np.abs(A) ** 2) * p[live][None, :]
                dE = w[:, None] - w[live][None, :]
                S[kq] += np.einsum("nm,wnm->w", wt, kernel_values(kernel, om[:, None, None] - dE[None, :, :]))
        out[c] = S
    obs = [R.Observable("dynamical_structure_factor", out[c], {"kind": "exact", "control": {"kernel": kernel}},
                       axes={"q": qs, "omega": om}, component=c) for c in comps]
    return obs, {"states": int(len(w)), "kernel": kernel}


def initial_state(model, initial: dict):
    """The quench's initial state as a vector of the whole space."""
    n = model.hilbert_dim()
    d, pw = ed._radix(model)
    if initial["kind"] == "product":
        st = initial["state"]
        S = np.array(model.twoS) / 2
        if st == "up":
            m = S.copy()
        elif st == "neel":
            m = np.array([S[i] if i % 2 == 0 else -S[i] for i in range(model.N)])
        else:
            m = np.asarray(st, dtype=float)
            if m.shape != (model.N,) or np.any(np.abs(m) > S + 1e-12) or np.any(np.abs(2 * (S - m) % 1) > 1e-12):
                raise ReferenceError("initial.state: one allowed S^z value per site")
        code = int(sum(int(round(S[i] - m[i])) * pw[i] for i in range(model.N)))
        v = np.zeros(n, dtype=complex)
        v[code] = 1.0
        return v
    pre = spin_model.load(initial["model"])
    if pre.N != model.N or list(pre.twoS) != list(model.twoS):
        raise ReferenceError("initial.model: the pre-quench model has other sites or spins")
    w, vv = _dense_eigh(_full(pre), "pre-quench ground state")
    if w[1] - w[0] <= _scale(w[0]):
        raise ReferenceError("initial.model: its ground state is degenerate, so the start is not unique")
    return vv[:, 0].astype(complex)


def quench(model, task):
    w, v = full_eigh(model, "quench")
    N = model.N
    psi0 = initial_state(model, task.initial)
    t = np.asarray(task.times, dtype=float)
    U = lambda x: v @ (np.exp(-1j * np.outer(w, t)) * (v.conj().T @ x)[:, None])   # noqa: E731  (dim, n_t)
    psi_t = U(psi0)
    A = [_op(model, task.A, i) for i in range(N)]
    js = [task.site] if task.site is not None else list(range(N))
    C = np.zeros((len(t), N, len(js)), dtype=complex)
    for kj, j in enumerate(js):
        phi_t = U(_op(model, task.B, j) @ psi0)
        for i in range(N):
            C[:, i, kj] = np.einsum("dt,dt->t", psi_t.conj(), A[i] @ phi_t)
    obs = [R.Observable("two_time_correlator", C, {"kind": "exact"}, axes={"t": t, "i": np.arange(N),
                                                                           "j": np.asarray(js)})]
    if task.A in ("Sx", "Sy", "Sz"):
        loc = np.stack([np.real(np.einsum("dt,dt->t", psi_t.conj(), A[i] @ psi_t)) for i in range(N)], axis=1)
        obs.append(R.Observable("local_expectation", loc, {"kind": "exact"}, axes={"t": t, "site": np.arange(N)},
                                note=f"A = {task.A}"))
    return obs, {"states": int(len(w))}


def _op(model, name, i):
    return site_operator(model, name, i)


SOLVERS = {"ground_state": ground_state, "spectrum": spectrum, "thermodynamics": thermodynamics,
           "dynamics": dynamics, "quench": quench}


def solve(ref, task: Task, **kw) -> R.Point:
    """One reference point for ``task`` on the model of ``ref`` (a spin_suite.model.ModelRef)."""
    if task.name not in SOLVERS:
        raise ReferenceError(f"the reference has no {task.name} (classical tasks are checked through "
                             "spin_model.classical_energy)")
    t0 = time.time()
    obs, conv = SOLVERS[task.name](ref.model, task, **kw)
    conv["wall_s"] = round(time.time() - t0, 3)
    return R.Point(task=task.to_dict(), engine="spin_model.ed (dense eigh / Lanczos)", observables=obs,
                   validation=R.validated("exact diagonalization by spin_model's reference solver (spin_model.ed, "
                                          "checked against QED_Spin's ED to 3e-14 in spin_model's own validation)"),
                   convergence=conv, parameters=dict(kw))


def result(ref, tasks_, **kw) -> R.Result:
    """A suite.result/1 Result with one reference point per task (a task the reference cannot do is skipped and
    listed in ``run.skipped``)."""
    pts, skipped = [], []
    for t in tasks_:
        try:
            pts.append(solve(ref, t, **kw.get(t.name, {})))
        except (ReferenceError, geometry.GeometryError) as e:
            skipped.append({"task": t.name, "why": str(e)})
    from . import provenance as pv
    run = {"method": METHOD, "code": CODE, "code_version": spin_model.__version__, "code_commit": spin_model.commit(),
           "environment": {"numpy": np.__version__}, **{k: v for k, v in pv.host().items() if k in ("host", "job")},
           "skipped": skipped}
    return R.Result(model=R.model_record(ref), run=run, points=pts, positions=R.positions_of(ref.model))
