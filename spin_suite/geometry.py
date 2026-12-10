"""Site positions and wavevector phases, in the conventions of docs/tasks.md: a wavevector q in reduced coordinates
(q = sum_k q_k b_k, b_k . a_l = 2 pi delta_kl) acts on site i as exp(i q . r_i) = exp(2 pi i sum_k q_k x_ik), with
x_i the fractional coordinates of site i's position (spin_model's geometry: ``positions`` and ``vectors``). A model
without a lattice (an explicit-form file with no geometry) has no wavevectors: ``GeometryError``."""
from __future__ import annotations

import itertools

import numpy as np


class GeometryError(ValueError):
    """The model carries no positions (or no lattice vectors) to define wavevectors on."""


def fractional(model) -> np.ndarray:
    """(N, d) fractional coordinates of every site: r_i = sum_k x_ik a_k."""
    g = model.geometry or {}
    pos, vec = g.get("positions"), g.get("vectors")
    if not pos or not vec:
        raise GeometryError(f"model {model.name!r} has no geometry (positions and lattice vectors): wavevectors "
                            "are undefined for it")
    A = np.asarray(vec, dtype=float)                       # rows: a_k
    R = np.asarray(pos, dtype=float)
    if R.shape != (model.N, A.shape[1]):
        raise GeometryError(f"positions have shape {R.shape}, expected ({model.N}, {A.shape[1]})")
    return np.linalg.solve(A.T, R.T).T                     # R = X A  ->  X = R A^-1


def phases(model, qs) -> np.ndarray:
    """(n_q, N) array exp(i q . r_j) for the reduced wavevectors ``qs`` (each of length <= the lattice dimension;
    missing components are 0)."""
    X = fractional(model)
    d = X.shape[1]
    Q = np.zeros((len(qs), d))
    for k, q in enumerate(qs):
        q = np.asarray(q, dtype=float)
        if q.size > d:
            if np.any(q[d:] != 0):
                raise GeometryError(f"wavevector {list(q)} has {q.size} components for a {d}-dimensional lattice")
            q = q[:d]
        Q[k, :q.size] = q
    return np.exp(2j * np.pi * Q @ X.T)


def structure_factor(model, C, qs) -> np.ndarray:
    """S(q) = (1/N) sum_ij exp(i q.(r_i - r_j)) C_ij for a correlation matrix C (N x N); real part (C Hermitian
    for a = b components)."""
    P = phases(model, qs)
    C = np.asarray(C)
    S = np.einsum("ki,ij,kj->k", P, C, P.conj()) / model.N
    return S.real if np.all(np.abs(S.imag) <= 1e-12 * (1 + np.abs(S.real))) else S


def winding_bound(path, cluster) -> tuple:
    """(k, why): a lower bound k on the number of H's terms in a connected set of terms that wraps around a periodic
    direction of the cluster, or (None, why) when the cluster is not periodic in every direction (or the model has
    no lattice). Why it matters: on a periodic cluster the high-temperature series of e(T), c(T), s(T) and f(T) per
    site equals the infinite lattice's through the cumulant of H of order k - 1, because a cumulant of order m
    involves connected sets of at most m terms; so a finite periodic cluster stands for the infinite lattice at high T
    only to relative order (J/T)^(k-2) in e(T). How: each term spans at most r_j of the cluster period P_j (its
    members' displacements, read on a cluster 3 times larger where every displacement is unambiguous); a set of
    terms that wraps around P_j has at least 1/r_j of them on a path around it, so k = min_j ceil(1/r_j)."""
    import spin_model
    m = spin_model.load(str(path), cluster)
    g = m.geometry or {}
    if g.get("form") != "lattice" or not g.get("vectors"):
        return None, "the model has no lattice (explicit form)"
    cl = g["cluster"]
    A = np.asarray(g["vectors"], dtype=float)
    if cl.get("supercell") is not None:
        M = np.asarray(cl["supercell"], dtype=int)
        big = {"supercell": (3 * M).tolist()}
    else:
        bad = [b for b in cl["bc"] if b != "periodic"]
        if bad:
            return None, f"the cluster has a direction that is not periodic (bc {cl['bc']})"
        M = np.diag(cl["L"]).astype(int)
        big = {"L": [3 * x for x in cl["L"]], "bc": "periodic", "order": cl.get("order")}
    P = M @ A                                              # rows: the cluster's periods
    mb = spin_model.load(str(path), big)
    Pb = 3 * P
    R = np.asarray(mb.geometry["positions"], dtype=float)
    Pinv, Pbinv = np.linalg.inv(P), np.linalg.inv(Pb)
    terms, _ = mb.canonical()
    r = np.zeros(A.shape[0])
    for _, ops in terms:
        sites = sorted({s for _, s in ops})
        for a, b in itertools.combinations(sites, 2):
            gb = (R[b] - R[a]) @ Pbinv
            d = (gb - np.rint(gb)) @ Pb                    # the pair's displacement, unwrapped
            r = np.maximum(r, np.abs(d @ Pinv))
    live = r > 1e-12
    if not np.any(live):
        return 10 ** 9, "no term joins two sites"
    k = int(min(np.ceil(1.0 / r[live] - 1e-9)))
    return k, (f"a set of terms wrapping around the cluster needs at least {k} terms (each term spans at most "
               f"{', '.join(f'{x:.3g}' for x in r)} of the cluster periods)")
