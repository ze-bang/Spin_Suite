"""Adapter for QED_NLCE_Spin (numerical linked-cluster expansion, NLCE): thermodynamics per site of the infinite
lattice, from the complete spectra of every cluster up to a chosen order, for spin-1/2 lattice-form files.

The code answers support/1 itself (``qed_nlce.support``, branch support-query 512f8a6 and later): "can" for
thermodynamics only, engine "nlce:<expansion>", with the reason of every refusal word for word as a run would print
it. The adapter passes that answer on unchanged (the planner checks it) and runs the expansion through
runners/nlce_run.py; ``read_thermo`` turns the code's partial sums into the vocabulary's per-site quantities.

The NLCE ignores the task's cluster (it expands the infinite lattice). The cluster only enters the model hash, which
the code takes from the document's own cluster: the probe and the runner therefore work on a copy of the document
with the task's cluster, so that the code's hash is the suite's (``ModelRef.hash``)."""
from __future__ import annotations

from .. import support as sup
from ..tasks import TASK_NAMES
from .base import Adapter, AdapterError, NotRun

CODE = "QED_NLCE_Spin"
DEFAULT_EXPANSION = "site"            # the code's own default (qed_nlce.spinmodel.support.DEFAULT_EXPANSION)
THERMODYNAMICS_ONLY = "NLCE gives thermodynamics only"      # the code's sentence, if the probe did not record it
# Options (spin-suite run --option QED_NLCE_Spin.max_order=7): expansion (default: the support answer's engine
# "nlce:<expansion>", else "site"; another expansion than the answer's may be refused at run time), max_order (the
# largest order: sites for the site expansion, bonds or plaquettes otherwise), timeout_s (of the runner call).
DEFAULTS = {"max_order": 5, "timeout_s": 1800}
# vocabulary name -> QED_NLCE_Spin's property (qed_nlce/spinmodel/run.py, PROPS), in the order a point lists them
PROPS = {"energy_per_site": "energy", "heat_capacity": "specific_heat", "entropy": "entropy",
         "free_energy": "free_energy"}
ASKED = {"energy": "energy_per_site", "heat_capacity": "heat_capacity"}    # given when the task asks for them
ALWAYS = ("entropy", "free_energy")                 # given always: valid thermodynamics, at no extra cost
NOT_GIVEN = ("susceptibility", "magnetization")     # the code gives neither


def default_expansion(engine) -> str:
    """The expansion named by a support answer's engine "nlce:<expansion>", else the code's default "site"."""
    e = str(engine or "")
    return e[len("nlce:"):] if e.startswith("nlce:") and len(e) > len("nlce:") else DEFAULT_EXPANSION


def refused_answer(native: dict, model_hash: str, adapter_version: str) -> dict:
    """support/1 for a file the probe could not read or give a cluster (pure). The code's own answer for an
    unreadable file is the same: "cannot" for thermodynamics with the refusal, and its "thermodynamics only" sentence
    for the other tasks. ``model_hash``: the suite's (the code never hashed the file)."""
    other = native.get("thermodynamics_only") or THERMODYNAMICS_ONLY
    tasks = {t: sup.cannot(f"{CODE}: {native['refused']}" if t == "thermodynamics" else other) for t in TASK_NAMES}
    return sup.make(code=CODE, version=str(native.get("version") or "unknown"),
                    commit=str(native.get("commit") or "unknown"), model_hash=model_hash,
                    spin_model_version=str(native.get("spin_model_version") or "unknown"), tasks=tasks,
                    answered_by=f"spin_suite {adapter_version} adapter: QED_NLCE_Spin's probe could not read the file")


class NlceAdapter(Adapter):
    """QED_NLCE_Spin through its native support/1 answer and its own expansion (``qed_nlce.spinmodel.run.run``)."""
    code = CODE
    method = "NLCE"
    probe = "nlce_support.py"
    runner = "nlce_run.py"

    def support(self, ref, profile):
        from .. import __version__
        native = self.call_probe(ref, profile)
        if native.get("refused"):
            return refused_answer(native, ref.hash, __version__)
        if native.get("schema") != "support/1":
            raise AdapterError("QED_NLCE_Spin gave no support/1 answer (a build before support-query 512f8a6?)")
        # model_hash null: the code could not read the file; support/1 allows it when every task is refused (with
        # the reasons), and the reader checks that (a "can" without a hash is a malformed answer)
        return native

    def run_task(self, req, task, profile):
        if task.name != "thermodynamics":
            raise NotRun(f"{CODE} has no {task.name} ({THERMODYNAMICS_ONLY})")
        ts = req.answer.tasks["thermodynamics"]
        expansion = str(req.opt("expansion", None) or default_expansion(ts.engine))
        max_order = int(req.opt("max_order", DEFAULTS["max_order"]))
        if max_order < 1:
            raise AdapterError(f"max_order must be at least 1, not {max_order}")
        request = {"model": req.ref.path, "cluster": req.ref.cluster, "expansion": expansion, "max_order": max_order,
                   "temperatures": [float(t) for t in task.temperatures]}
        nat = self.call_runner(req, task, profile, request, folder=f"nlce-{task.name}",
                               timeout_s=float(req.opt("timeout_s", DEFAULTS["timeout_s"])))
        if nat.get("refused"):
            raise AdapterError(f"{CODE} refused the run after answering that it can ({expansion} expansion, order "
                               f"{max_order}): {nat['refused']}")
        h = nat.get("model_hash")
        if isinstance(h, str) and len(h) == 64 and h != req.ref.hash:
            raise AdapterError(f"{CODE} ran the model with hash {h}, not the suite's {req.ref.hash}")
        try:
            pt = read_thermo(nat, task)
        except (KeyError, TypeError) as e:
            raise AdapterError(f"{CODE}'s record lacks what the adapter reads: {type(e).__name__}: {e}") from None
        pt.approximation = ts.approximation
        return pt


# ---- reading (pure) -------------------------------------------------------------------------------------------------
def _listed(x):
    """A flat list of floats, None for a non-finite number (JSON-safe convergence records)."""
    import numpy as np
    a = np.asarray(x, dtype=float).ravel()
    return [float(v) if np.isfinite(v) else None for v in a]


def read_thermo(native: dict, task, N_hint=None):
    """The thermodynamics point from the runner's record (pure; unit-tested on synthetic records).

    value: S_n, the partial sum at the highest order n = max_order, per lattice site (k_B = 1, the file's energy
    unit; the code adds the file's constant per site to the energy and the free energy); error: |S_n - S_{n-1}|, the
    change from the previous order (absent with a single order). energy_per_site and heat_capacity when the task asks
    for them; entropy and free_energy always. ``N_hint`` is not used: the values are per site of the infinite
    lattice, not of a cluster of N sites."""
    import numpy as np
    from .. import result as R
    T = np.asarray(task.temperatures, dtype=float)
    Tn = np.asarray(native["T"], dtype=float)
    if Tn.shape != T.shape or not np.all(np.abs(Tn - T) <= 1e-12 * np.abs(T)):      # a null (NaN) T fails too
        raise AdapterError("QED_NLCE_Spin's temperatures differ from the task's")
    orders = [int(o) for o in native["orders"]]
    if not orders:
        raise AdapterError("QED_NLCE_Spin's record has no orders")
    n, exp = int(native["max_order"]), str(native["expansion"])
    ps = native["partial_sums"]
    S = {}
    for name, prop in PROPS.items():
        if prop not in ps:
            continue
        a = np.asarray(ps[prop], dtype=float)
        if a.shape != (len(orders), len(T)):
            raise AdapterError(f"QED_NLCE_Spin's {prop} partial sums have shape {a.shape}, not (orders, T) = "
                               f"{(len(orders), len(T))}")
        S[name] = a
    names = [v for k, v in ASKED.items() if k in task.observables] + [a for a in ALWAYS if a in S]
    lacking = [nm for nm in names if nm not in S]
    if lacking:
        raise AdapterError(f"QED_NLCE_Spin's record has no partial sums of {[PROPS[nm] for nm in lacking]}")
    est = {"kind": "truncated", "control": {"order": n, "expansion": exp}}
    note = (f"infinite-lattice NLCE ({exp} expansion), raw partial sum at order {n} (Euler and Wynn resummations "
            "recorded in convergence)")
    obs = []
    for nm in names:
        a = S[nm]
        err = np.abs(a[-1] - a[-2]) if a.shape[0] >= 2 else None
        obs.append(R.Observable(nm, a[-1], est, axes={"T": T}, error=err,
                                note=note + ("; the file's constant per site included"
                                             if nm in ("energy_per_site", "free_energy") else "")))
    resum = {k: {nm: _listed(native[k][p]) for nm, p in PROPS.items() if p in (native.get(k) or {})}
             for k in ("euler", "wynn")}
    conv = {"orders": orders,
            "last_order_change": {nm: (_listed(a[-1] - a[-2]) if a.shape[0] >= 2 else None) for nm, a in S.items()},
            "euler": resum["euler"], "wynn": resum["wynn"], "resummation": native.get("resummation"),
            "n_clusters": native.get("n_clusters"), "largest_cluster_sites": native.get("largest_cluster_sites"),
            "clusters_per_order": native.get("clusters_per_order"), "seconds": native.get("seconds"),
            "not_given": [o for o in task.observables if o in NOT_GIVEN] + [a for a in ALWAYS if a not in S]}
    params = {"expansion": exp, "max_order": n, "qed_version": native.get("qed_version"),
              "qed_core": native.get("qed_core"), "qed_commit": native.get("qed_commit"),
              "t3_commit": native.get("t3_commit")}
    return R.Point(task=task.to_dict(), observables=obs, engine=f"nlce:{exp}", parameters=params, convergence=conv,
                   validation=R.unvalidated(f"NLCE truncated at order {n}; trustworthy only where successive orders "
                                            "agree (see error)"))
