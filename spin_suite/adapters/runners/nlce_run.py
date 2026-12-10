# Runner run by spin_suite in QED_NLCE_Spin's own environment: python -c <this> OUT REQUEST_JSON, in a run folder.
# Standard library, numpy, qed_nlce and spin_model only. It runs the code's own expansion,
# qed_nlce.spinmodel.run.run(doc, expansion, max_order, T), and writes its numbers to OUT (JSON), in the code's
# conventions (per lattice site, k_B = 1, the file's energy unit, the file's constant per site included in the energy
# and the free energy); spin_suite's adapter (adapters/nlce.py, read_thermo) turns them into the shared vocabulary.
# It writes no other file: the code's cluster table (one row per cluster) is summarised, not copied.
# Request (written by the adapter):
#   model          the spin_model/1 file (absolute path; lattice form)
#   cluster        the task's cluster, or null (the file's own). The NLCE expands the infinite lattice and ignores it;
#                  it is put into the document (spin_model.with_cluster) so that the record's model hash is the suite's
#   expansion      "site", "bond", or bond/plaquette type names of the file, comma separated
#   max_order      the largest order (>= 1)
#   temperatures   the task's temperatures (ascending, > 0)
# Record (OUT):
#   runner, qed_nlce_version, t3_commit (QED_NLCE_Spin's commit), qed_version, qed_core (qed._core.__file__),
#   qed_commit (QED_Spin's commit, if it says), expansion, max_order, orders (the orders of the partial sums), T,
#   partial_sums {prop: [n_orders][nT]}, euler {prop: [nT]}, wynn {prop: [nT]} with prop in energy, specific_heat,
#   entropy, free_energy (a non-finite number is null), resummation, constant_per_site, model (the code's record of
#   the model), model_hash (the spin_model hash of the document it ran, task cluster included), n_clusters,
#   largest_cluster_sites, clusters_per_order, ed_seconds, seconds (the code's), wall_s, log (its last lines);
#   or {runner, qed_nlce_version, t3_commit, refused: "<type>: <message>"} when the code refuses the run
#   (RefusedModel) or cannot diagonalize (QED_Spin does not import). Any other error fails the call.
import json
import sys
import time

import numpy as np

out, req_path = sys.argv[1], sys.argv[2]
with open(req_path) as f:
    req = json.load(f)
t0 = time.time()
import qed_nlce  # noqa: E402
from qed_nlce.spinmodel.lattice import RefusedModel  # noqa: E402
# by name: the package attribute qed_nlce.spinmodel.run is the function run(), not the module
from qed_nlce.spinmodel.run import read_document, run, t3_commit  # noqa: E402

rec = {"runner": "nlce_run/1", "qed_nlce_version": getattr(qed_nlce, "__version__", "unknown"),
       "t3_commit": t3_commit()}
lines = []


def log(s):
    lines.append(str(s))
    print(s, file=sys.stderr, flush=True)


def fin(x):
    """Nested lists of floats, null for a non-finite number."""
    a = np.asarray(x, dtype=float)
    if a.ndim > 1:
        return [fin(r) for r in a]
    return [float(v) if np.isfinite(v) else None for v in a.ravel()]


def write(r):
    with open(out, "w") as f:
        json.dump(r, f, default=str)


try:
    doc = read_document(req["model"])
    if req.get("cluster") is not None and isinstance(doc, dict) and "lattice" in doc:
        import spin_model
        doc = spin_model.with_cluster(doc, req["cluster"])
    res = run(doc, req["expansion"], int(req["max_order"]), np.asarray(req["temperatures"], dtype=float),
              workers=1, threads=1, log=log)
except (RefusedModel, ImportError) as e:
    rec["refused"] = f"{type(e).__name__}: {e}"
    rec["log"] = lines[-20:]
    write(rec)
    sys.exit(0)

import qed  # noqa: E402  (imported by the run already)

rec["qed_version"] = res.get("qed_version", getattr(qed, "__version__", "unknown"))
rec["qed_core"] = getattr(getattr(qed, "_core", None), "__file__", None)
try:
    from qed._support import commit as _qed_commit
    rec["qed_commit"] = _qed_commit()
except Exception:  # noqa: BLE001 - provenance only
    rec["qed_commit"] = None
rec.update(expansion=res["expansion"], max_order=int(res["max_order"]), orders=[int(o) for o in res["orders"]],
           T=fin(res["T"]), partial_sums={p: fin(v) for p, v in res["partial_sums"].items()},
           euler={p: fin(v) for p, v in res["euler"].items()}, wynn={p: fin(v) for p, v in res["wynn"].items()},
           resummation=res.get("resummation"), constant_per_site=res.get("constant_per_site"), model=res["model"],
           model_hash=res["model"].get("model_hash_default_cluster"))
rows = res.get("clusters") or []
per_order = {}
for r in rows:
    per_order[str(r["order"])] = per_order.get(str(r["order"]), 0) + 1
rec.update(n_clusters=len(rows), largest_cluster_sites=max((int(r["n_sites"]) for r in rows), default=0),
           clusters_per_order=per_order, ed_seconds=round(sum(float(r.get("seconds") or 0.0) for r in rows), 3),
           seconds=res.get("seconds"), wall_s=round(time.time() - t0, 2), log=lines[-20:])
write(rec)
