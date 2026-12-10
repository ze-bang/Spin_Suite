# Probe run by spin_suite in QED_NLCE_Spin's own environment (python -c <this> OUT MODEL CLUSTER_JSON): writes the
# code's native support/1 answer, qed_nlce.support(model, max_order=MAX_ORDER) (branch support-cost-shape 6b1a45b and
# later), to OUT, unchanged. MAX_ORDER is the adapter's default order (adapters/nlce.py DEFAULTS): the cost is then
# {core_hours: null, memory_gb: null, max_order, clusters, largest_cluster_sites} (before 6b1a45b it lacked the two
# keys support/1 requires). It is asked without an expansion: the answer is for
# the code's default, the site expansion (engine "nlce:site").
# The code hashes the document's own cluster, and the suite compares that hash with the model's under the task's
# cluster. So when the task names a cluster, the probe writes a copy of the lattice-form document with that cluster
# (spin_model.with_cluster) into its working folder and asks about the copy. The NLCE itself expands the infinite
# lattice and ignores the cluster either way.
# A ValueError (qed_nlce's RefusedModel, spin_model's ModelError, a file that is not JSON) or an OSError while the probe
# reads the file is recorded as {"refused": "<type>: <message>"} with the code's name, version, commit and its
# "thermodynamics only" sentence; any other error fails the call. Standard library, qed_nlce and spin_model only.
import json
import os
import sys

out, path, cluster = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
MAX_ORDER = 5
import qed_nlce  # noqa: E402

try:
    target = path
    if cluster is not None:
        with open(path) as f:
            doc = json.load(f)
        if isinstance(doc, dict) and "lattice" in doc:
            import spin_model
            target = os.path.join(os.getcwd(), "model_with_task_cluster.json")
            with open(target, "w") as f:
                json.dump(spin_model.with_cluster(doc, cluster), f)
    res = qed_nlce.support(target, max_order=MAX_ORDER)
except (ValueError, OSError) as e:
    # by name: the package attributes qed_nlce.spinmodel.run and .support are the functions, not the modules
    from qed_nlce.spinmodel.run import t3_commit
    from qed_nlce.spinmodel.support import CODE, THERMODYNAMICS_ONLY
    res = {"refused": f"{type(e).__name__}: {e}", "code": CODE, "version": getattr(qed_nlce, "__version__", "unknown"),
           "commit": t3_commit(), "thermodynamics_only": THERMODYNAMICS_ONLY}
    try:
        import spin_model
        res["spin_model_version"] = spin_model.__version__
    except ImportError:
        res["spin_model_version"] = "unknown"
with open(out, "w") as f:
    json.dump(res, f, default=str)
