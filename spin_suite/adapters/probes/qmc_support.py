# Probe run by spin_suite in qmc_suite's own environment (python -c <this> OUT MODEL CLUSTER_JSON): writes qmc_suite's
# own answers to OUT as JSON. It calls qmc_suite.spinmodel.support() (which engine claims the model, and why each
# other one refuses it) and certificate() (the QMC sign certificate), and records the version and the commit.
# A ValueError from qmc_suite (its refusal of the file as a whole) is recorded as such; any other error fails the
# call. Standard library and qmc_suite only.
import json
import os
import subprocess
import sys

out, path, cluster = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
res = {"probe": "qmc_support/1"}
import qmc_suite  # noqa: E402
from qmc_suite import spinmodel as smf  # noqa: E402

res["version"] = getattr(qmc_suite, "__version__", "unknown")
src = os.path.dirname(os.path.abspath(qmc_suite.__file__))
try:
    g = lambda *a: subprocess.run(["git", "-C", src, *a], capture_output=True, text=True, timeout=30).stdout.strip()  # noqa: E731
    res["commit"] = g("rev-parse", "HEAD") or "unknown"
    res["dirty"] = bool(g("status", "--porcelain", "--untracked-files=no"))
except Exception:  # noqa: BLE001
    res["commit"], res["dirty"] = "unknown", None
res.update(smf.provenance())
try:
    m = smf.load(path, cluster)
    res["support"] = smf.support(m)
    res["sign_free"] = bool(smf.certificate(m)["sign_free"])
    res["refused"] = None
except ValueError as e:
    res["refused"] = f"{type(e).__name__}: {e}"
with open(out, "w") as f:
    json.dump(res, f, default=str)
