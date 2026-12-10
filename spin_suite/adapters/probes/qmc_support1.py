# Probe run by spin_suite in qmc_suite's own environment (python -c <this> OUT MODEL CLUSTER_JSON): writes qmc_suite's
# native support/1 answer, qmc_suite.spinmodel.support_answer(model, cluster) (from main 36d4bfe), to OUT. A file
# qmc_suite refuses as a whole is already "cannot" for every task inside support_answer; a file spin_model cannot load
# raises (no hash to answer for), and the call fails. Standard library and qmc_suite only.
import json
import sys

out, path, cluster = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
from qmc_suite import spinmodel as smf  # noqa: E402

with open(out, "w") as f:
    json.dump(smf.support_answer(path, cluster), f, default=str)
