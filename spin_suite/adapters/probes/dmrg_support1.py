# Probe run by spin_suite in dmrg_suite's own environment (python -c <this> OUT MODEL CLUSTER_JSON): writes dmrg_suite's
# native support/1 answer, dmrg_suite.spinmodel.support_answer(model, cluster) (main 2147f15 and later), to
# OUT, unchanged. A file dmrg_suite refuses as a whole is already "cannot" for every
# task inside support_answer; a file spin_model cannot load raises (no hash to answer for), and the call fails.
# Standard library and dmrg_suite only.
import json
import sys

out, path, cluster = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
from dmrg_suite import spinmodel  # noqa: E402

with open(out, "w") as f:
    json.dump(spinmodel.support_answer(path, cluster), f, default=str)
