# Probe run by spin_suite in dmrg_suite's own environment (python -c <this> OUT MODEL CLUSTER_JSON): writes dmrg_suite's
# own answers to OUT as JSON, each from the code path the corresponding run takes:
#   ground_state  dmrg_suite.spinmodel.support(spec): every backend and symmetry, claims or the reason it refuses;
#   realtime      dmrg_suite.evolve.support(spec, method, backend, imaginary=False) for tenpy tdvp and tebd,
#                 itensors tdvp, block2 tdvp (real-time evolution: correlators and quenches);
#   purification  thermal.cool's path: thermal.doubled(spec), then evolve.support(doubled, default_cooling(spec)
#                 .method, "tenpy", imaginary=True);
#   ddmrg         ddmrg.to_chain(spec, "none") (the correction-vector engine's own check).
# A ValueError from dmrg_suite's reader (its refusal of the file as a whole) is recorded as such; any other error
# fails the call. Standard library and dmrg_suite only.
import json
import sys

out, path, cluster = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
res = {"probe": "dmrg_support/1"}
import dmrg_suite  # noqa: E402
import spin_model  # noqa: E402
from dmrg_suite import evolve, provenance, spinmodel, thermal  # noqa: E402
from dmrg_suite.backends import Unsupported  # noqa: E402

res["version"] = getattr(dmrg_suite, "__version__", "unknown")
res["commit"], res["dirty"] = provenance.suite_commit()
res["spin_model_version"] = spin_model.__version__
res["spin_model_commit"] = spin_model.commit()


def verdict(ok, why):
    return {"claims": bool(ok), "reason": str(why)}


try:
    spec = spinmodel.load(path, cluster)
    res["refused"] = None
except ValueError as e:
    spec = None
    res["refused"] = f"{type(e).__name__}: {e}"
if spec is not None:
    res["spin_model_hash"] = spinmodel.spin_model_hash(spec)
    res["infinite"] = bool(spec.infinite)
    res["ground_state"] = spinmodel.support(spec)
    rt = []
    for backend, method in (("tenpy", "tdvp"), ("tenpy", "tebd"), ("itensors", "tdvp"), ("block2", "tdvp")):
        ok, why = evolve.support(spec, method, backend, False)
        rt.append({"engine": f"{backend}/{method}", **verdict(ok, why)})
    res["realtime"] = rt
    try:
        spec2 = thermal.doubled(spec, 1.0, 0.0)
        method = thermal.default_cooling(spec).method
        ok, why = evolve.support(spec2, method, "tenpy", True)
        res["purification"] = {"method": method, **verdict(ok, why)}
    except Unsupported as e:
        res["purification"] = {"method": None, **verdict(False, f"Unsupported: {e}")}
    try:
        from dmrg_suite import ddmrg
        ddmrg.to_chain(spec, "none")
        res["ddmrg"] = verdict(True, "")
    except Unsupported as e:
        res["ddmrg"] = verdict(False, f"Unsupported: {e}")
with open(out, "w") as f:
    json.dump(res, f, default=str)
