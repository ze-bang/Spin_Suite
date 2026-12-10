"""dmrg_suite's own answers, called directly in dmrg_suite's environment (not through spin_suite), for the tier-0
comparison:  python native_dmrg.py OUT.jsonl MODEL.json ...
One JSON line per model: the spin_model hash dmrg_suite gives, spinmodel.support(spec) (ground states, every
backend and symmetry), evolve.support(spec, method, backend, imaginary=False) for every method and backend, the
purification path (thermal.doubled, then evolve.support on the doubled spec, imaginary time) and DDMRG's
to_chain check."""
import json
import sys

import dmrg_suite
from dmrg_suite import evolve, provenance, spinmodel, thermal
from dmrg_suite.backends import Unsupported

out = open(sys.argv[1], "w")
sha, dirty = provenance.suite_commit()
for path in sys.argv[2:]:
    rec = {"model": path, "version": dmrg_suite.__version__, "commit": sha, "dirty": dirty}
    try:
        spec = spinmodel.load(path)
    except ValueError as e:
        rec["refused"] = f"{type(e).__name__}: {e}"
        out.write(json.dumps(rec) + "\n")
        continue
    rec["spin_model_hash"] = spinmodel.spin_model_hash(spec)
    rec["ground_state"] = spinmodel.support(spec)
    rec["evolve"] = {}
    for method in evolve.METHODS:
        for backend in ("tenpy", "itensors", "block2"):
            ok, why = evolve.support(spec, method, backend, False)
            rec["evolve"][f"{backend}/{method}"] = {"claims": bool(ok), "reason": why}
    try:
        spec2 = thermal.doubled(spec, 1.0, 0.0)
        cfg = thermal.default_cooling(spec)
        ok, why = evolve.support(spec2, cfg.method, "tenpy", True)
        rec["purification"] = {"claims": bool(ok), "reason": why}
    except Unsupported as e:
        rec["purification"] = {"claims": False, "reason": f"Unsupported: {e}"}
    try:
        from dmrg_suite import ddmrg
        ddmrg.to_chain(spec, "none")
        rec["ddmrg"] = {"claims": True, "reason": ""}
    except Unsupported as e:
        rec["ddmrg"] = {"claims": False, "reason": f"Unsupported: {e}"}
    out.write(json.dumps(rec) + "\n")
out.close()
