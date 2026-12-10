# Runner run by spin_suite in qmc_suite's own environment: python -c <this> OUT REQUEST_JSON, in a run folder.
# Standard library, numpy and qmc_suite only. It runs qmc_suite's own engines and writes their numbers to OUT (JSON),
# in qmc_suite's conventions (qmc-gsse: per site; GFMC: total energy); spin_suite's adapter (adapters/qmc.py,
# read_*) turns them into the shared vocabulary. Request (written by the adapter):
#   model, cluster          the spin_model/1 file and the task's cluster (null: the file's own)
#   mode                    "gsse" (qmc-gsse at the temperatures T, optionally with sectors) or "gfmc"
#   T, sectors              qmc-gsse temperatures (ascending) and total-S^z sectors (or null)
#   seeds, sweeps, therm, bin    one qmc-gsse run per seed (stream 0), each in its own folder
#   pattern                 optional qmc-gsse pattern= (file:<path>): the staggering of Ms, Ms2
#   gfmc                    {walkers, n_eq, n_meas, seed, dtau}: GFMC options
import json
import os
import sys
import time

import numpy as np

out, req_path = sys.argv[1], sys.argv[2]
req = json.loads(open(req_path).read())
import qmc_suite  # noqa: E402
from qmc_suite import spinmodel as smf  # noqa: E402

rec = {"runner": "qmc_run/1", "version": getattr(qmc_suite, "__version__", "unknown"), "commit": qmc_suite.commit()}
rec.update(smf.provenance())
m = smf.load(req["model"], req.get("cluster"))
rec["spin_model_hash"], rec["N"] = m.hash, int(m.N)
t0 = time.time()


def arr(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, dtype=float).ravel()]


if req["mode"] == "gsse":
    rec["runs"] = []
    for seed in req["seeds"]:
        opts = {}
        if req.get("sectors") is not None:
            opts["sectors"] = req["sectors"]
        if req.get("pattern"):
            opts["pattern"] = req["pattern"]           # staggering weights of Ms (file:<path>, one number per site)
        r = smf.run_gsse(req["model"], f"gsse_s{seed}", req["T"], cluster=req.get("cluster"), sweeps=req["sweeps"],
                         therm=req["therm"], bin=req["bin"], seed=int(seed), stream=0, **opts)
        rec["runs"].append({"seed": int(seed), "T": arr(r.T), "mean": {k: arr(v) for k, v in r.mean.items()},
                            "error": {k: arr(v) for k, v in r.error.items()}, "flags": list(r.flags),
                            "build": r.manifest.get("build"), "gauge": r.manifest.get("gauge")})
elif req["mode"] == "gfmc":
    from qmc_suite import Cluster, gfmc
    qm = smf.to_qmc_model(req["model"], req.get("cluster"))
    cert = smf.sm().sign_certificate(m)
    if not cert.get("sign_free"):
        raise SystemExit("qmc_run: GFMC is run here only on sign-free models (spin_model's certificate)")
    rot = set(cert.get("gauge", []))
    qm.gauge = [-1 if i in rot else 1 for i in range(qm.n)]
    g = dict(req["gfmc"])
    res = gfmc.run(gfmc.from_model(Cluster.named(f"chain:L={qm.n}"), qm), gfmc.Uniform(), "gfmc", device="cpu",
                   quiet=1, **g)
    rec["gfmc"] = {"E": res["E"], "flags": res.get("flags"), "estimate_kind": res.get("estimate_kind"),
                   "tau_int_emix": res.get("tau_int_emix"), "seconds": res.get("seconds"), "gauge": sorted(rot),
                   "options": g}
else:
    raise SystemExit(f"qmc_run: unknown mode {req['mode']!r}")
rec["wall_s"] = round(time.time() - t0, 2)
with open(out, "w") as f:
    json.dump(rec, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
