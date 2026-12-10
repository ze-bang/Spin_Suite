"""Run the codes that can do a request, and write one ``suite.result/1`` file per code (``spin-suite run``).

    from spin_suite import runs, tasks
    rep = runs.run("model.json", [tasks.make("ground_state", cluster={"L": [10], "bc": "periodic"})],
                   out_dir="results", codes=["dmrg_suite", "qmc_suite"])
    rep["codes"]["dmrg_suite"]["file"]          # results/<model>-dmrg_suite.h5

For each code: ask its support/1 answer (``spin_suite.plan`` rules: a "cannot" is never run, a code that does not
answer is never run); run each task it can do, through its adapter, each in its own environment; record every
refusal with the code's reasons, every adapter limitation (``NotRun``) and every failure in the file's ``run``
block. With ``reference=True`` the reference ED (``spin_suite.reference``) writes its own file beside them.

Every task of one call must use the same cluster (one model per call)."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from . import model as mdl
from . import profile as prof
from . import provenance as pv
from . import result as R
from . import support as sup
from .adapters import AdapterError, NotAnswering, all_adapters, by_code
from .adapters.base import NotRun, RunRequest


class RunError(ValueError):
    """The request itself is malformed (tasks with different clusters, unknown code)."""


def _cluster_of(tasks_) -> dict | None:
    cl = {json.dumps(t.cluster, sort_keys=True) for t in tasks_}
    if len(cl) != 1:
        raise RunError("every task of one run must use the same cluster")
    return tasks_[0].cluster


def run(model_path, tasks_, out_dir, *, codes=None, profile=None, options=None, reference=False, stem=None,
        log=print, adapters=None) -> dict:
    """Run ``tasks_`` on the model with every code (or ``codes``) that can; write the result files into
    ``out_dir``. ``options``: {code: {option: value}} passed to the adapters; ``adapters``: Adapter objects to use
    instead of the connected codes (tests). Returns a report dict."""
    tasks_ = list(tasks_)
    cluster = _cluster_of(tasks_)
    ref = mdl.load(model_path, cluster)
    profile = profile if isinstance(profile, prof.Profile) else prof.load(profile)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or Path(model_path).stem
    if adapters is None:
        adapters = by_code(codes) if codes is not None else all_adapters()
    report = {"model": str(model_path), "hash": ref.hash, "cluster": cluster, "codes": {}}
    for ad in adapters:
        rec = {"method": ad.method, "answered": False, "ran": [], "refused": [], "not_run": [], "failed": []}
        report["codes"][ad.code] = rec
        try:
            ans = sup.read(ad.support(ref, profile))
        except NotAnswering as e:
            rec["not_answering"] = str(e)
            log(f"{ad.code}: not answering ({e})")
            continue
        except (AdapterError, sup.SupportError) as e:
            rec["error"] = str(e)
            log(f"{ad.code}: support failed: {e}")
            continue
        rec["answered"] = True
        if ans.model_hash is not None and ans.model_hash != ref.hash:     # None: the code could not read the file
            rec["error"] = f"the code answered for model hash {ans.model_hash}, not {ref.hash}"
            log(f"{ad.code}: {rec['error']}")
            continue
        wd = out / f"{stem}-{ad.code}.work"
        req = RunRequest(ref=ref, answer=ans, workdir=wd, options=dict((options or {}).get(ad.code, {})))
        points = []
        t0 = time.time()
        for t in tasks_:
            ts = ans.tasks[t.name]
            if not ts.can:
                rec["refused"].append({"task": t.name, "reasons": list(ts.reasons)})
                log(f"{ad.code} {t.name}: cannot ({'; '.join(ts.reasons)[:200]})")
                continue
            t1 = time.time()
            try:
                pt = ad.run_task(req, t, profile)
                pt.engine = pt.engine or ts.engine
                if pt.approximation is None and ts.approximation:
                    pt.approximation = ts.approximation
                pt.convergence.setdefault("wall_s", round(time.time() - t1, 2))
                p = R.Result(model=R.model_record(ref), run={"method": "-", "code": "-", "code_version": "-",
                                                             "code_commit": "-", "environment": {}},
                             points=[pt]).problems()
                if p:
                    raise AdapterError("the adapter's point is malformed: " + "; ".join(p[:6]))
                points.append(pt)
                rec["ran"].append(t.name)
                log(f"{ad.code} {t.name}: ran in {time.time() - t1:.1f} s")
            except NotRun as e:
                rec["not_run"].append({"task": t.name, "why": str(e)})
                log(f"{ad.code} {t.name}: not run ({e})")
            except Exception as e:  # noqa: BLE001 - a failed task is recorded, the others still run
                rec["failed"].append({"task": t.name, "error": f"{type(e).__name__}: {e}",
                                      "trace": traceback.format_exc()[-3000:]})
                log(f"{ad.code} {t.name}: FAILED {type(e).__name__}: {str(e)[:300]}")
        run_block = {"method": ad.method, "code": ad.code, "code_version": ans.version, "code_commit": ans.commit,
                     "environment": ad.run_environment(profile), **{k: v for k, v in pv.host().items()
                                                                     if k in ("host", "job")},
                     "wall_s": round(time.time() - t0, 2), "refused": rec["refused"], "not_run": rec["not_run"],
                     "failed": [{k: v for k, v in f.items() if k != "trace"} for f in rec["failed"]]}
        res = R.Result(model=R.model_record(ref), run=run_block, points=points,
                       positions=R.positions_of(ref.model))
        rec["file"] = str(res.write(out / f"{stem}-{ad.code}.h5"))
    if reference:
        from . import reference as refmod
        t0 = time.time()
        res = refmod.result(ref, tasks_)
        res.run["wall_s"] = round(time.time() - t0, 2)
        report["reference"] = {"file": str(res.write(out / f"{stem}-reference.h5")),
                               "skipped": res.run.get("skipped", [])}
    return report
