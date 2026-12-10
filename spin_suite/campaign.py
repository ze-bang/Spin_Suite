"""What one batch job of a campaign runs (``spin-suite campaign-run``; the scripts of spin_suite.jobs call it).

    spin-suite campaign-run CAMPAIGN_DIR/spec.json --id tri-dmrg-gs        # one run, into results/<id>/
    spin-suite campaign-run CAMPAIGN_DIR/spec.json --smoke-all --workers 8  # the gate: every run on its smoke cluster

A run is ``spin_suite.runs.run`` on the run's model, cluster, tasks, codes and options. It writes into
<campaign_dir>/results/<id>/ (smoke runs: <campaign_dir>/gate/smoke/<id>/): one suite.result/1 file per code
(<id>-<code>.h5), the run report (<id>.json: what ran, what was refused, what failed, the result files), and each
code's work folder packed into one tarball (<id>-<code>-work.tar.gz), the folder removed (file-count limits).
Exit code 0 only when every task ran for every code (nothing refused, failed, not run or unanswered)."""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import jobs
from . import tasks as tk


def load(spec_path) -> dict:
    return json.loads(Path(spec_path).read_text())


def find(spec: dict, run_id: str) -> dict:
    for r in spec["runs"]:
        if r["id"] == run_id:
            return r
    raise KeyError(f"no run {run_id!r} in the campaign (have {[r['id'] for r in spec['runs']]})")


def outcome(report: dict) -> list:
    """Problems of a run report: every code must have answered and run every task."""
    probs = []
    for code, rec in report.get("codes", {}).items():
        if not rec.get("answered"):
            probs.append(f"{code}: " + (f"not answering ({rec['not_answering']})" if "not_answering" in rec
                                        else f"support failed ({rec.get('error', '?')})"))
            continue
        if rec.get("error"):
            probs.append(f"{code}: {rec['error']}")
        for x in rec.get("refused", []):
            probs.append(f"{code} {x['task']}: refused ({'; '.join(x['reasons'])[:300]})")
        for x in rec.get("not_run", []):
            probs.append(f"{code} {x['task']}: not run ({x['why'][:300]})")
        for x in rec.get("failed", []):
            probs.append(f"{code} {x['task']}: FAILED {x['error'][:500]}")
        if "file" not in rec:
            probs.append(f"{code}: no result file")
    return probs


def pack_work(out: Path, stem: str, code: str) -> str | None:
    """Pack <stem>-<code>.work into <stem>-<code>-work.tar.gz and remove the folder."""
    w = out / f"{stem}-{code}.work"
    if not w.is_dir():
        return None
    tgz = out / f"{stem}-{code}-work.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(w, arcname=w.name)
    shutil.rmtree(w)
    return str(tgz)


def run_one(spec: dict, r: dict, out: Path, *, log=print) -> dict:
    """One run of the campaign into folder ``out``; returns its report (also written to <out>/<id>.json)."""
    from . import runs
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks_ = [tk.from_dict(t) for t in r["tasks"]]
    rep = {"id": r["id"], "model": r["model"], "cluster": r["cluster"], "codes": {}, "options": r["options"],
           "suite_commit": spec.get("suite", {}).get("commit"), "job": os.environ.get("SLURM_JOB_ID"),
           "threads": os.environ.get("SPIN_SUITE_THREADS")}
    try:
        res = runs.run(r["model"], tasks_, out, codes=r["codes"], options=r["options"], stem=r["id"], log=log)
        rep["codes"] = res["codes"]
        rep["hash"] = res["hash"]
    except Exception as e:  # noqa: BLE001 - recorded: the run report says what broke
        import traceback
        rep["error"] = f"{type(e).__name__}: {e}"
        rep["trace"] = traceback.format_exc()[-3000:]
    for code in r["codes"]:
        try:
            tg = pack_work(out, r["id"], code)
        except OSError as e:
            tg = f"packing failed: {e}"
        if code in rep["codes"]:
            rep["codes"][code]["work"] = tg
    rep["problems"] = ([rep["error"]] if "error" in rep else []) + outcome(rep)
    rep["wall_s"] = round(time.time() - t0, 1)
    (out / f"{r['id']}.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def _smoke_worker(spec_path: str, run_id: str) -> dict:
    spec = load(spec_path)
    s = jobs.smoke_run(find(spec, run_id))
    out = Path(spec["campaign_dir"]) / "gate" / "smoke" / s["id"]
    logf = out.parent / f"{s['id']}.log"
    out.mkdir(parents=True, exist_ok=True)
    with open(logf, "w") as fh:
        rep = run_one(spec, s, out, log=lambda m: print(m, file=fh, flush=True))
    return {"id": s["id"], "problems": rep["problems"], "wall_s": rep["wall_s"]}


def smoke_all(spec_path, workers: int = 1, log=print) -> int:
    """Every run with a smoke entry, on its smoke cluster and options, ``workers`` at a time (one thread each).
    Prints one RESULT line per run; returns the number of runs with problems."""
    spec = load(spec_path)
    os.environ["SPIN_SUITE_THREADS"] = "1"
    ids = [r["id"] for r in spec["runs"] if r.get("smoke")]
    for r in spec["runs"]:
        if not r.get("smoke"):
            log(f"RESULT smoke {r['id']}: NO-SMOKE (the run has no smoke entry)")
    bad = 0
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {ex.submit(_smoke_worker, str(spec_path), i): i for i in ids}
        for f in as_completed(futs):
            try:
                rec = f.result()
            except Exception as e:  # noqa: BLE001
                rec = {"id": futs[f] + "-smoke", "problems": [f"{type(e).__name__}: {e}"], "wall_s": None}
            if rec["problems"]:
                bad += 1
                log(f"RESULT smoke {rec['id']}: FAIL ({rec['wall_s']} s)")
                for p in rec["problems"]:
                    log(f"    {p}")
            else:
                log(f"RESULT smoke {rec['id']}: PASS ({rec['wall_s']} s)")
    log(f"RESULT smoke: {len(ids) - bad} of {len(ids)} runs PASS")
    return bad


def main_run(spec_path, run_id: str) -> int:
    spec = load(spec_path)
    r = find(spec, run_id)
    out = Path(spec["campaign_dir"]) / "results" / run_id
    rep = run_one(spec, r, out)
    for p in rep["problems"]:
        print(f"PROBLEM {p}")
    print(f"RESULT run {run_id}: {'PASS' if not rep['problems'] else 'FAIL'} ({rep['wall_s']} s); "
          f"files: {[c.get('file') for c in rep['codes'].values()]}")
    return 0 if not rep["problems"] else 1
