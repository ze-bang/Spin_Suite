"""Stage U2 tier 0 (docs/validation.md): every model of cases.json on its small cluster, every task, every code; each code that
says "can" runs (in its own environment, through its adapter) and is compared with the reference ED; each "cannot"
must carry its reasons. Run in the suite's environment, inside a batch job (never on a login node or the PI's PC):

    python validation/tier0/tier0.py OUT_DIR [--workers N] [--only NAME,...] [--codes CODE,...]

Writes, under OUT_DIR: <case>/ (one suite.result/1 file per code and the reference's, <case>-compare.csv/.json/.png),
tier0.json (every verdict) and prints one RESULT line per case and check, and a final RESULT line. Acceptance (fixed
before the run):
  ran          every task a code says "can" ran, or is listed as an adapter limitation (LIMIT, reported; not a pass)
  agree        no DISAGREE row in any comparison (tolerances: spin_suite.compare)
  refused      every "cannot" carries at least one reason
  classical    the classical code's energies of fixed configurations equal spin_model.classical_energy to 1e-12
  hash         every result file's model hash = spin_model's hash of the case's model and cluster
  files        every result file reads back through the suite.result/1 reader
  known        a FAIL that known_issues.json lists (a code says "can" and then fails: that code's own bug, reported to
               its maintainers; the suite does not work around it) is reported as KNOWN-ISSUE, with the entry's
               description, and does not fail tier 0; an entry that no longer fails is reported as KNOWN-ISSUE-GONE
               (remove it); an entry whose code is not run on the case (--codes, the case's "codes") is not
               judged. Both are counted in the final RESULT line. An entry of kind "disagree" does the same for
               a DISAGREE row, only for its observables and only while every point of that task carries the code's
               own "not converged" (validation status unvalidated, the entry's 'match' strings in its why_not): a
               converged answer that disagrees stays DISAGREE.
  skipped      a case's "skip" ({code: {task: {why, covered_by}}}) keeps that code from running that task on the case's
               cluster, reported as SKIPPED with the reason; 'covered_by' names the case (same model, a cluster on
               which the method is controlled) where that code runs that task and is judged. A case's "codes" limits
               the codes run on it (such a covering case runs only the code it covers); "name" names a case that
               reuses another case's model.
Exit code 0 only if no FAIL and no DISAGREE."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import spin_model
from spin_suite import compare as C
from spin_suite import model as mdl
from spin_suite import result as R
from spin_suite import runs, tasks

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
CODES = ["QED_Spin", "QED_NLCE_Spin", "Classical_MCMC_Spin", "qmc_suite", "dmrg_suite"]
CLASSICAL_TOL = 1e-12
KNOWN = HERE / "known_issues.json"


def model_path(case) -> str:
    return spin_model.examples.path(case["example"]) if "example" in case else str(MODELS / case["file"])


def case_name(case) -> str:
    return case.get("name") or case.get("example") or Path(case["file"]).stem


def case_codes(case, codes) -> list:
    """The codes run on this case: ``codes``, limited to the case's own "codes" when it lists them."""
    mine = case.get("codes")
    return [k for k in codes if mine is None or k in mine]


def skipped(case, code) -> dict:
    """{task: {why, covered_by}}: the tasks this code does not run on this case (the case's "skip")."""
    return dict((case.get("skip") or {}).get(code or "", {}))


def runs_any(case, code) -> bool:
    """Whether this code has a task left to run on this case (the reference always has)."""
    return code is None or not set(case["tasks"]) <= set(skipped(case, code))


def build_tasks(case, params) -> list:
    """The case's tasks with tier 0's parameters (the same for every method), scaled by the coupling scale J."""
    ref = mdl.load(model_path(case), case.get("cluster"))
    m = ref.model
    J = C.coupling_scale(m)
    cons = bool(spin_model.checks.conserves_sz(m))
    two_tot = sum(m.twoS)
    geo = m.geometry or {}
    dim = len(geo.get("vectors", [])) if geo.get("positions") else 0
    cl = case.get("cluster")
    out = []
    for name in case["tasks"]:
        if name == "ground_state":
            obs = ["energy", "gap", "correlations", "order_parameters"]
            kw = {}
            if dim:
                obs.append("structure_factor")
                kw["wavevectors"] = [[0.0] * dim, [0.5] * dim]
            sector = {"Sz": 0} if cons and two_tot % 2 == 0 else None
            out.append(tasks.make(name, cluster=cl, observables=obs, sector=sector, **kw))
        elif name == "spectrum":
            if cons:
                base = 0.0 if two_tot % 2 == 0 else 0.5
                secs = [{"Sz": base}, {"Sz": base + 1}]
            else:
                secs = None
            out.append(tasks.make(name, cluster=cl, levels=params["spectrum_levels"], sectors=secs))
        elif name == "thermodynamics":
            Ts = [J * t for t in (params["T_ladder_low"] if case.get("low_T") else params["T_ladder"])]
            out.append(tasks.make(name, cluster=cl, temperatures=Ts,
                                  observables=["energy", "heat_capacity", "entropy", "susceptibility",
                                               "magnetization"]))
        elif name == "dynamics":
            f = params["frequencies"]
            om = list(np.linspace(f["start"] * J, f["stop"] * J, f["num"]))
            out.append(tasks.make(name, cluster=cl, wavevectors=case["dyn_q"], frequencies=om, temperature=0.0,
                                  components=["zz"]))
        elif name == "quench":
            tm = params["times"]
            n = int(round(tm["stop"] / tm["step"]))
            out.append(tasks.make(name, cluster=cl, times=[k * tm["step"] / J for k in range(n + 1)],
                                  initial={"kind": "product", "state": "neel"}, A="Sz", B="Sz", site=0))
        elif name == "classical_order":
            Ts = [J * t for t in params["T_ladder"]]
            out.append(tasks.make(name, cluster=cl, quantities=["ground_states", "ordering_temperature"],
                                  temperatures=Ts, spin_length="S"))
        else:
            raise ValueError(f"unknown task {name}")
    return out


def tasks_for(case, params, code) -> list:
    """The tasks this code (None: the reference) runs on this case: the case's tasks less those it skips."""
    skip = skipped(case, code)
    return [t for t in build_tasks(case, params) if t.name not in skip]


def options_for(case, params) -> dict:
    """{code: {option: value}}: tier 0's options for every case (params.options), then the case's own."""
    out = {k: dict(v) for k, v in params.get("options", {}).items() if not k.startswith("_")}
    for k, v in case.get("options", {}).items():
        out.setdefault(k, {}).update(v)
    return out


def job(case, params, code, out_dir) -> dict:
    """One (case, code) run, or the reference (code None); returns runs.run's report (or the error)."""
    name = case_name(case)
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    log = open(d / f"{code or 'reference'}.log", "w")
    try:
        ts = tasks_for(case, params, code)
        t0 = time.time()
        rep = runs.run(model_path(case), ts, d, codes=[code] if code else [], reference=code is None, stem=name,
                       options=options_for(case, params), log=lambda s: print(s, file=log, flush=True))
        rep["wall_s"] = round(time.time() - t0, 1)
        return {"case": name, "code": code, "report": rep}
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=log)
        return {"case": name, "code": code, "error": f"{type(e).__name__}: {e}"}
    finally:
        log.close()


def load_known(path=KNOWN) -> list:
    """The entries of known_issues.json (none if the file is missing)."""
    path = Path(path)
    return json.loads(path.read_text())["issues"] if path.exists() else []


def known_issue(known, case, code, task, error):
    """The known_issues.json entry that explains this failure (same case, code and task, and every one of the entry's
    ``match`` strings in the error), or None. Entries of kind "disagree" never explain a failure."""
    for k in known:
        if (k.get("kind", "fail") == "fail" and k["case"] == case and k["code"] == code and task in k["tasks"]
                and all(m in str(error) for m in k["match"])):
            return k
    return None


def known_disagree(known, case, code, task, observables, validations):
    """The known_issues.json entry of kind "disagree" that explains these DISAGREE rows, or None: same case, code
    and task, every disagreeing observable among the entry's, and every point of the task unvalidated by the code
    itself with all of the entry's ``match`` strings in its why_not (so a converged answer is never excused)."""
    if not validations:
        return None
    for k in known:
        if (k.get("kind") == "disagree" and k["case"] == case and k["code"] == code and task in k["tasks"]
                and set(observables) <= set(k["observables"])
                and all(v.get("status") == "unvalidated" and all(m in str(v.get("why_not", "")) for m in k["match"])
                        for v in validations)):
            return k
    return None


def disagree_verdict(known, case, code, task, rows, validations) -> tuple:
    """(code, task, status, detail) for a task with DISAGREE rows: DISAGREE, or KNOWN-ISSUE (known_disagree)."""
    det = "; ".join(f"{rw.observable}: {rw.detail}" for rw in rows)
    k = known_disagree(known, case, code, task, [rw.observable for rw in rows], validations)
    if k is None:
        return (code, task, "DISAGREE", det[:600])
    found = "; ".join(repr(m) for m in k["match"])
    return (code, task, "KNOWN-ISSUE", f"{k['what']} (seen with {k['seen_with']}); the code's own validation says "
                                       f"{found}; {det}"[:600])


def failed_verdict(known, case, code, task, error) -> tuple:
    """(code, task, status, detail) of a task a code said "can" and then failed: FAIL, or KNOWN-ISSUE."""
    k = known_issue(known, case, code, task, error)
    if k is None:
        return (code, task, "FAIL", str(error)[:400])
    found = "; ".join(repr(m) for m in k["match"])
    return (code, task, "KNOWN-ISSUE", f"{k['what']} (seen with {k['seen_with']}); the error contains {found}"[:400])


def gone_verdicts(known, case, final, codes=None) -> list:
    """KNOWN-ISSUE-GONE rows for this case's entries whose task did not fail with that issue this time. ``codes``: the
    codes run on this case (``case_codes``); an entry of a code not among them is not judged (it was not run, so its
    issue can be neither seen nor gone). None: every entry's code was run."""
    hit = {(who, t) for who, t, st, _ in final if st == "KNOWN-ISSUE"}
    out = []
    for k in known:
        if k["case"] != case or (codes is not None and k["code"] not in codes):
            continue
        for t in k["tasks"]:
            if (k["code"], t) not in hit:
                st = next((s for who, tt, s, _ in final if who == k["code"] and tt == t), "not reported")
                out.append((k["code"], t, "KNOWN-ISSUE-GONE",
                            f"known_issues.json lists this failure, but this run gave {st}: remove the entry once "
                            f"the code's fix is in the frozen build"))
    return out


def classical_check(res_path, ref) -> list:
    """The classical code's energies of fixed configurations against spin_model.classical_energy (frame local)."""
    out = []
    res = R.read(res_path)
    m = ref.model
    for p in res.points:
        fixed = p.convergence.get("fixed_configurations")
        if not fixed:
            continue
        length = (p.parameters.get("sa") or {}).get("model_spin_length", "S")
        for k, f in enumerate(fixed):
            e_sm = spin_model.classical_energy(m, np.asarray(f["spins_local"]), length=length, frame="local") / m.N
            d = abs(e_sm - f["energy_per_site"])
            ok = d <= CLASSICAL_TOL * max(1.0, abs(e_sm))
            out.append({"config": k, "code": f["energy_per_site"], "spin_model": e_sm, "diff": d, "ok": ok})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--only", default="")
    ap.add_argument("--codes", default=",".join(CODES))
    a = ap.parse_args()
    spec = json.loads((HERE / "cases.json").read_text())
    params = spec["params"]
    cases = [c for c in spec["cases"] if not a.only or case_name(c) in a.only.split(",")]
    codes = a.codes.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    known = load_known()
    t0 = time.time()
    results = []
    # the heaviest jobs first (DMRG and the reference), so that the pool drains evenly
    order = [(c, None) for c in cases] + [(c, k) for k in reversed(codes) for c in cases
                                                         if k in case_codes(c, codes) and runs_any(c, k)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, c, params, k, str(out)) for c, k in order]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"# done {r['case']} {r['code'] or 'reference'}"
                  f"{' ERROR ' + r['error'] if 'error' in r else ''} ({time.time() - t0:.0f} s)", flush=True)
    summary = {"cases": {}, "counts": {}}
    bad = 0
    for c in cases:
        name = case_name(c)
        try:
            final, rows, cf = judge(c, results, codes, out, known)
        except Exception as e:  # noqa: BLE001 - one case that cannot be judged fails alone
            traceback.print_exc()
            final, rows, cf = [("tier0", "-", "FAIL", f"{type(e).__name__}: {e}")], [], []
        summary["cases"][name] = {"verdicts": final, "rows": [rw.__dict__ for rw in rows],
                                  "classical_fixed": cf}
        n_bad = sum(1 for v in final if v[2] in ("FAIL", "DISAGREE"))
        n_known = sum(1 for v in final if v[2].startswith("KNOWN-ISSUE"))
        bad += n_bad
        for who, t, st, det in final:
            summary["counts"][st] = summary["counts"].get(st, 0) + 1
            print(f"  {name:<24} {who:<20} {t:<16} {st:<16} {det[:300 if st.startswith('KNOWN') else 220]}")
        print(f"RESULT {name}: {'PASS' if n_bad == 0 else 'FAIL'} ({n_bad} FAIL or DISAGREE"
              f"{f'; {n_known} KNOWN-ISSUE rows' if n_known else ''})", flush=True)
    (out / "tier0.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"# counts: {summary['counts']}; {time.time() - t0:.0f} s")
    nk = summary["counts"].get("KNOWN-ISSUE", 0)
    ng = summary["counts"].get("KNOWN-ISSUE-GONE", 0)
    ns = summary["counts"].get("SKIPPED", 0)
    print(f"RESULT stage U2 tier 0 runs: {'PASS' if bad == 0 else 'FAIL'}"
          f" ({nk} KNOWN-ISSUE, {ng} KNOWN-ISSUE-GONE: code bugs listed in known_issues.json;"
          f" {ns} SKIPPED: judged on the case named in each row)")
    sys.exit(0 if bad == 0 else 1)


def judge(c, results, codes, out, known=()) -> tuple:
    """(verdicts, comparison rows, classical fixed-configuration checks) of one case."""
    name = case_name(c)
    ref = mdl.load(model_path(c), c.get("cluster"))
    mine = {r["code"]: r for r in results if r["case"] == name}
    verdicts = []        # (code, task, status, detail)
    files = []
    code_file = {}
    for code in [None] + case_codes(c, codes):
        for t, s in skipped(c, code).items():
            verdicts.append((code, t, "SKIPPED", f"{s['why']}; judged on case {s['covered_by']}"))
        r = mine.get(code)
        who = code or "reference"
        if r is None and not runs_any(c, code):
            continue
        if r is None or "error" in r:
            verdicts.append((who, "-", "FAIL", (r or {}).get("error", "no result")))
            continue
        rep = r["report"]
        if code is None:
            files.append(rep["reference"]["file"])
            for s in rep["reference"]["skipped"]:
                verdicts.append(("reference", s["task"], "NO-REFERENCE", s["why"]))
            continue
        cr = rep["codes"][code]
        if "not_answering" in cr:
            st = "NOT-ANSWERING" if code == "QED_Spin" else "FAIL"
            verdicts.append((code, "-", st, cr["not_answering"]))
            continue
        if "error" in cr:
            verdicts.append((code, "-", "FAIL", cr["error"]))
            continue
        files.append(cr["file"])
        code_file[code] = cr["file"]
        for x in cr["refused"]:
            verdicts.append((code, x["task"], "REFUSED" if x["reasons"] else "FAIL",
                             "; ".join(x["reasons"])[:300] or "a cannot without a reason"))
        for x in cr["not_run"]:
            verdicts.append((code, x["task"], "LIMIT", x["why"]))
        for x in cr["failed"]:
            verdicts.append(failed_verdict(known, name, code, x["task"], x["error"]))
        for t in cr["ran"]:
            verdicts.append((code, t, "RAN", ""))
    # files read back, hashes
    for f in files:
        try:
            res = R.read(f)
            if res.model["hash"] != ref.hash:
                verdicts.append((res.run["code"], "-", "FAIL", f"model hash {res.model['hash'][:12]} != "
                                                              f"{ref.hash[:12]}"))
        except Exception as e:  # noqa: BLE001
            verdicts.append((Path(f).name, "-", "FAIL", f"unreadable result file: {e}"))
    # comparison
    try:
        cmp = C.compare([f for f in files if Path(f).exists()], ref=ref)
        cmp.write(out / name / f"{name}-compare")
        rows = cmp.rows
    except Exception as e:  # noqa: BLE001
        verdicts.append(("compare", "-", "FAIL", f"{type(e).__name__}: {e}"))
        traceback.print_exc()
        rows = []
    # classical fixed configurations
    cf = []
    for f in files:
        if f.endswith("-Classical_MCMC_Spin.h5"):
            try:
                cf = classical_check(f, ref)
            except Exception as e:  # noqa: BLE001
                verdicts.append(("Classical_MCMC_Spin", "ground_state", "FAIL", f"fixed-config check: {e}"))
    for x in cf:
        verdicts.append(("Classical_MCMC_Spin", "ground_state", "AGREE" if x["ok"] else "DISAGREE",
                         f"fixed configuration {x['config']}: code {x['code']:.15g}, spin_model "
                         f"{x['spin_model']:.15g}, diff {x['diff']:.1e}"))
    # turn RAN into the comparison's verdicts
    final = []
    for who, t, st, det in verdicts:
        if st != "RAN":
            final.append((who, t, st, det))
            continue
        mine_rows = [rw for rw in rows if rw.code == who and rw.task == t]
        dis = [rw for rw in mine_rows if rw.verdict == "DISAGREE"]
        agr = [rw for rw in mine_rows if rw.verdict == "agree"]
        if dis:
            try:
                vals = [p.validation for p in R.read(code_file[who]).points if p.task["task"] == t]
            except Exception:  # noqa: BLE001 - without the code's own status, no known issue can excuse it
                vals = []
            final.append(disagree_verdict(known, name, who, t, dis, vals))
        elif agr:
            final.append((who, t, "AGREE", f"{len(agr)} observables agree"
                          + (f", {len(mine_rows) - len(agr)} not compared" if len(mine_rows) > len(agr) else "")))
        elif who == "Classical_MCMC_Spin" and t == "ground_state" and cf:
            final.append((who, t, "AGREE", "fixed-configuration energies (above)"))
        else:
            why = "; ".join(sorted({rw.detail for rw in mine_rows}))[:300] or "no observable to compare"
            final.append((who, t, "RAN-UNCOMPARED", why))
    final += gone_verdicts(known, name, final, case_codes(c, codes))
    return final, rows, cf


if __name__ == "__main__":
    main()
