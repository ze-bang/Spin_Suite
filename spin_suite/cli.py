"""Command line: ``spin-suite`` (or ``python -m spin_suite``).

    spin-suite plan MODEL.json --task thermodynamics [--params '{"temperatures": [0.5, 1]}'] [--json plan.json]
    spin-suite plan MODEL.json --task all --codes qmc_suite,dmrg_suite --json plan.json
    spin-suite support MODEL.json --code dmrg_suite          # one code's support/1 answer (JSON, stdout)
    spin-suite check-support ANSWER.json                     # is this a well-formed support/1 answer?
    spin-suite tasks                                          # the six tasks and their parameters
    spin-suite run MODEL.json --task ground_state --params '{"observables": ["energy"]}' --out results/
                   [--codes dmrg_suite,qmc_suite] [--option dmrg_suite.chi=512] [--reference]
    spin-suite compare results/*.h5 [--model MODEL.json --cluster JSON] [--out results/compare]
    spin-suite observables                                    # the shared vocabulary of results
    spin-suite submit CAMPAIGN.toml [--submit]                # batch scripts for a campaign (docs/jobs.md)
    spin-suite campaign-run DIR/spec.json --id RUN | --smoke-all   # what one batch job of a campaign runs
    spin-suite pins [--check] [--freeze] [--codes A,B]        # the pinned build of every code in the profile
    spin-suite manifest [--check]                             # the release manifest (code versions tested together)
    spin-suite crosscheck CAMPAIGN_DIR [--out DIR]            # the campaign's cross-method checks and report
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields

from . import __version__
from . import plan as pl
from . import profile as prof
from . import support as sup
from . import tasks as tk
from .adapters import all_adapters, by_code


def _cluster(s):
    return json.loads(s) if s else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="spin-suite", description="One front door to every spin-simulation method")
    ap.add_argument("--version", action="version", version=f"spin_suite {__version__}")
    ap.add_argument("--profile", default=None, help="cluster profile (TOML); default $SPIN_SUITE_PROFILE, then "
                                                    "~/.config/spin_suite/profile.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="which methods can do a task on a model, and why the others cannot")
    p.add_argument("model", help="spin_model/1 file")
    p.add_argument("--task", required=True, help=f"one of {', '.join(tk.TASK_NAMES)}, or all")
    p.add_argument("--params", default=None, help="the task's parameters (JSON object)")
    p.add_argument("--task-file", default=None, help="a task as JSON: {\"task\": name, \"params\": {...}}")
    p.add_argument("--cluster", default=None, help="JSON cluster replacing a lattice-form file's cluster")
    p.add_argument("--codes", default=None, help="comma-separated code names (default: every connected code)")
    p.add_argument("--json", default=None, help="also write the plan as JSON to this file ('-' = stdout only)")

    s = sub.add_parser("support", help="one code's support/1 answer for a model (JSON on stdout)")
    s.add_argument("model")
    s.add_argument("--code", required=True)
    s.add_argument("--cluster", default=None)

    c = sub.add_parser("check-support", help="check a support/1 answer against the schema")
    c.add_argument("answer", help="JSON file")

    sub.add_parser("tasks", help="the six tasks and their parameters")
    sub.add_parser("observables", help="the shared vocabulary of results (name, units, axes, equation)")

    r = sub.add_parser("run", help="run every code that can do a task; one suite.result/1 file per code")
    r.add_argument("model")
    r.add_argument("--task", action="append", default=[], help="a task name (repeatable)")
    r.add_argument("--params", action="append", default=[], help="JSON parameters, one per --task, in order")
    r.add_argument("--task-file", default=None, help="a JSON list of tasks [{\"task\", \"params\"}, ...]")
    r.add_argument("--cluster", default=None, help="JSON cluster for every task (lattice-form files)")
    r.add_argument("--codes", default=None)
    r.add_argument("--option", action="append", default=[], help="CODE.KEY=VALUE (VALUE parsed as JSON if it can be)")
    r.add_argument("--reference", action="store_true", help="also the reference exact diagonalization (small models)")
    r.add_argument("--out", required=True, help="folder for the result files")

    m = sub.add_parser("compare", help="compare result files of one model and task; table, JSON and figure")
    m.add_argument("files", nargs="+")
    m.add_argument("--model", default=None, help="the model file (to recompute exact answers for a method's own "
                                                 "kernel or temperature, and NLCE's coupling scale)")
    m.add_argument("--cluster", default=None)
    m.add_argument("--out", default=None, help="file stem for .csv, .json and .png")
    j = sub.add_parser("submit", help="write (and with --submit, submit) the batch jobs of a campaign file")
    j.add_argument("spec", help="campaign file (TOML or JSON; docs/jobs.md)")
    j.add_argument("--submit", action="store_true", help="submit with sbatch (default: write the scripts only)")
    j.add_argument("--runs-dir", default=None, help="campaign folder root (default: the profile's cluster.runs_dir)")
    j.add_argument("--max-core-hours", type=float, default=None,
                   help="raise the profile's cap on a campaign's billed core-hours (after asking whoever pays)")
    j.add_argument("--sbatch", default="sbatch")

    cr = sub.add_parser("campaign-run", help="run one run of a written campaign (inside its batch job)")
    cr.add_argument("spec", help="<campaign_dir>/spec.json")
    g = cr.add_mutually_exclusive_group(required=True)
    g.add_argument("--id", default=None)
    g.add_argument("--smoke-all", action="store_true", help="every run on its smoke cluster (the gate job)")
    cr.add_argument("--workers", type=int, default=1)

    pn = sub.add_parser("pins", help="the pinned build of each code in the profile, checked")
    pn.add_argument("--check", action="store_true", help="exit 1 unless every pin checks")
    pn.add_argument("--freeze", action="store_true", help="also pip freeze in each code's environment (a batch job "
                                                          "or a short interactive job only)")
    pn.add_argument("--codes", default=None)
    pn.add_argument("--json", default=None, help="write the records to this file")

    mf = sub.add_parser("manifest", help="the release manifest: code versions tested together")
    mf.add_argument("--file", default=None, help="a manifest other than the packaged one")
    mf.add_argument("--check", action="store_true", help="exit 1 unless every profile pin is the release's commit")

    xc = sub.add_parser("crosscheck", help="a campaign's cross-method checks, tables and figures (report/)")
    xc.add_argument("campaign_dir")
    xc.add_argument("--out", default=None, help="the report folder (default CAMPAIGN_DIR/report)")
    a = ap.parse_args(argv)

    if a.cmd == "campaign-run":
        from . import campaign
        if a.smoke_all:
            return 1 if campaign.smoke_all(a.spec, workers=a.workers) else 0
        return campaign.main_run(a.spec, a.id)
    if a.cmd == "crosscheck":
        from . import crosscheck as xc_
        doc = xc_.run_all(a.campaign_dir, out=a.out)
        print("\n".join(xc_.summary_lines(doc)))
        print(f"# report: {a.out or a.campaign_dir + '/report'}/crosscheck.md")
        return 0 if doc["result"] == "PASS" else 1
    if a.cmd == "manifest":
        from . import manifest as mn
        m = mn.load(a.file)
        prof_ = prof.load(a.profile) if (a.profile or prof.default_path()) else None
        print(mn.table(m, prof_))
        if a.check:
            mt = mn.match(m, prof_) if prof_ else {}
            off = {k: v for k, v in mt.items() if v["status"] not in ("same", "not connected")}
            for k, v in off.items():
                print(f"NOT THE RELEASE: {k}: {v['status']} (release {v['release']}, profile {v['pinned']})")
            return 1 if (off or prof_ is None) else 0
        return 0

    if a.cmd == "observables":
        from . import observables as ob
        print(ob.markdown_table())
        return 0
    if a.cmd == "compare":
        from . import compare as cm
        from .model import load
        ref = load(a.model, _cluster(a.cluster)) if a.model else None
        cmp = cm.compare(a.files, ref=ref)
        print(cmp.table())
        if a.out:
            print(json.dumps(cmp.write(a.out)))
        return 1 if any(r.verdict == "DISAGREE" for r in cmp.rows) else 0

    if a.cmd == "tasks":
        for n in tk.TASK_NAMES:
            cls = tk.CLASSES[n]
            print(f"{n}: {' '.join((cls.__doc__ or '').split())}")
            print("    parameters: " + ", ".join(f.name for f in fields(cls)))
        return 0
    if a.cmd == "check-support":
        try:
            ans = sup.read(a.answer)
        except sup.SupportError as e:
            print(f"REFUSED: {e}")
            return 1
        print(f"OK: support/1 answer from {ans.code} {ans.version} ({ans.commit}) for model {ans.model_hash[:16]}...")
        return 0
    profile = prof.load(a.profile)
    if a.cmd == "pins":
        from . import pins as pn_
        recs = pn_.check_all(profile, a.codes.split(",") if a.codes else None, freeze=a.freeze)
        print(pn_.table(recs))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(recs, f, indent=1)
        bad = [r for r in recs if not r["ok"]]
        print(f"RESULT pins: {'PASS' if not bad else 'FAIL'} ({len(recs) - len(bad)} of {len(recs)} codes)")
        return 1 if (a.check and bad) else 0
    if a.cmd == "submit":
        from pathlib import Path
        from . import jobs, provenance
        spec = jobs.load_spec(a.spec)
        suite_dir = Path(__file__).resolve().parent.parent
        commit = provenance.suite_commit()
        if a.submit and (commit == "unknown" or commit.endswith("-dirty")):
            print(f"REFUSED: the suite checkout {suite_dir} is at {commit}; commit first (a campaign records the "
                  "commit it ran)")
            return 2
        camp = jobs.write(spec, profile, suite_dir=suite_dir, commit=commit.removesuffix("-dirty"),
                          runs_dir=a.runs_dir)
        mpc = float(profile.cluster.get("mem_per_core_gb", 4))
        print(jobs.plan_text(camp, mpc))
        for jb in camp.jobs:
            print("  " + " ".join(jobs.sbatch_argv(jb, {"_gate": "<gate>"} if jb.depends == "gate" else
                                                   {k.name: f"<{k.name}>" for k in camp.jobs if k is not jb}
                                                   if jb.depends == "all" else {}, a.sbatch)))
        if not a.submit:
            print("written, not submitted (add --submit)")
            return 0
        why = jobs.check_submittable(camp, profile, limit=a.max_core_hours)
        if why:
            for w in why:
                print(f"REFUSED: {w}")
            return 2
        ids = jobs.submit(camp, sbatch=a.sbatch)
        print("submitted: " + ", ".join(f"{k} {v}" for k, v in ids.items()))
        reg = jobs.register_command(profile.cluster, camp.name, ids.values())
        if reg:
            print(f"register the batch: {reg}")
        return 0
    if a.cmd == "run":
        from . import runs
        if a.task_file:
            tasks_ = [tk.from_dict(d) for d in json.loads(open(a.task_file).read())]
        else:
            if a.params and len(a.params) != len(a.task):
                ap.error("give one --params per --task, or none")
            tasks_ = []
            for i, n in enumerate(a.task):
                kw = json.loads(a.params[i]) if a.params else {}
                if a.cluster:
                    kw["cluster"] = _cluster(a.cluster)
                tasks_.append(tk.make(n, **kw))
        opts = {}
        for o in a.option:
            k, _, v = o.partition("=")
            code, _, key = k.partition(".")
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
            opts.setdefault(code, {})[key] = v
        rep = runs.run(a.model, tasks_, a.out, codes=a.codes.split(",") if a.codes else None, profile=profile,
                       options=opts, reference=a.reference)
        print(json.dumps(rep, indent=1, default=str))
        return 0
    if a.cmd == "support":
        from .model import load
        (ad,) = by_code([a.code])
        status, doc, note = pl.ask(ad, load(a.model, _cluster(a.cluster)), profile)
        if doc is None:
            print(f"{a.code}: {status}: {note}", file=sys.stderr)
            return 2
        print(json.dumps(doc, indent=1))
        return 0
    # plan
    if a.task_file:
        task = tk.from_dict(json.loads(open(a.task_file).read()))
    elif a.task == "all":
        if a.params:
            ap.error("--params goes with one task, not 'all'")
        task = "all"
    else:
        task = tk.make(a.task, **json.loads(a.params)) if a.params else tk.default(a.task)
    adapters = by_code(a.codes.split(",")) if a.codes else all_adapters()
    p = pl.plan(a.model, task, adapters=adapters, profile=profile, cluster=_cluster(a.cluster))
    if a.json == "-":
        print(pl.dumps(p))
        return 0
    print(p.table())
    if a.json:
        with open(a.json, "w") as f:
            f.write(pl.dumps(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
