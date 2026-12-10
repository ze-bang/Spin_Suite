"""The job writer: batch scripts for a campaign of runs, from a campaign file and the cluster profile
(``spin-suite submit``; docs/jobs.md).

    spin-suite submit validation/tier1/tier1.toml              # write the scripts, print the plan and the cost
    spin-suite submit validation/tier1/tier1.toml --submit     # and submit them (sbatch), print the register line

A campaign file (TOML or JSON) names models, runs and, optionally, a gate job and an after job:

    [campaign]
    name = "my-campaign"                          # the campaign's folder: <runs_dir>/<name>-<suite commit>
    defaults = {cpus = 1, mem = "4G", time = "01:00:00"}
    [models]
    tri = "example:triangular_xxz"                # a spin_model example, or a path relative to the campaign file
    [[runs]]                                      # one batch job per run; one code per run is the usual choice
    id = "tri-dmrg-gs"
    model = "tri"
    cluster = {L = [12, 6], bc = ["open", "periodic"]}
    codes = ["dmrg_suite"]
    tasks = [{task = "ground_state", params = {observables = ["energy"], sector = {Sz = 0}}}]
    options = {dmrg_suite = {chi = 1024}}
    cpus = 12
    mem = "48G"
    time = "05:00:00"
    smoke = {cluster = {L = [3, 6], bc = ["open", "periodic"]}, options = {dmrg_suite = {chi = 32}}}
    [gate]                                        # runs first; every run waits for it to succeed
    unit_tests = true                             # tests/run.py
    pins = true                                   # spin-suite pins --check --freeze (every code the runs use)
    smoke = true                                  # every run once on its smoke cluster, with its smoke options
    [after]                                       # runs when every run has ended, whatever their outcome
    command = "python {suite}/validation/tier1/report.py {campaign_dir}"

Every run writes into <campaign_dir>/results/<id>/: one suite.result/1 file per code (<id>-<code>.h5), the run's
report (<id>.json) and its work folders packed into one tarball per code (file-count limits). With ``array =
true`` in [campaign], runs that ask the same resources share one job array instead of one job each.

What the writer takes from the profile's ``[cluster]`` table (never from this package): the account, partition,
extra #SBATCH lines, the lines that enter the suite's own environment (``suite_setup``; ``{suite}`` is the suite
checkout), the campaign folder (``runs_dir``), the cap on billed core-hours per campaign (``max_core_hours``) and
the command that registers a submitted batch (``register``, with ``{campaign}``, ``{job_ids}`` (space separated) and
``{job_ids_csv}``), which is printed, never run."""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CLUSTER_KEYS = ("scheduler", "account", "partition", "runs_dir", "suite_setup", "sbatch_lines", "register",
                "mem_per_core_gb", "max_core_hours", "note")
RUN_KEYS = ("id", "model", "cluster", "codes", "tasks", "options", "cpus", "mem", "time", "smoke", "note")
GATE_KEYS = ("unit_tests", "pins", "freeze", "smoke", "cpus", "mem", "time")
AFTER_KEYS = ("command", "cpus", "mem", "time")
DEFAULT_RES = {"cpus": 1, "mem": "4G", "time": "01:00:00"}
GATE_RES = {"cpus": 4, "mem": "16G", "time": "01:00:00"}
AFTER_RES = {"cpus": 1, "mem": "4G", "time": "00:30:00"}
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
SCRUB = ("SLURM_", "SBATCH_", "SRUN_", "SALLOC_", "PMI_", "PMIX_", "OMPI_")   # never passed on to sbatch


class SpecError(ValueError):
    """The campaign file is malformed."""


class SubmitError(RuntimeError):
    """The campaign cannot be submitted (profile, cost, pins, sbatch)."""


# ---- the campaign file ----------------------------------------------------------------------------------------------
def load_spec(path) -> dict:
    p = Path(path)
    text = p.read_text()
    try:
        d = json.loads(text) if p.suffix == ".json" else tomllib.loads(text)
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as e:
        raise SpecError(f"{p}: {e}") from None
    return validate(d, base=p.resolve().parent)


def parse_mem_gb(mem) -> float:
    """'48G' -> 48.0, '512M' -> 0.5, 16 -> 16.0 (GB)."""
    if isinstance(mem, (int, float)) and not isinstance(mem, bool):
        return float(mem)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)B?\s*", str(mem), re.I)
    if not m:
        raise SpecError(f"memory {mem!r}: give e.g. '16G' or '512M'")
    return float(m.group(1)) * {"": 1.0, "K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}[m.group(2).upper()]


def parse_hours(t) -> float:
    """Slurm time 'D-HH:MM:SS', 'HH:MM:SS', 'MM:SS' or minutes -> hours."""
    s = str(t).strip()
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(x) for x in s.split(":")]
    if len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    elif len(parts) == 3:
        h, m, sec = parts
    else:
        raise SpecError(f"time {t!r}: give D-HH:MM:SS, HH:MM:SS or minutes")
    return days * 24 + h + m / 60 + sec / 3600


def _res(d: dict, defaults: dict, where: str) -> dict:
    out = {k: d.get(k, defaults[k]) for k in ("cpus", "mem", "time")}
    if isinstance(out["cpus"], bool) or not isinstance(out["cpus"], int) or out["cpus"] < 1:
        raise SpecError(f"{where}: cpus must be a positive integer")
    parse_mem_gb(out["mem"])
    parse_hours(out["time"])
    return out


def resolve_model(ref: str, models: dict, base: Path) -> str:
    """A run's model: a name in [models], "example:NAME" (a spin_model example), or a path relative to ``base``."""
    ref = models.get(ref, ref)
    if ref.startswith("example:"):
        import spin_model
        return str(Path(spin_model.examples.path(ref[len("example:"):])).resolve())
    p = Path(ref)
    p = p if p.is_absolute() else (base / p)
    if not p.is_file():
        raise SpecError(f"model file {p} not found")
    return str(p.resolve())


def validate(d: dict, base: Path | None = None) -> dict:
    """The campaign file checked and resolved: model paths absolute, resources filled in, tasks checked by
    spin_suite.tasks. Returns a plain dict (JSON-safe), the form written to <campaign_dir>/spec.json."""
    from . import tasks as tk
    base = Path(base or ".")
    c = d.get("campaign")
    if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not _ID.match(c["name"]):
        raise SpecError("[campaign] needs a name (letters, digits, '-', '_', '.')")
    defaults = {**DEFAULT_RES, **dict(c.get("defaults") or {})}
    models = {k: str(v) for k, v in dict(d.get("models") or {}).items()}
    runs = d.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SpecError("the campaign has no [[runs]]")
    out_runs, seen = [], set()
    for i, r in enumerate(runs):
        where = f"runs[{i}]"
        bad = sorted(set(r) - set(RUN_KEYS))
        if bad:
            raise SpecError(f"{where}: unknown keys {bad} (have {list(RUN_KEYS)})")
        rid = r.get("id")
        if not isinstance(rid, str) or not _ID.match(rid) or rid in seen or rid.startswith("_"):
            raise SpecError(f"{where}: id must be a unique name (letters, digits, '-', '_', '.'), not {rid!r}")
        seen.add(rid)
        where = f"run {rid}"
        if not isinstance(r.get("model"), str):
            raise SpecError(f"{where}: no model")
        codes = r.get("codes")
        if not isinstance(codes, list) or not codes or not all(isinstance(x, str) for x in codes):
            raise SpecError(f"{where}: codes must be a non-empty list of code names")
        cluster = r.get("cluster")
        tl = r.get("tasks")
        if not isinstance(tl, list) or not tl:
            raise SpecError(f"{where}: no tasks")
        try:
            tasks_ = [tk.from_dict({"task": t["task"], "params": {**dict(t.get("params") or {}),
                                                                  **({"cluster": cluster} if cluster else {})}})
                      for t in tl]
        except (KeyError, TypeError, tk.TaskError) as e:
            raise SpecError(f"{where}: {type(e).__name__}: {e}") from None
        opts = r.get("options") or {}
        if not isinstance(opts, dict) or not all(isinstance(v, dict) for v in opts.values()):
            raise SpecError(f"{where}: options must map code names to tables of options")
        smoke = r.get("smoke")
        if smoke is not None:
            if not isinstance(smoke, dict) or set(smoke) - {"cluster", "options", "tasks"}:
                raise SpecError(f"{where}: smoke may hold cluster, options and tasks only")
        out_runs.append({"id": rid, "model": resolve_model(r["model"], models, base), "model_ref": r["model"],
                         "cluster": cluster, "codes": list(codes), "tasks": [t.to_dict() for t in tasks_],
                         "options": {k: dict(v) for k, v in opts.items()}, **_res(r, defaults, where),
                         "smoke": smoke, "note": str(r.get("note", ""))})
    gate = d.get("gate")
    if gate is not None:
        bad = sorted(set(gate) - set(GATE_KEYS))
        if bad:
            raise SpecError(f"[gate]: unknown keys {bad} (have {list(GATE_KEYS)})")
        gate = {"unit_tests": bool(gate.get("unit_tests", True)), "pins": bool(gate.get("pins", True)),
                "freeze": bool(gate.get("freeze", True)), "smoke": bool(gate.get("smoke", True)),
                **_res(gate, GATE_RES, "[gate]")}
    after = d.get("after")
    if after is not None:
        bad = sorted(set(after) - set(AFTER_KEYS))
        if bad or not isinstance(after.get("command"), str):
            raise SpecError("[after] needs a command (and may hold cpus, mem, time)")
        after = {"command": after["command"], **_res(after, AFTER_RES, "[after]")}
    from .crosscheck import CheckError, validate_checks
    try:
        checks = validate_checks(d.get("checks"), {r["id"] for r in out_runs})
    except CheckError as e:
        raise SpecError(f"[[checks]]: {e}") from None
    return {"campaign": {"name": c["name"], "description": str(c.get("description", "")),
                         "array": bool(c.get("array", False))},
            "runs": out_runs, "gate": gate, "after": after, "checks": checks}


def smoke_run(r: dict) -> dict | None:
    """The run on its smoke cluster with its smoke options (merged over the run's own), or None if it has none."""
    s = r.get("smoke")
    if not s:
        return None
    from . import tasks as tk
    cluster = s.get("cluster", r["cluster"])
    tl = s.get("tasks") or [{"task": t["task"], "params": {k: v for k, v in t["params"].items() if k != "cluster"}}
                            for t in r["tasks"]]
    tasks_ = [tk.from_dict({"task": t["task"], "params": {**dict(t.get("params") or {}),
                                                          **({"cluster": cluster} if cluster else {})}})
              for t in tl]
    opts = {k: dict(v) for k, v in r["options"].items()}
    for k, v in dict(s.get("options") or {}).items():
        opts[k] = {**opts.get(k, {}), **v}
    return {**r, "id": r["id"] + "-smoke", "cluster": cluster, "tasks": [t.to_dict() for t in tasks_],
            "options": opts, "smoke": None}


# ---- cost ---------------------------------------------------------------------------------------------------------
def billed_cores(res: dict, mem_per_core_gb: float) -> int:
    """Cores billed for a job: its cores, or its memory in units of one core's share, whichever is larger."""
    return max(int(res["cpus"]), math.ceil(parse_mem_gb(res["mem"]) / mem_per_core_gb - 1e-9))


def max_core_hours(res: dict, mem_per_core_gb: float) -> float:
    """The most a job can bill: billed cores x its time limit (it bills less when it ends sooner)."""
    return billed_cores(res, mem_per_core_gb) * parse_hours(res["time"])


# ---- scripts ------------------------------------------------------------------------------------------------------
@dataclass
class Job:
    name: str                   # "_gate", "_after", a run id, or "_array<k>"
    script: Path
    runs: list                  # run ids it runs
    res: dict
    depends: str = ""           # "gate" (afterok on the gate) or "all" (afterany on every other job)
    array: int = 0              # number of array tasks (0: not an array)


@dataclass
class Campaign:
    spec: dict
    dir: Path
    suite_dir: Path
    commit: str
    profile_path: str | None
    jobs: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.spec["campaign"]["name"]


def _suite_lines(cluster: dict, suite_dir: Path) -> list:
    return [line.replace("{suite}", str(suite_dir)) for line in cluster.get("suite_setup", [])]


def _header(cluster: dict, job_name: str, res: dict, logs: Path, array: int = 0) -> list:
    h = ["#!/bin/bash", f"#SBATCH --job-name={job_name}"]
    if cluster.get("account"):
        h.append(f"#SBATCH --account={cluster['account']}")
    if cluster.get("partition"):
        h.append(f"#SBATCH --partition={cluster['partition']}")
    h += [f"#SBATCH --time={res['time']}", f"#SBATCH --cpus-per-task={res['cpus']}", f"#SBATCH --mem={res['mem']}",
          f"#SBATCH --output={logs}/%x-%j.out" if not array else f"#SBATCH --output={logs}/%x-%A_%a.out"]
    if array:
        h.append(f"#SBATCH --array=0-{array - 1}")
    h += [f"#SBATCH {x}" if not x.startswith("#SBATCH") else x for x in cluster.get("sbatch_lines", [])]
    return h


def _preamble(camp: Campaign, cluster: dict, what: str, threads: int) -> list:
    sd, c = camp.suite_dir, camp.commit
    q = shlex.quote
    lines = [f"# written by spin_suite (jobs.py) for campaign {camp.name}: {what}; suite commit {c}",
             "set -u", *_suite_lines(cluster, sd)]
    exports = [f"SPIN_SUITE_COMMIT={c}", f"SPIN_SUITE_THREADS={threads}", "PYTHONDONTWRITEBYTECODE=1",
               "MPLBACKEND=Agg"]
    if camp.profile_path:
        exports.insert(0, f"SPIN_SUITE_PROFILE={q(camp.profile_path)}")
    lines += [f"export {' '.join(exports)}", f"cd {q(str(sd))}",
              f'[ "$(git -C {q(str(sd))} rev-parse HEAD)" = "{c}" ] || '
              f'{{ echo "the suite checkout {sd} is no longer at {c}: refusing"; exit 3; }}',
              f'[ -z "$(git -C {q(str(sd))} status --short --untracked-files=no)" ] || '
              f'{{ echo "the suite checkout {sd} has tracked changes: refusing"; exit 3; }}',
              'echo "# $(hostname) $(date -Is) job ${SLURM_JOB_ID:-none}"']
    return lines


def write(spec: dict, profile, *, suite_dir, commit: str, runs_dir=None) -> Campaign:
    """Write the campaign's folder: spec.json, scripts/*.sbatch, results/, logs/. Nothing is submitted."""
    cluster = dict(profile.cluster)
    root = Path(runs_dir or cluster.get("runs_dir") or ".").expanduser()
    base = root / f"{spec['campaign']['name']}-{commit[:8]}"
    d, k = base, 2
    while d.exists():
        d, k = base.with_name(f"{base.name}-{k}"), k + 1
    for sub in ("scripts", "results", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    camp = Campaign(spec=spec, dir=d.resolve(), suite_dir=Path(suite_dir).resolve(), commit=commit,
                    profile_path=profile.path)
    full = {**spec, "suite": {"commit": commit, "dir": str(camp.suite_dir)}, "profile": profile.path,
            "campaign_dir": str(camp.dir)}
    (camp.dir / "spec.json").write_text(json.dumps(full, indent=1))
    spec_json = camp.dir / "spec.json"
    logs = camp.dir / "logs"
    name = spec["campaign"]["name"]
    q = shlex.quote

    if spec.get("gate"):
        g = spec["gate"]
        body = _preamble(camp, cluster, "gate (unit tests, pins, smoke runs)", 1)
        gd = camp.dir / "gate"
        body += [f"mkdir -p {q(str(gd))}", "rc=0"]
        if g["unit_tests"]:
            body += [f"python tests/run.py > {q(str(gd / 'unit_tests.txt'))} 2>&1 || rc=1",
                     f"grep -E '^FAIL|passed' {q(str(gd / 'unit_tests.txt'))} | tail -20",
                     'echo "RESULT gate unit tests: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"']
        if g["pins"]:
            codes = sorted({c for r in spec["runs"] for c in r["codes"]})
            body += [f"python -m spin_suite pins --check {'--freeze ' if g['freeze'] else ''}--codes "
                     f"{','.join(codes)} --json {q(str(gd / 'pins.json'))} || rc=1"]
        if g["smoke"]:
            body += [f"python -m spin_suite campaign-run {q(str(spec_json))} --smoke-all --workers "
                     f"{g['cpus']} || rc=1"]
        body += ['echo "RESULT gate: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"', "exit $rc"]
        p = camp.dir / "scripts" / "_gate.sbatch"
        p.write_text("\n".join(_header(cluster, f"{name}-gate", g, logs) + body) + "\n")
        camp.jobs.append(Job("_gate", p, [], {k: g[k] for k in ("cpus", "mem", "time")}))

    dep = "gate" if spec.get("gate") else ""
    groups = []
    if spec["campaign"]["array"]:
        by = {}
        for r in spec["runs"]:
            by.setdefault((r["cpus"], r["mem"], r["time"]), []).append(r)
        groups = list(by.values())
    else:
        groups = [[r] for r in spec["runs"]]
    for k, grp in enumerate(groups):
        r0 = grp[0]
        res = {x: r0[x] for x in ("cpus", "mem", "time")}
        if len(grp) == 1:
            body = _preamble(camp, cluster, f"run {r0['id']}", r0["cpus"])
            body.append(f"python -m spin_suite campaign-run {q(str(spec_json))} --id {q(r0['id'])}")
            p = camp.dir / "scripts" / f"{r0['id']}.sbatch"
            p.write_text("\n".join(_header(cluster, f"{name}-{r0['id']}", res, logs) + body) + "\n")
            camp.jobs.append(Job(r0["id"], p, [r0["id"]], res, depends=dep))
        else:
            ids = [r["id"] for r in grp]
            body = _preamble(camp, cluster, f"array of runs {', '.join(ids)}", r0["cpus"])
            body += [f"IDS=({' '.join(q(i) for i in ids)})",
                     f"python -m spin_suite campaign-run {q(str(spec_json))} --id \"${{IDS[$SLURM_ARRAY_TASK_ID]}}\""]
            p = camp.dir / "scripts" / f"_array{k}.sbatch"
            p.write_text("\n".join(_header(cluster, f"{name}-array{k}", res, logs, array=len(grp)) + body) + "\n")
            camp.jobs.append(Job(f"_array{k}", p, ids, res, depends=dep, array=len(grp)))

    if spec.get("after"):
        a = spec["after"]
        body = _preamble(camp, cluster, "after every run", a["cpus"])
        cmd = a["command"].replace("{suite}", str(camp.suite_dir)).replace("{campaign_dir}", str(camp.dir))
        body += [f"{cmd}; rc=$?",
                 "# pack the other jobs' logs into one tarball (file-count limits)",
                 f"cd {q(str(logs))} && ls | grep -v -- \"-${{SLURM_JOB_ID:-none}}.out$\" > ../logs.list || true",
                 f"[ -s ../logs.list ] && tar -czf ../logs-$(date +%Y%m%dT%H%M%S).tar.gz -T ../logs.list && "
                 "xargs rm -f < ../logs.list",
                 "rm -f ../logs.list", "exit $rc"]
        p = camp.dir / "scripts" / "_after.sbatch"
        p.write_text("\n".join(_header(cluster, f"{name}-after", a, logs) + body) + "\n")
        camp.jobs.append(Job("_after", p, [], {k: a[k] for k in ("cpus", "mem", "time")}, depends="all"))
    return camp


def plan_text(camp: Campaign, mem_per_core_gb: float) -> str:
    lines = [f"campaign {camp.name} in {camp.dir}", f"suite {camp.suite_dir} at {camp.commit}",
             f"{'job':<24} {'runs':<4} {'cpus':>4} {'mem':>6} {'time':>11} {'max core-h':>11}  waits for"]
    tot = 0.0
    for j in camp.jobs:
        n = max(1, j.array)
        ch = max_core_hours(j.res, mem_per_core_gb) * n
        tot += ch
        lines.append(f"{j.name:<24} {len(j.runs) or '-':<4} {j.res['cpus']:>4} {j.res['mem']:>6} {j.res['time']:>11} "
                     f"{ch:>11.1f}  {({'gate': 'the gate (afterok)', 'all': 'every other job (afterany)'}).get(j.depends, '-')}")
    lines.append(f"at most {tot:.1f} billed core-hours (cores, or memory / {mem_per_core_gb:g} GB, x the time "
                 "limit); a job that ends sooner bills less")
    return "\n".join(lines)


def total_max_core_hours(camp: Campaign, mem_per_core_gb: float) -> float:
    return sum(max_core_hours(j.res, mem_per_core_gb) * max(1, j.array) for j in camp.jobs)


# ---- submission ----------------------------------------------------------------------------------------------------
def scrubbed_env() -> dict:
    """The environment for sbatch: without the variables of a job this command may itself run in (an interactive
    allocation would otherwise leak its resources into the new jobs)."""
    return {k: v for k, v in os.environ.items() if not k.startswith(SCRUB)}


def sbatch_argv(job: Job, ids: dict, sbatch: str = "sbatch") -> list:
    argv = [sbatch, "--parsable"]
    if job.depends == "gate" and "_gate" in ids:
        argv += [f"--dependency=afterok:{ids['_gate']}", "--kill-on-invalid-dep=yes"]
    elif job.depends == "all":
        others = [v for k, v in ids.items() if k != job.name]
        if others:
            argv.append("--dependency=afterany:" + ":".join(others))
    return argv + [str(job.script)]


def submit(camp: Campaign, *, sbatch: str = "sbatch", runner=None) -> dict:
    """Submit every job in order (gate, runs, after) with its dependencies; {job name: Slurm id}. Writes
    <campaign_dir>/jobs.json. ``runner``: a stand-in for subprocess.run (tests)."""
    run = runner or subprocess.run
    ids = {}
    for j in camp.jobs:
        argv = sbatch_argv(j, ids, sbatch)
        r = run(argv, capture_output=True, text=True, env=scrubbed_env())
        if r.returncode != 0:
            (camp.dir / "jobs.json").write_text(json.dumps({"submitted": ids, "failed": j.name,
                                                            "stderr": r.stderr[-2000:]}, indent=1))
            raise SubmitError(f"sbatch refused {j.script.name}: {r.stderr.strip()[-500:]} (submitted so far: {ids})")
        ids[j.name] = r.stdout.strip().split(";")[0]
    (camp.dir / "jobs.json").write_text(json.dumps({"campaign": camp.name, "commit": camp.commit, "jobs": ids,
                                                    "runs": {j.name: j.runs for j in camp.jobs}}, indent=1))
    return ids


def register_command(cluster: dict, campaign: str, ids) -> str | None:
    """The command that registers the batch with your job records, from the profile's ``register`` template;
    None without one."""
    t = cluster.get("register")
    if not t:
        return None
    ids = list(ids)
    return t.replace("{campaign}", campaign).replace("{job_ids}", " ".join(ids)).replace("{job_ids_csv}",
                                                                                          ",".join(ids))


def check_submittable(camp: Campaign, profile, *, limit: float | None = None) -> list:
    """Reasons not to submit: a code without a pin in the profile, or a cost over the profile's cap."""
    out = []
    mpc = float(profile.cluster.get("mem_per_core_gb", 4))
    cap = limit if limit is not None else profile.cluster.get("max_core_hours")
    tot = total_max_core_hours(camp, mpc)
    if cap is not None and tot > float(cap):
        out.append(f"at most {tot:.0f} billed core-hours is over the profile's cap of {float(cap):g} (ask first, then "
                   "pass --max-core-hours)")
    for c in sorted({c for r in camp.spec["runs"] for c in r["codes"]}):
        ce = profile.codes.get(c)
        if ce is None or not ce.pin:
            out.append(f"{c}: the profile has no pinned build for it ([codes.{c}.pin]); a campaign runs pinned codes "
                       "only")
    return out
