"""Stage U3: the job writer (spin_suite.jobs), the campaign runner (spin_suite.campaign), pins and the release
manifest (spin_suite.pins, spin_suite.manifest), and a private cluster profile's consistency with the manifest
(skipped where none is present: _util.private_profile)."""
import json
import tempfile
import tomllib
from pathlib import Path
from types import SimpleNamespace

from _util import private_profile, raises

from spin_suite import campaign, jobs, manifest, pins
from spin_suite import profile as prof

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = str(ROOT / "validation" / "models" / "xx_chain_open.json")


def _spec(**over):
    d = {"campaign": {"name": "t-camp", "defaults": {"cpus": 2, "mem": "8G", "time": "00:30:00"}},
         "models": {"xx": MODEL},
         "runs": [{"id": "r1", "model": "xx", "codes": ["qmc_suite"],
                   "tasks": [{"task": "thermodynamics", "params": {"temperatures": [1.0, 2.0]}}],
                   "options": {"qmc_suite": {"seeds": 4}},
                   "smoke": {"options": {"qmc_suite": {"seeds": 2, "sweeps": 100}},
                             "tasks": [{"task": "thermodynamics", "params": {"temperatures": [2.0]}}]}},
                  {"id": "r2", "model": "xx", "codes": ["dmrg_suite"], "cpus": 8, "mem": "64G", "time": "02:00:00",
                   "tasks": [{"task": "ground_state", "params": {"observables": ["energy"]}}]}],
         "gate": {"cpus": 4, "mem": "16G", "time": "00:20:00"},
         "after": {"command": "python -m spin_suite crosscheck {campaign_dir}"},
         "checks": [{"id": "c1", "kind": "show", "why": "a reason",
                     "a": {"run": "r1", "observable": "energy_per_site"},
                     "b": {"run": "r2", "observable": "energy_per_site"}}]}
    d.update(over)
    return d


def _profile(tmp, pinned=("qmc_suite", "dmrg_suite"), cap=500):
    codes = {c: prof.CodeEnv(c, pin={"commit": "a" * 40, "path": tmp}) for c in pinned}
    cluster = {"account": "acct-x", "runs_dir": str(Path(tmp) / "runs"), "mem_per_core_gb": 4,
               "max_core_hours": cap, "suite_setup": ["module load py", "export PYTHONPATH={suite}"],
               "register": "reg --campaign {campaign} --owner X {job_ids}"}
    return prof.Profile(path=str(Path(tmp) / "profile.toml"), codes=codes, cluster=cluster)


def test_parse_units():
    assert jobs.parse_mem_gb("48G") == 48 and jobs.parse_mem_gb("512M") == 0.5 and jobs.parse_mem_gb(16) == 16
    assert jobs.parse_hours("05:00:00") == 5 and jobs.parse_hours("1-02:30:00") == 26.5
    assert jobs.parse_hours("90") == 1.5 and jobs.parse_hours("30:00") == 0.5
    with raises(jobs.SpecError):
        jobs.parse_mem_gb("lots")
    assert jobs.billed_cores({"cpus": 8, "mem": "64G"}, 4) == 16          # memory dominates
    assert jobs.billed_cores({"cpus": 12, "mem": "48G"}, 4) == 12
    assert jobs.max_core_hours({"cpus": 12, "mem": "12G", "time": "02:00:00"}, 4) == 24


def test_validate_spec():
    s = jobs.validate(_spec(), base=ROOT)
    r1, r2 = s["runs"]
    assert r1["model"] == str(Path(MODEL).resolve()) and r1["cpus"] == 2 and r1["mem"] == "8G"
    assert r2["cpus"] == 8 and r1["tasks"][0]["task"] == "thermodynamics" and s["checks"][0]["id"] == "c1"
    assert s["gate"]["unit_tests"] and s["gate"]["cpus"] == 4 and s["after"]["time"] == "00:30:00"
    with raises(jobs.SpecError, match="unique"):
        jobs.validate(_spec(runs=[_spec()["runs"][0], _spec()["runs"][0]]), base=ROOT)
    bad = _spec()
    bad["runs"][0]["tasks"] = [{"task": "thermodynamics", "params": {}}]       # temperatures required
    with raises(jobs.SpecError, match="run r1"):
        jobs.validate(bad, base=ROOT)
    bad = _spec()
    bad["checks"][0]["b"]["run"] = "nope"
    with raises(jobs.SpecError, match="no run"):
        jobs.validate(bad, base=ROOT)
    bad = _spec()
    bad["runs"][0]["colour"] = "red"
    with raises(jobs.SpecError, match="unknown keys"):
        jobs.validate(bad, base=ROOT)
    ex = _spec()
    ex["models"]["xx"] = "example:xxz_chain"
    assert jobs.validate(ex, base=ROOT)["runs"][0]["model"].endswith("xxz_chain.json")


def test_smoke_run_merges():
    s = jobs.validate(_spec(), base=ROOT)
    sm = jobs.smoke_run(s["runs"][0])
    assert sm["id"] == "r1-smoke" and sm["options"]["qmc_suite"] == {"seeds": 2, "sweeps": 100}
    assert sm["tasks"][0]["params"]["temperatures"] == [2.0]
    assert jobs.smoke_run(s["runs"][1]) is None


def test_write_scripts_and_submit():
    with tempfile.TemporaryDirectory() as tmp:
        p = _profile(tmp)
        s = jobs.validate(_spec(), base=ROOT)
        camp = jobs.write(s, p, suite_dir=ROOT, commit="c" * 40)
        names = [j.name for j in camp.jobs]
        assert names == ["_gate", "r1", "r2", "_after"]
        spec_json = json.loads((camp.dir / "spec.json").read_text())
        assert spec_json["suite"]["commit"] == "c" * 40 and spec_json["campaign_dir"] == str(camp.dir)
        r1 = (camp.dir / "scripts" / "r1.sbatch").read_text()
        assert "#SBATCH --account=acct-x" in r1 and "#SBATCH --cpus-per-task=2" in r1 and "#SBATCH --mem=8G" in r1
        assert f"export PYTHONPATH={ROOT}" in r1 and "SPIN_SUITE_THREADS=2" in r1 and "c" * 40 in r1
        assert "rev-parse HEAD" in r1 and "campaign-run" in r1 and "--id r1" in r1
        gate = (camp.dir / "scripts" / "_gate.sbatch").read_text()
        assert "tests/run.py" in gate and "pins --check --freeze --codes dmrg_suite,qmc_suite" in gate
        assert "--smoke-all --workers 4" in gate
        after = (camp.dir / "scripts" / "_after.sbatch").read_text()
        assert f"crosscheck {camp.dir}" in after and "logs.list" in after
        assert camp.dir.name == f"t-camp-{'c' * 8}"
        assert jobs.write(s, p, suite_dir=ROOT, commit="c" * 40).dir.name == f"t-camp-{'c' * 8}-2"

        calls = []

        def fake(argv, **kw):
            calls.append((argv, kw["env"]))
            return SimpleNamespace(returncode=0, stdout=f"{100 + len(calls)}\n", stderr="")
        ids = jobs.submit(camp, runner=fake)
        assert ids == {"_gate": "101", "r1": "102", "r2": "103", "_after": "104"}
        assert calls[0][0][:2] == ["sbatch", "--parsable"] and not any(a.startswith("--dep") for a in calls[0][0])
        assert "--dependency=afterok:101" in calls[1][0] and "--kill-on-invalid-dep=yes" in calls[1][0]
        assert "--dependency=afterany:101:102:103" in calls[3][0]
        assert not any(k.startswith("SLURM_") for k in calls[0][1])
        assert json.loads((camp.dir / "jobs.json").read_text())["jobs"]["r2"] == "103"
        assert jobs.register_command(p.cluster, camp.name, ids.values()) == \
            "reg --campaign t-camp --owner X 101 102 103 104"
        mpc = 4
        tot = jobs.total_max_core_hours(camp, mpc)
        assert abs(tot - (4 * 20 / 60 + 2 * 0.5 + 16 * 2 + 1 * 0.5)) < 1e-9
        assert "max core-h" in jobs.plan_text(camp, mpc)
        assert jobs.check_submittable(camp, p) == []
        assert "cap" in jobs.check_submittable(camp, _profile(tmp, cap=10))[0]
        why = jobs.check_submittable(camp, _profile(tmp, pinned=("qmc_suite",)))
        assert len(why) == 1 and "dmrg_suite" in why[0]

        def refuse(argv, **kw):
            return SimpleNamespace(returncode=1, stdout="", stderr="Invalid account")
        with raises(jobs.SubmitError, match="Invalid account"):
            jobs.submit(camp, runner=refuse)


def test_array_mode():
    with tempfile.TemporaryDirectory() as tmp:
        sp = _spec()
        sp["campaign"]["array"] = True
        sp["runs"].append({**sp["runs"][0], "id": "r3"})
        sp.pop("gate")
        camp = jobs.write(jobs.validate(sp, base=ROOT), _profile(tmp), suite_dir=ROOT, commit="d" * 40)
        arr = [j for j in camp.jobs if j.array]
        assert len(arr) == 1 and arr[0].runs == ["r1", "r3"] and arr[0].array == 2
        txt = arr[0].script.read_text()
        assert "#SBATCH --array=0-1" in txt and "SLURM_ARRAY_TASK_ID" in txt
        assert jobs.total_max_core_hours(camp, 4) == 2 * (2 * 0.5) + 16 * 2 + 0.5


def test_campaign_outcome_and_pack():
    good = {"codes": {"x": {"answered": True, "ran": ["ground_state"], "refused": [], "not_run": [], "failed": [],
                            "file": "f.h5"}}}
    assert campaign.outcome(good) == []
    bad = {"codes": {"x": {"answered": True, "ran": [], "refused": [{"task": "t", "reasons": ["no"]}],
                           "not_run": [{"task": "u", "why": "adapter"}], "failed": [{"task": "v", "error": "boom"}]},
                     "y": {"answered": False, "not_answering": "later"}}}
    p = campaign.outcome(bad)
    assert len(p) == 5 and any("FAILED boom" in x for x in p) and any("not answering" in x for x in p)
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp) / "r-x.work"
        (w / "sub").mkdir(parents=True)
        (w / "sub" / "a.txt").write_text("hello")
        tg = campaign.pack_work(Path(tmp), "r", "x")
        assert tg.endswith("r-x-work.tar.gz") and Path(tg).exists() and not w.exists()
        assert campaign.pack_work(Path(tmp), "r", "y") is None


def test_campaign_run_one_records(monkeypatch=None):
    import spin_suite.runs as runs_mod
    with tempfile.TemporaryDirectory() as tmp:
        seen = {}

        def fake_run(model, tasks_, out, **kw):
            seen.update(kw, model=model, n=len(tasks_))
            (Path(out) / f"{kw['stem']}-qmc_suite.work").mkdir(parents=True)
            return {"hash": "h", "codes": {"qmc_suite": {"answered": True, "ran": ["thermodynamics"], "refused": [],
                                                         "not_run": [], "failed": [], "file": "x.h5"}}}
        old = runs_mod.run
        runs_mod.run = fake_run
        try:
            s = jobs.validate(_spec(), base=ROOT)
            s["campaign_dir"] = tmp
            rep = campaign.run_one(s, s["runs"][0], Path(tmp) / "results" / "r1")
        finally:
            runs_mod.run = old
        assert rep["problems"] == [] and seen["codes"] == ["qmc_suite"] and seen["stem"] == "r1"
        assert seen["options"] == {"qmc_suite": {"seeds": 4}} and seen["n"] == 1
        assert rep["codes"]["qmc_suite"]["work"].endswith("r1-qmc_suite-work.tar.gz")
        assert json.loads((Path(tmp) / "results" / "r1" / "r1.json").read_text())["id"] == "r1"


# ---- pins and manifest ----------------------------------------------------------------------------------------------
def test_names_commit():
    full = "02b8d6febeb10438ffe8f7ebb72c6f1f61aa9b32"
    assert pins.names_commit(full + "\n", "02b8d6f") and pins.names_commit("built from 02b8d6f\n", full)
    assert not pins.names_commit("02b8d6e\n", full) and not pins.names_commit("x", "abc")


def test_pin_check():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "build"
        d.mkdir()
        (d / "COMMIT").write_text("0123456789abcdef0123456789abcdef01234567\n")
        (d / "bin").write_bytes(b"binary")
        sha = pins.sha256_file(d / "bin")
        dep = Path(tmp) / "dep"
        dep.mkdir()
        (dep / "PROVENANCE.md").write_text("- commit: fedcba9876543210fedcba9876543210fedcba98 (from x)\n")
        pin = {"commit": "0123456789abcdef0123456789abcdef01234567", "path": str(d), "files": {"bin": sha},
               "deps": [{"name": "venv", "path": str(dep), "commit": "fedcba9", "commit_file": "PROVENANCE.md"}]}
        r = pins.check(prof.CodeEnv("x", pin=pin))
        assert r["ok"], r["problems"]
        assert r["deps"][0]["ok"] and r["observed"][f"sha256:bin"] == sha
        r = pins.check(prof.CodeEnv("x", pin={**pin, "commit": "1111111"}))
        assert not r["ok"] and "does not name commit" in r["problems"][0]
        r = pins.check(prof.CodeEnv("x", pin={**pin, "files": {"bin": "0" * 64}}))
        assert not r["ok"] and "sha256" in r["problems"][0]
        r = pins.check(prof.CodeEnv("x", pin={**pin, "path": str(Path(tmp) / "nope")}))
        assert not r["ok"] and "does not exist" in r["problems"][0]
        r = pins.check(prof.CodeEnv("x"))
        assert not r["ok"] and not r["pinned"]
        assert "FAIL" in pins.table([r])


def test_profile_pins_and_cluster_parse():
    doc = {"codes": {"a": {"setup": ["x"], "pin": {"commit": "abcdef1", "path": "/p"}}},
           "cluster": {"account": "z", "suite_setup": ["y"]}}
    codes = prof.parse(doc)
    assert codes["a"].pin == {"commit": "abcdef1", "path": "/p"}
    assert prof.parse_cluster(doc) == {"account": "z", "suite_setup": ["y"]}
    with raises(prof.ProfileError, match="unknown keys"):
        prof.parse({"codes": {"a": {"pin": {"commit": "abcdef1", "colour": 1}}}})
    with raises(prof.ProfileError, match="needs a commit"):
        prof.parse({"codes": {"a": {"pin": {"path": "/p"}}}})
    with raises(prof.ProfileError, match="unknown keys"):
        prof.parse_cluster({"cluster": {"acount": "typo"}})
    with raises(prof.ProfileError, match="list of strings"):
        prof.parse_cluster({"cluster": {"suite_setup": "module load x"}})


def test_manifest_packaged_and_match():
    m = manifest.load()
    assert manifest.check(m) == [] and m["suite"]["status"] == "release"
    from spin_suite import __version__
    assert m["suite"]["version"] == __version__
    for name, c in m["codes"].items():
        assert len(c["commit"]) == 40, name
    codes = {"qmc_suite": prof.CodeEnv("qmc_suite", pin={"commit": m["codes"]["qmc_suite"]["commit"][:7]}),
             "dmrg_suite": prof.CodeEnv("dmrg_suite", pin={"commit": "0" * 40}),
             "QED_NLCE_Spin": prof.CodeEnv("QED_NLCE_Spin"),
             "other": prof.CodeEnv("other", pin={"commit": "1" * 40})}
    mt = manifest.match(m, prof.Profile(path=None, codes=codes))
    assert mt["qmc_suite"]["status"] == "same" and mt["dmrg_suite"]["status"] == "different"
    assert mt["QED_NLCE_Spin"]["status"] == "unpinned" and mt["other"]["status"] == "not in release"
    assert mt["QED_Spin"]["status"] == "not connected"
    bad = json.loads(json.dumps(m))
    bad["codes"]["qmc_suite"]["commit"] = "02b8d6f"
    assert any("40-character" in p for p in manifest.check(bad))
    bad = json.loads(json.dumps(m))
    assert not any("every tier" in p for p in manifest.check(bad))   # a release: tiers 0 and 1 passed
    bad["validation"]["tier1"] = {"result": "pending"}
    assert any("every tier" in p for p in manifest.check(bad))
    assert "spin_suite" in manifest.table(m)


def test_private_profile_matches_manifest():
    """The private cluster profile pins exactly the release manifest's commits, and every [cluster] key is known."""
    doc = tomllib.loads(private_profile().read_text())
    codes = prof.parse(doc)
    cl = prof.parse_cluster(doc)
    assert {"account", "runs_dir", "suite_setup", "register", "max_core_hours"} <= set(cl)
    assert "{campaign}" in cl["register"] and "{job_ids}" in cl["register"]
    mt = manifest.match(manifest.load(), prof.Profile(path=None, codes=codes, cluster=cl))
    for name in codes:
        assert mt[name]["status"] == "same", (name, mt[name])
    for name, ce in codes.items():
        assert ce.pin.get("path") and any("SPIN_SUITE_THREADS" in s or "OMP_NUM_THREADS=1" in s for s in ce.setup), \
            name


def test_tier1_spec_validates():
    """validation/tier1/tier1.toml: every run, task and check is well formed; every run has a smoke entry or a
    partner role; the campaign's most it can bill stays under the profile's cap."""
    s = jobs.load_spec(ROOT / "validation" / "tier1" / "tier1.toml")
    ids = {r["id"] for r in s["runs"]}
    assert {"tri-dmrg-gs", "sq-qmc-cyl", "sq-nlce", "tri-cl-th"} <= ids and len(s["checks"]) >= 10
    kinds = {c["kind"] for c in s["checks"]}
    assert kinds == {"agree", "bound", "show"}
    for r in s["runs"]:
        assert r["smoke"] or r["id"].endswith("-half") or r["id"] == "tri-dmrg-th-L6", r["id"]
        if r["smoke"]:
            jobs.smoke_run(r)


def test_tier1_campaign_fits_the_private_profile():
    """With the private cluster profile, tier 1's campaign writes, every code it uses is pinned, and the most it can
    bill stays under the cap."""
    s = jobs.load_spec(ROOT / "validation" / "tier1" / "tier1.toml")
    with tempfile.TemporaryDirectory() as tmp:
        doc = tomllib.loads(private_profile().read_text())
        p = prof.Profile(path=None, codes=prof.parse(doc), cluster={**prof.parse_cluster(doc), "runs_dir": tmp})
        camp = jobs.write(s, p, suite_dir=ROOT, commit="e" * 40)
        tot = jobs.total_max_core_hours(camp, 4)
        assert tot <= 500, tot
        assert jobs.check_submittable(camp, p) == []


def test_tier1_dmrg_smoke_bond_dimension_is_exact():
    """Regression (tier 1's first gate, 2026-12-10): a DMRG ground-state or spectrum smoke run must use at least the
    exact bond dimension of its cluster, (2S + 1)^floor(N / 2). Below it the final sweep truncates, and TeNPy 1.1
    stops a ground-state search whose final sweep discards more than 1e-4 (dmrg_suite leaves that check on), so the
    gate fails on a smoke setting, not on the code. Both DMRG ground-state smoke runs had bond dimension 32 on 12-site
    clusters, where 64 is exact."""
    from spin_suite.adapters import dmrg
    s = jobs.load_spec(ROOT / "validation" / "tier1" / "tier1.toml")
    seen = 0
    for r in s["runs"]:
        sm = jobs.smoke_run(r)
        if sm is None or "dmrg_suite" not in sm["codes"]:
            continue
        if not {t["task"] for t in sm["tasks"]} & {"ground_state", "spectrum"}:
            continue
        lat = json.loads(Path(sm["model"]).read_text())["lattice"]
        spins = [float(b["S"]) for b in lat["basis"]]
        assert len(set(spins)) == 1, (r["id"], spins)
        cells = 1
        for n in sm["cluster"]["L"]:
            cells *= int(n)
        N = cells * len(spins)
        exact = int(round(2 * spins[0] + 1)) ** (N // 2)
        chi = int({**dmrg.DEFAULTS, **sm["options"].get("dmrg_suite", {})}["chi"])
        assert chi >= exact, f"{sm['id']}: bond dimension {chi} < exact {exact} for {N} sites"
        seen += 1
    assert seen == 2, seen


# ---- the worked example (examples/square_heisenberg) --------------------------------------------------------------
EXAMPLE = ROOT / "examples" / "square_heisenberg"


def test_example_model_is_tier1_square_model():
    """The worked example's model is tier 1's square-lattice model (same lattice, bonds and terms); only the default
    cluster differs (the laptop-size 3 x 4 cylinder, tier 1's smoke cluster)."""
    ex = json.loads((EXAMPLE / "model.json").read_text())
    t1 = json.loads((ROOT / "validation" / "models" / "square_heisenberg.json").read_text())
    for k in ("format", "energy_unit", "lattice", "bonds", "terms", "meta"):
        assert ex[k] == t1[k], k
    assert ex["cluster"] == {"L": [3, 4], "bc": ["open", "periodic"]}


def test_example_campaign_is_tier1_square_part():
    """examples/square_heisenberg/cluster.toml: its runs are tier 1's square-lattice runs at the same settings (so
    tier 1's results are this example's), without DMRG thermodynamics; every check names runs of the campaign; it
    has a gate and an after job."""
    s = jobs.load_spec(EXAMPLE / "cluster.toml")
    t1 = {r["id"]: r for r in jobs.load_spec(ROOT / "validation" / "tier1" / "tier1.toml")["runs"]}
    ids = [r["id"] for r in s["runs"]]
    assert set(ids) == {"sq-dmrg-gs", "sq-dmrg-gs-half", "sq-qmc-cyl", "sq-qmc-torus", "sq-nlce", "sq-cl-th",
                        "sq-cl-gs"}
    for r in s["runs"]:
        u = t1[r["id"]]
        for k in ("cluster", "codes", "tasks", "options", "cpus", "mem", "time"):
            assert r.get(k) == u.get(k), (r["id"], k)
        assert (r.get("smoke") is None) == (u.get("smoke") is None), r["id"]
        if r.get("smoke"):
            jobs.smoke_run(r)
    for c in s["checks"]:
        for side in ("a", "b"):
            assert c[side]["run"] in ids, (c["id"], side)
            assert c[side].get("partner") in (None, *ids), (c["id"], side)
    assert {c["kind"] for c in s["checks"]} == {"agree", "bound", "show"}
    assert s.get("gate") and s.get("after")


def test_example_campaign_fits_the_private_profile():
    """With the private cluster profile, the example campaign writes, every code is pinned, and its cap stays under
    the profile's."""
    s = jobs.load_spec(EXAMPLE / "cluster.toml")
    with tempfile.TemporaryDirectory() as tmp:
        doc = tomllib.loads(private_profile().read_text())
        p = prof.Profile(path=None, codes=prof.parse(doc), cluster={**prof.parse_cluster(doc), "runs_dir": tmp})
        camp = jobs.write(s, p, suite_dir=ROOT, commit="e" * 40)
        assert jobs.total_max_core_hours(camp, 4) <= 150
        assert jobs.check_submittable(camp, p) == []


def test_example_script_tasks_are_valid():
    """run_small.sh: plan, two runs and a compare, in that order; every task it asks for is a valid task."""
    import shlex
    from spin_suite import tasks as tk
    text = (EXAMPLE / "run_small.sh").read_text().replace("\\\n", " ")
    cmds = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("spin-suite ")]
    assert [c.split()[1] for c in cmds] == ["plan", "run", "run", "compare"]
    seen = 0
    for c in cmds:
        argv = shlex.split(c)[1:]
        if argv[0] == "run":
            names = [argv[i + 1] for i, a in enumerate(argv) if a == "--task"]
            params = [json.loads(argv[i + 1]) for i, a in enumerate(argv) if a == "--params"]
            for n, p in zip(names, params):
                tk.make(n, **p)
                seen += 1
    assert seen == 2
