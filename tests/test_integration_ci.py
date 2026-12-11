"""The integration workflow (.github/workflows/integration.yml, 1.0.2) and tier 0's integration subset.

Before 1.0.2 no CI installed a simulation code: the plain CI runs the unit tests, the command line and the worked
example with the reference exact diagonalization only, so a QMC_Spin or DMRG_Spin release, or a release of a
dependency (TeNPy, numpy), that breaks how the suite plans with or runs them went unseen. The integration workflow
installs both codes as the README says and runs tier 0 on the subset in validation/tier0/integration.json. These
tests check that the subset is well formed, that its judge fails on every way a code can break, and that the
workflow installs what the README tells a user to install."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIER0 = ROOT / "validation" / "tier0"
WORKFLOW = ROOT / ".github" / "workflows" / "integration.yml"
STATUSES = {"AGREE", "REFUSED", "LIMIT"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _integration():
    return _load("integration", TIER0 / "integration.py")


def _readme_pip_lines():
    """{distribution: requirement} of the README's code pip lines (as tests/test_release.py reads them)."""
    out = {}
    for req in re.findall(r'pip install "((?:qmc-spin|dmrg-spin)[^"]*)"', (ROOT / "README.md").read_text()):
        out[re.match(r"[a-z-]+", req).group(0)] = req
    return out


def _passing_summary(spec):
    """A tier0.json summary that gives exactly the subset's expected verdicts, plus rows the subset does not judge."""
    cases = {}
    for name, c in spec["cases"].items():
        v = [[e["code"], e["task"], e["status"], f"because of the {e['reason']}" if e.get("reason") else "ok"]
             for e in c["expect"]]
        v.append(["reference", "classical_order", "NO-REFERENCE", "the reference has no classical_order"])
        v.append(["dmrg_suite", "ground_state", "KNOWN-ISSUE-GONE", "remove the entry"])
        cases[name] = {"verdicts": v, "rows": [], "classical_fixed": []}
    return {"cases": cases, "counts": {}}


def test_integration_subset_names_tier0_cases_and_their_tasks():
    integ = _integration()
    t0 = _load("tier0", TIER0 / "tier0.py")
    spec = integ.load()
    assert spec["codes"] == ["qmc_suite", "dmrg_suite"]
    cases = {t0.case_name(c): c for c in json.loads((TIER0 / "cases.json").read_text())["cases"]}
    for name, want in spec["cases"].items():
        assert name in cases, f"{name} is not a case of cases.json"
        c = cases[name]
        assert t0.case_codes(c, spec["codes"]) == spec["codes"], f"{name} does not run both codes"
        for e in want["expect"]:
            assert e["code"] in spec["codes"] and e["status"] in STATUSES, e
            assert e["task"] in c["tasks"] and e["task"] not in t0.skipped(c, e["code"]), (name, e)
        # every task of the case is judged for both codes, unless the case skips it for that code
        for code in spec["codes"]:
            judged = {e["task"] for e in want["expect"] if e["code"] == code}
            assert judged == set(c["tasks"]) - set(t0.skipped(c, code)), (name, code, judged)
    # both answers of both codes, the sign-problem refusal and an adapter limit are covered
    rows = [(e["code"], e["status"], e.get("reason")) for c in spec["cases"].values() for e in c["expect"]]
    for code in spec["codes"]:
        assert (code, "AGREE", None) in rows and any(r[0] == code and r[1] == "REFUSED" for r in rows), code
    assert ("qmc_suite", "REFUSED", "sign problem") in rows and any(r[1] == "LIMIT" for r in rows)
    assert integ.tier0_args(spec) == ["--codes", "qmc_suite,dmrg_suite", "--only", ",".join(spec["cases"])]


def test_integration_judge_fails_on_every_break():
    integ = _integration()
    spec = integ.load()
    good = _passing_summary(spec)
    assert integ.judge(spec, good) == []
    name = next(iter(spec["cases"]))
    other = list(spec["cases"])[1]

    def broken(edit):
        s = json.loads(json.dumps(good))
        edit(s)
        return integ.judge(spec, s)

    # a FAIL or DISAGREE row anywhere, even one the subset does not list
    assert broken(lambda s: s["cases"][name]["verdicts"].append(["tier0", "-", "FAIL", "boom"]))
    assert broken(lambda s: s["cases"][other]["verdicts"].append(["dmrg_suite", "dynamics", "DISAGREE", "z = 9"]))
    # a case not run
    assert any("not in tier0.json" in p for p in broken(lambda s: s["cases"].pop(other)))

    # a code that should answer reports an error instead (tier0.py: one FAIL row with task "-" and no task rows)
    def code_error(s):
        v = s["cases"][name]["verdicts"]
        v[:] = [r for r in v if r[0] != "qmc_suite"] + [["qmc_suite", "-", "FAIL", "ModuleNotFoundError: qmc_suite"]]
    probs = broken(code_error)
    assert any("FAIL" in p and "ModuleNotFoundError" in p for p in probs)
    assert sum("expected" in p for p in probs) == sum(e["code"] == "qmc_suite" for e in spec["cases"][name]["expect"])

    # an expected AGREE that refuses, hits a limit or a known issue; an expected refusal that runs
    def swap(case, code, status, to):
        def f(s):
            for r in s["cases"][case]["verdicts"]:
                if r[0] == code and r[2] == status:
                    r[2] = to
                    return
            raise AssertionError((case, code, status))
        return f
    for to in ("REFUSED", "LIMIT", "KNOWN-ISSUE", "RAN-UNCOMPARED"):
        assert any("expected AGREE" in p for p in broken(swap("dimer_field", "dmrg_suite", "AGREE", to))), to
    assert any("expected REFUSED" in p for p in broken(swap("square_j1j2", "qmc_suite", "REFUSED", "AGREE")))

    # a refusal for another reason than the one the case is there for
    def reword(s):
        for r in s["cases"]["square_j1j2"]["verdicts"]:
            if r[0] == "qmc_suite" and r[1] == "ground_state":
                r[3] = "qmc-gsse cannot run this model: three-site terms"
    assert any("'sign problem'" in p for p in broken(reword))


def test_integration_check_command():
    import contextlib
    import io
    import tempfile
    integ = _integration()
    spec = integ.load()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "tier0.json"
        p.write_text(json.dumps(_passing_summary(spec)))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert integ.main(["check", str(p)]) == 0
        assert "RESULT integration subset: PASS" in out.getvalue()
        s = _passing_summary(spec)
        s["cases"]["spin1_chain_d"]["verdicts"].append(["qmc_suite", "-", "FAIL", "support failed"])
        p.write_text(json.dumps(s))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert integ.main(["check", str(p)]) == 1
        assert "RESULT integration subset: FAIL" in out.getvalue()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert integ.main(["args"]) == 0
    assert out.getvalue().split() == integ.tier0_args(spec)


def test_integration_workflow_installs_what_the_readme_says():
    text = WORKFLOW.read_text()
    readme = _readme_pip_lines()
    env = dict(re.findall(r'^\s+(QMC_SPIN|DMRG_SPIN): "([^"]+)"$', text, re.M))
    assert env == {"QMC_SPIN": readme["qmc-spin"], "DMRG_SPIN": readme["dmrg-spin"]}, (env, readme)
    assert 'python -m venv ~/venvs/qmc  && ~/venvs/qmc/bin/pip install "$QMC_SPIN"' in text
    assert 'python -m venv ~/venvs/dmrg && ~/venvs/dmrg/bin/pip install "$DMRG_SPIN"' in text
    assert "cp examples/square_heisenberg/profile.example.toml ~/spin_suite_profile.toml" in text
    assert 'SPIN_SUITE_PROFILE=$HOME/spin_suite_profile.toml' in text
    assert "python validation/tier0/tier0.py out/tier0 --workers 4 $(python validation/tier0/integration.py args)" \
        in text
    assert "python validation/tier0/integration.py check out/tier0/tier0.json" in text
    assert 'test "$TIER0_EXIT" = 0' in text
    assert "actions/upload-artifact" in text and "out/tier0/tier0.json" in text


def test_integration_workflow_triggers_and_runner():
    text = WORKFLOW.read_text()
    m = re.search(r'cron: "(\S+) (\S+) (\S+) (\S+) (\S+)"', text)
    assert m, "no weekly schedule"
    minute, hour, dom, month, dow = m.groups()
    assert minute.isdigit() and int(minute) % 15 != 0, "pick an off-hour minute (not :00, :15, :30, :45)"
    assert dom == "*" and month == "*" and dow != "*", "weekly"
    assert re.search(r"^  workflow_dispatch:", text, re.M)
    paths = re.findall(r'^\s+- "([^"]+)"$', text.split("paths:", 1)[1].split("concurrency:", 1)[0], re.M)
    for p in ("spin_suite/adapters/**", "spin_suite/plan.py", "spin_suite/manifest.toml",
              ".github/workflows/integration.yml", "validation/tier0/integration.json"):
        assert p in paths, p
    assert "if: ${{ !github.event.repository.private }}" in text
    assert "runs-on: ubuntu-latest" in text and 'python-version: "3.12"' in text
    assert 'OMP_NUM_THREADS: "1"' in text
    assert "60 days" in text and "60 days" in (ROOT / "docs" / "validation.md").read_text()
    for run in re.findall(r"run: \|\n((?:\s{10}.*\n)+)", text):
        assert "${{" not in run, "pass values to run steps through env, not expressions"
