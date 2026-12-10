"""Regression tests for what the second stage-U2 tier-0 run (a smoke run) found. dmrg_suite says "can" for
ground_state and spectrum on the 2-site dimer_field model, and then its TeNPy two-site DMRG fails (it asserts L > 2).
That is dmrg_suite's own bug, reported to its maintainers. Tier 0 reports it as KNOWN-ISSUE through
validation/tier0/known_issues.json, which names it exactly, and any other failure stays FAIL."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIER0 = HERE.parent / "validation" / "tier0"

# the error tier 0 recorded for dimer_field / dmrg_suite / ground_state, paths shortened
ERR = ("AdapterError: dmrg_suite: the call exited with code 1 and wrote no answer; stderr ends:\n"
       '  File "/x/venv/lib/python3.14/site-packages/tenpy/algorithms/mps_common.py", line 441, in '
       "get_sweep_schedule\n    assert L > n\n           ^^^^^\nAssertionError\n")


def _tier0():
    spec = importlib.util.spec_from_file_location("tier0", TIER0 / "tier0.py")
    t0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0)
    return t0


def test_known_issue_reported_not_failed():
    t0 = _tier0()
    known = t0.load_known()
    for task in ("ground_state", "spectrum"):
        who, t, st, det = t0.failed_verdict(known, "dimer_field", "dmrg_suite", task, ERR)
        assert (who, t, st) == ("dmrg_suite", task, "KNOWN-ISSUE"), st
        assert "2-site" in det and "assert L > n" in det
    # the same error on another case, code or task, or another error on this one, stays a FAIL
    assert t0.failed_verdict(known, "xx_chain_open", "dmrg_suite", "ground_state", ERR)[2] == "FAIL"
    assert t0.failed_verdict(known, "dimer_field", "qmc_suite", "ground_state", ERR)[2] == "FAIL"
    assert t0.failed_verdict(known, "dimer_field", "dmrg_suite", "thermodynamics", ERR)[2] == "FAIL"
    other = "AdapterError: dmrg_suite: the call exited with code 1 and wrote no answer; stderr ends:\nMemoryError\n"
    assert t0.failed_verdict(known, "dimer_field", "dmrg_suite", "ground_state", other)[2] == "FAIL"


def test_known_issue_gone_is_reported():
    t0 = _tier0()
    known = t0.load_known()
    final = [t0.failed_verdict(known, "dimer_field", "dmrg_suite", "ground_state", ERR),
             ("dmrg_suite", "spectrum", "AGREE", "2 observables agree")]
    gone = t0.gone_verdicts(known, "dimer_field", final)
    assert [(g[0], g[1], g[2]) for g in gone] == [("dmrg_suite", "spectrum", "KNOWN-ISSUE-GONE")]
    assert "AGREE" in gone[0][3]
    assert t0.gone_verdicts(known, "xx_chain_open", final) == []


def test_known_issues_file_names_real_cases():
    t0 = _tier0()
    cases = {t0.case_name(c): c for c in json.loads((TIER0 / "cases.json").read_text())["cases"]}
    known = t0.load_known()
    assert known, "known_issues.json is empty or missing"
    for k in known:
        assert k["case"] in cases, k["case"]
        assert k["code"] in t0.CODES, k["code"]
        assert set(k["tasks"]) <= set(cases[k["case"]]["tasks"]), k["tasks"]
        assert k["match"] and all(isinstance(m, str) and m for m in k["match"])
        assert k["what"] and k["seen_with"]
    assert t0.load_known(TIER0 / "no_such_file.json") == []
