"""Tier 0's integration subset (integration.json; .github/workflows/integration.yml): a few cases that a fresh install
of the public QMC_Spin and DMRG_Spin releases runs through the suite in minutes, and the verdicts they must give.

    python validation/tier0/integration.py args               # tier0.py's --codes and --only for the subset
    python validation/tier0/integration.py check TIER0_JSON   # judge tier0.py's tier0.json; exit 0 only if it passed

`check` fails if
  - any row of any case is FAIL or DISAGREE (tier0.py's own acceptance);
  - a case of the subset is missing from TIER0_JSON;
  - a row the subset expects is missing or has another status: a code that should answer and agree but reports an
    error, refuses, hits an adapter limit or a known issue instead, or one that should refuse but runs;
  - a refusal's reason lacks the words the subset expects in it.
Rows the subset does not list (KNOWN-ISSUE-GONE, SKIPPED, NO-REFERENCE) are printed and not judged. Standard library
only, so it runs with any Python."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parent / "integration.json"
BAD = ("FAIL", "DISAGREE")


def load(path=SPEC) -> dict:
    return json.loads(Path(path).read_text())


def tier0_args(spec) -> list:
    """tier0.py's arguments that select the subset: --codes A,B --only C1,C2,..."""
    return ["--codes", ",".join(spec["codes"]), "--only", ",".join(spec["cases"])]


def judge(spec, summary) -> list:
    """Problems (strings) of tier0.json's ``summary`` against the subset ``spec``; empty if it passed."""
    problems = []
    cases = summary.get("cases", {})
    for name, case in cases.items():
        for who, task, status, detail in case["verdicts"]:
            if status in BAD:
                problems.append(f"{name} {who} {task}: {status} {detail[:300]}")
    for name, want in spec["cases"].items():
        if name not in cases:
            problems.append(f"{name}: not in tier0.json (was it run?)")
            continue
        rows = {}
        for who, task, status, detail in cases[name]["verdicts"]:
            rows.setdefault((who, task), []).append((status, detail))
        for e in want["expect"]:
            got = rows.get((e["code"], e["task"]), [])
            if not any(st == e["status"] for st, _ in got):
                seen = ", ".join(f"{st} {det[:200]}" for st, det in got) or "no row"
                problems.append(f"{name} {e['code']} {e['task']}: expected {e['status']}, got {seen}")
                continue
            if e.get("reason") and not any(st == e["status"] and e["reason"] in det for st, det in got):
                problems.append(f"{name} {e['code']} {e['task']}: {e['status']} without {e['reason']!r} in its reason")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    spec = load()
    if argv[:1] == ["args"] and len(argv) == 1:
        print(" ".join(tier0_args(spec)))
        return 0
    if argv[:1] == ["check"] and len(argv) == 2:
        summary = json.loads(Path(argv[1]).read_text())
        for name, case in summary.get("cases", {}).items():
            for who, task, status, detail in case["verdicts"]:
                print(f"  {name:<16} {who:<11} {task:<16} {status:<16} {detail[:120]}")
        problems = judge(spec, summary)
        for p in problems:
            print(f"PROBLEM {p}")
        n = sum(len(c["expect"]) for c in spec["cases"].values())
        print(f"RESULT integration subset: {'PASS' if not problems else 'FAIL'} ({len(spec['cases'])} cases, "
              f"{n} expected verdicts, {len(problems)} problems; counts {summary.get('counts')})")
        return 0 if not problems else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
