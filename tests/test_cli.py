import contextlib
import io
import json
import os
import tempfile

import spin_model

from spin_suite import cli


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(argv))
    return code, out.getvalue()


def test_tasks_lists_all_six():
    code, out = run("tasks")
    assert code == 0 and all(f"{n}:" in out for n in ("ground_state", "spectrum", "thermodynamics", "dynamics",
                                                       "quench", "classical_order"))


def test_check_support_accepts_and_refuses():
    from test_support_schema import good
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.json")
        json.dump(good(), open(f, "w"))
        assert run("check-support", f)[0] == 0
        bad = good()
        bad["tasks"].pop("quench")
        json.dump(bad, open(f, "w"))
        code, out = run("check-support", f)
        assert code == 1 and "REFUSED" in out and "quench" in out


def test_plan_pending_codes_only_runs_without_any_code():
    path = str(spin_model.examples.path("xxz_chain"))
    with tempfile.TemporaryDirectory() as d:
        j = os.path.join(d, "plan.json")
        code, out = run("plan", path, "--task", "thermodynamics", "--params", '{"temperatures": [1.0]}',
                        "--codes", "QED_Spin", "--json", j)
        assert code == 0 and "not answering" in out
        p = json.load(open(j))
        assert [r["verdict"] for r in p["rows"]] == ["not answering"]
        assert p["model"]["hash"] == spin_model.examples.load("xxz_chain").hash
