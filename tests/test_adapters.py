"""The adapters' translations, on answers shaped exactly as qmc_suite's and dmrg_suite's own (recorded from their
source: qmc_suite.spinmodel.support, dmrg_suite.spinmodel.support and evolve.support). The real answers are compared
by validation/tier0, on a machine where the codes are installed."""
import os
import sys

from _util import raises

from spin_suite import profile as prof
from spin_suite import support as sup
from spin_suite.adapters import NotAnswering, PendingAdapter, all_adapters, by_code
from spin_suite.adapters import dmrg, qmc
from spin_suite.tasks import TASK_NAMES

H = "ab" * 32
GFMC = ("spin-1/2 terms zz, hz, hop, hx, loop (qmc_suite.gfmc.models.from_model): exact when sign-free, a fixed-node "
        "upper bound with a node guide otherwise")


def qmc_native(gsse, sse, gfmc=True, sign_free=True):
    s = {"name": "m", "spin_model_hash": H, "N": 4, "S": [0.5], "qmc-gsse": {"claims": gsse[0], "reason": gsse[1]},
         "qmc-sse": {"claims": sse[0], "reason": sse[1]}}
    if gfmc:
        s["gfmc"] = {"claims": True, "reason": GFMC}
    return {"probe": "qmc_support/1", "version": "1.1.0", "commit": "3b11206a", "dirty": False,
            "spin_model_version": "1.0.0", "spin_model_commit": "31e2ddd (vendored)", "support": s,
            "sign_free": sign_free, "refused": None}


def test_qmc_sign_free_chain():
    n = qmc_native((True, "terms on one or two sites, sign-free under pi rotation about the local z axis on 8 of 16 "
                          "sites"), (True, "U(1) spin-1/2 XXZ terms"))
    d = qmc.translate(n, "0.1.0")
    a = sup.read(d)
    assert a.model_hash == H and a.code == "qmc_suite" and a.commit == "3b11206a"
    gs, th = a.tasks["ground_state"], a.tasks["thermodynamics"]
    assert gs.can and gs.engine == "gfmc" and gs.approximation is None
    assert th.can and th.engine == "qmc-gsse" and th.approximation is None
    assert th.engines == {"qmc-gsse": {"can": True, "reason": n["support"]["qmc-gsse"]["reason"]},
                          "qmc-sse": {"can": True, "reason": "U(1) spin-1/2 XXZ terms"}}
    for t in ("spectrum", "dynamics", "quench", "classical_order"):
        assert not a.tasks[t].can and a.tasks[t].reasons == (qmc.NO_ENGINE[t],)


def test_qmc_frustrated_model_reasons_verbatim():
    why_g = "frustrated: the hop terms around the cycle through sites 0 1 2 carry a sign no gauge removes"
    why_s = "the hop signs are frustrated: no sublattice gauge makes them sign-free"
    d = qmc.translate(qmc_native((False, why_g), (False, why_s), sign_free=False), "0.1.0")
    a = sup.read(d)
    th = a.tasks["thermodynamics"]
    assert not th.can and th.reasons == (f"qmc-gsse: {why_g}", f"qmc-sse: {why_s}")
    gs = a.tasks["ground_state"]                 # only GFMC claims: a fixed-node bound, said so
    assert gs.can and gs.engine == "gfmc" and gs.approximation == qmc.FIXED_NODE
    assert gs.engines["qmc-gsse"] == {"can": False, "reason": why_g}


def test_qmc_spin_one_prefers_gsse_without_gfmc():
    d = qmc.translate(qmc_native((True, "terms on one or two sites, sign-free under identity (the file's own frames)"),
                                 (False, "spin 1/2 only"), gfmc=False), "0.1.0")
    a = sup.read(d)
    assert a.tasks["ground_state"].engine == "qmc-gsse" and a.tasks["ground_state"].approximation == qmc.LOW_T
    assert "gfmc" not in a.tasks["ground_state"].engines


def test_qmc_frustrated_without_gfmc_cannot_ground_state():
    d = qmc.translate(qmc_native((False, "frustrated"), (False, "frustrated hops"), gfmc=False, sign_free=False),
                      "0.1.0")
    gs = sup.read(d).tasks["ground_state"]
    assert not gs.can and gs.reasons == ("qmc-gsse: frustrated", "qmc-sse: frustrated hops")


def test_qmc_whole_file_refused():
    n = {"probe": "qmc_support/1", "version": "1.1.0", "commit": "x", "dirty": True, "spin_model_version": "1.0.0",
         "refused": "ValueError: an infinite model (bc infinite) is for DMRG; QMC needs a finite cluster",
         "model_hash_suite": H}
    a = sup.read(qmc.translate(n, "0.1.0"))
    assert a.commit == "x-dirty"
    assert not a.tasks["thermodynamics"].can
    assert a.tasks["thermodynamics"].reasons == ("qmc_suite: " + n["refused"],)
    assert all(not a.tasks[t].can for t in TASK_NAMES)


def dmrg_native(S=0.5, infinite=False, u1=True):
    rows = []
    for b, syms in (("tenpy", ("U1:Sz", "none")), ("block2", ("SU2", "U1:Sz")), ("itensors", ("U1:Sz", "none"))):
        for s in syms:
            ok, why = True, ""
            if b == "block2" and S != 0.5:
                ok, why = False, (f"Unsupported: block2: spin 1/2 on every site only (this spec has S = [{S}]; any S "
                                  f"and mixed S run on tenpy)")
            elif b == "itensors" and S not in (0.5, 1.0):
                ok, why = False, f"Unsupported: itensors: S = {S}"
            elif s == "SU2":
                ok, why = False, "ValueError: not SU(2) invariant"
            elif s == "U1:Sz" and not u1:
                ok, why = False, "ValueError: does not conserve total S^z"
            rows.append({"backend": b, "symmetry": s, "claims": ok, "reason": why})
    fin = "time evolution runs on finite MPS only (infinite MPS are not in stage S5)"
    rt = [{"engine": "tenpy/tdvp", "claims": not infinite, "reason": fin if infinite else ""},
          {"engine": "tenpy/tebd", "claims": not infinite, "reason": fin if infinite else ""},
          {"engine": "itensors/tdvp", "claims": not infinite, "reason": fin if infinite else ""},
          {"engine": "block2/tdvp", "claims": False, "reason": "block2: no time evolution is wired in dmrg_suite"}]
    return {"probe": "dmrg_support/1", "version": "1.0.0", "commit": "bd7e89bc", "dirty": False,
            "spin_model_version": "1.0.0", "spin_model_commit": "31e2ddd (vendored)", "refused": None,
            "spin_model_hash": H, "infinite": infinite, "ground_state": rows, "realtime": rt,
            "purification": ({"method": None, "claims": False, "reason": "Unsupported: purification: finite specs only"}
                             if infinite else {"method": "tebd", "claims": True, "reason": ""}),
            "ddmrg": ({"claims": False, "reason": "Unsupported: ddmrg: finite specs only"} if infinite else
                      {"claims": True, "reason": ""})}


def test_dmrg_spin_half_chain():
    a = sup.read(dmrg.translate(dmrg_native(), "0.1.0"))
    assert a.code == "dmrg_suite" and a.commit == "bd7e89bc"
    assert a.tasks["ground_state"].engine == "tenpy/U1:Sz"
    assert set(a.tasks["ground_state"].engines) == {"tenpy/U1:Sz", "tenpy/none", "block2/SU2", "block2/U1:Sz",
                                                    "itensors/U1:Sz", "itensors/none"}
    assert set(a.tasks["spectrum"].engines) == {"tenpy/U1:Sz", "tenpy/none", "block2/SU2", "block2/U1:Sz"}
    assert a.tasks["thermodynamics"].engine == "tenpy/purification"
    assert a.tasks["dynamics"].engine == "tenpy/tdvp" and "ddmrg" in a.tasks["dynamics"].engines
    assert a.tasks["quench"].engine == "tenpy/tdvp" and "ddmrg" not in a.tasks["quench"].engines
    assert not a.tasks["classical_order"].can


def test_dmrg_spin_two_block2_refuses_tenpy_claims():
    n = dmrg_native(S=2.0)
    a = sup.read(dmrg.translate(n, "0.1.0"))
    gs = a.tasks["ground_state"]
    assert gs.can and gs.engine == "tenpy/U1:Sz"
    assert gs.engines["block2/U1:Sz"]["can"] is False
    assert "spin 1/2 on every site only" in gs.engines["block2/U1:Sz"]["reason"]
    assert gs.engines["itensors/U1:Sz"] == {"can": False, "reason": "Unsupported: itensors: S = 2.0"}


def test_dmrg_infinite_cylinder():
    n = dmrg_native(infinite=True)
    for r in n["ground_state"]:
        if r["backend"] != "tenpy":
            r.update(claims=False, reason=f"Unsupported: {r['backend']}: finite MPS only")
    a = sup.read(dmrg.translate(n, "0.1.0"))
    assert a.tasks["ground_state"].can and a.tasks["spectrum"].can
    th = a.tasks["thermodynamics"]
    assert not th.can and th.reasons == ("tenpy/purification: Unsupported: purification: finite specs only",)
    q = a.tasks["quench"]
    assert not q.can and len(q.reasons) == 4 and q.reasons[0].startswith("tenpy/tdvp: time evolution runs on finite")


def test_dmrg_whole_file_refused():
    n = {"probe": "dmrg_support/1", "version": "1.0.0", "commit": "c", "dirty": False, "spin_model_version": "1.0.0",
         "spin_model_commit": "x", "refused": "ModelError: bad file", "model_hash_suite": H}
    a = sup.read(dmrg.translate(n, "0.1.0"))
    assert all(not a.tasks[t].can for t in TASK_NAMES)
    assert a.tasks["ground_state"].reasons == ("dmrg_suite: ModelError: bad file",)


def test_pending_codes_name_their_work_item():
    for code, words in (("QED_Spin", "qed.support"),):
        with raises(NotAnswering, match=words):
            PendingAdapter(code).support(None, None)


def test_adapter_registry():
    codes = [a.code for a in all_adapters()]
    assert codes == ["QED_Spin", "QED_NLCE_Spin", "Classical_MCMC_Spin", "qmc_suite", "dmrg_suite"]
    assert [a.code for a in by_code(["dmrg_suite"])] == ["dmrg_suite"]
    with raises(ValueError, match="unknown codes"):
        by_code(["peps_suite"])
    for a in all_adapters():
        for src in ([a.probe_source()] if a.probe else []) + ([a.runner_source()] if a.runner else []):
            assert "import spin_suite" not in src and "from spin_suite" not in src   # never needs the suite


def test_profile_parse_and_refusals():
    p = prof.parse({"codes": {"qmc_suite": {"setup": ["module load python", "source venv/bin/activate"],
                                            "python": "python3", "timeout_s": 60, "env": {"OMP_NUM_THREADS": "1"}}}})
    ce = p["qmc_suite"]
    assert ce.setup == ("module load python", "source venv/bin/activate") and ce.python == "python3"
    assert prof.shell_script(ce).splitlines()[:2] == ["module load python", "source venv/bin/activate"]
    for bad, words in (({"codes": {"x": {"setup": "one line"}}}, "list of shell lines"),
                       ({"codes": {"x": {"pyhton": "p"}}}, "unknown keys"),
                       ({"codes": {"x": {"timeout_s": 0}}}, "timeout_s"),
                       ({"codes": {"x": {"env": {"A": 1}}}}, "env")):
        with raises(prof.ProfileError, match=words):
            prof.parse(bad)
    assert prof.Profile(None, {}).env_for("dmrg_suite").python == "python"


def test_profile_loads_from_file():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "profile.toml")
        with open(f, "w") as fh:
            fh.write('[codes.dmrg_suite]\nsetup = ["export A=1"]\nlogin_shell = true\n')
        p = prof.load(f)
        assert p.path == os.path.realpath(f) and p.env_for("dmrg_suite").login_shell is True


def test_call_runs_in_a_separate_process_without_the_suites_python_path():
    probe = ("import json, os, sys\n"
             "json.dump({'argv': sys.argv[1:], 'pythonpath': os.environ.get('PYTHONPATH'), 'x': os.environ.get('X'),"
             " 'cwd_files': os.listdir('.')}, open(sys.argv[1], 'w'))\n")
    ce = prof.CodeEnv("fake", setup=("export X=from_setup",), python=sys.executable, timeout_s=60)
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = "/the/suite/path"
    try:
        r = prof.call_python(ce, probe, ["model.json", "null"])
    finally:
        if old is None:
            os.environ.pop("PYTHONPATH")
        else:
            os.environ["PYTHONPATH"] = old
    import json
    d = json.loads(r.output)
    assert d["argv"][1:] == ["model.json", "null"] and d["argv"][0].endswith("out.json")
    assert d["pythonpath"] is None and d["x"] == "from_setup"
    assert d["cwd_files"] == []                       # an empty working folder: no module there to shadow the code's


def test_call_failure_is_an_error_not_an_answer():
    ce = prof.CodeEnv("fake", setup=("echo setting up >&2",), python=sys.executable, timeout_s=60)
    with raises(prof.CallError, match="exited with code 3"):
        prof.call_python(ce, "import sys; sys.exit(3)", [])
    with raises(prof.CallError, match="wrote no answer"):
        prof.call_python(ce, "pass", [])


def test_call_with_a_relative_run_folder():
    """A relative run folder (``spin-suite run --out out/x``, or tier 0 given ``out/tier0``) reaches the code. Before
    1.0.2 the runner, started inside the run folder, was handed that folder's relative path again and found no
    request.json, so every task a code could do failed (the integration workflow's first dry check, 2026-12-11)."""
    import json
    import tempfile
    from pathlib import Path

    from spin_suite.adapters.base import Adapter, RunRequest
    runner = ("import json, os, sys\n"
              "out, req_path = sys.argv[1], sys.argv[2]\n"
              "json.dump({'x': json.load(open(req_path))['x'], 'cwd': os.getcwd()}, open(out, 'w'))\n")

    class Fake(Adapter):
        code = "fake"

        def runner_source(self):
            return runner

    ce = prof.CodeEnv("fake", python=sys.executable, timeout_s=60)
    profile = prof.Profile(path=None, codes={"fake": ce})
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            req = RunRequest(ref=None, answer=None, workdir=Path("out") / "case-fake.work")
            rec = Fake().call_runner(req, None, profile, {"x": 7}, "fake-ground_state")
            direct = prof.call_python(ce, "import json, sys; json.dump({'ok': 1}, open(sys.argv[1], 'w'))", [],
                                      cwd="probe/folder")
        finally:
            os.chdir(here)
        d = Path(tmp) / "out" / "case-fake.work" / "fake-ground_state"
        assert rec["x"] == 7 and os.path.samefile(rec["cwd"], d)
        assert all((d / f).is_file() for f in ("request.json", "out.json", "stderr.txt"))
        assert json.loads(direct.output) == {"ok": 1} and (Path(tmp) / "probe" / "folder" / "out.json").is_file()
