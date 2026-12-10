"""(Stage U1's record, kept for reference at the commit it ran (cf9c2c4); its crafted models now live in
validation/models/. Stage U2's tier 0 is validation/tier0/tier0.py.)

Tier 0 of the planner (stage U1): does the planner say, for every model and task, exactly what qmc_suite and
dmrg_suite themselves say? Run in the suite's environment after the job has written, per model,
  plans/<name>.json         spin-suite plan <model> --task all --json   (every code, through the adapters)
  native_qmc/<name>.json    python -m qmc_suite.spinmodel support <model>   (qmc_suite's own command, its env)
  native_dmrg.jsonl         validation/tier0/native_dmrg.py   (dmrg_suite's own support calls, its env)

    python check.py WORKDIR MODELS_LIST expected.json

Checks, per model:
  hash      the plan's model hash = spin_model's hash of the file (this process) = each code's own hash
  schema    each code's answer passes the support/1 reader, and is "answered"
  engines   every engine verdict the code gives appears in the answer, unchanged (can, and the reason, verbatim)
  tasks     per task: can = (some engine the adapter's task table assigns claims); a "cannot" lists exactly those
            engines' reasons, in order, each "<engine>: <reason>"; a "can" names a claiming engine; a task no engine
            does is "cannot" with the adapter's stated reason
  pending   ED, NLCE and classical Monte Carlo: "not answering", naming the work that gives the answer
  crafted   the expected verdicts and words of expected.json
Prints one RESULT line per model and a final RESULT line; exit code 0 only if every check passed."""
import json
import sys
from pathlib import Path

import spin_model

from spin_suite import support as sup
from spin_suite.adapters import dmrg as ad_dmrg
from spin_suite.adapters import qmc as ad_qmc
from spin_suite.adapters.pending import PENDING
from spin_suite.tasks import TASK_NAMES

W = Path(sys.argv[1])
models = [line.split() for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]   # name path
expected = json.loads(Path(sys.argv[3]).read_text())
native_dmrg = {}
for line in (W / "native_dmrg.jsonl").read_text().splitlines():
    r = json.loads(line)
    native_dmrg[r["model"]] = r
ABBR = {"ground_state": "gs", "spectrum": "sp", "thermodynamics": "th", "dynamics": "dy", "quench": "qu",
        "classical_order": "co"}

total_checks, failed_models, matrix = 0, [], []


class Checker:
    def __init__(self, name):
        self.name, self.n, self.fails = name, 0, []

    def ok(self, cond, what):
        self.n += 1
        if not cond:
            self.fails.append(what)
        return cond


def task_verdicts(C, ans, mapping_engines, no_engine, task_order_engines):
    """Task-level checks shared by both codes. mapping_engines(task) -> {engine: {"can", "reason"}} from the code's
    native answer (in the adapter's order); no_engine: {task: reason}."""
    for t in TASK_NAMES:
        ts = ans["tasks"][t]
        if t in no_engine:
            C.ok(ts["can"] is False and ts["reasons"] == [no_engine[t]], f"{t}: no-engine task not refused as stated")
            continue
        nat = mapping_engines(t)
        C.ok(ts.get("engines", {}) == nat, f"{t}: engine verdicts differ from the code's: "
                                           f"{ts.get('engines')} vs {nat}")
        any_can = any(v["can"] for v in nat.values())
        C.ok(ts["can"] == any_can, f"{t}: can = {ts['can']} but the code's engines say {any_can}")
        if ts["can"]:
            C.ok(ts["engine"] in nat and nat[ts["engine"]]["can"], f"{t}: engine {ts['engine']} does not claim")
        else:
            want = [f"{e}: {v['reason']}" for e, v in nat.items()]
            C.ok(ts["reasons"] == want, f"{t}: reasons {ts['reasons']} != the code's {want}")


for name, path in models:
    C = Checker(name)
    plan = json.loads((W / "plans" / f"{name}.json").read_text())
    h = spin_model.load(path).hash
    C.ok(plan["model"]["hash"] == h, "plan hash != spin_model hash")
    row = [name]
    # ---- pending codes ----
    for code, (_, item) in PENDING.items():
        a = plan["answers"].get(code, {})
        C.ok(a.get("status") == "not answering" and item.split()[-1] in a.get("note", ""),
             f"{code}: not reported as not answering with its work item: {a}")
    # ---- qmc_suite ----
    ans = plan["answers"].get("qmc_suite", {})
    nq = json.loads((W / "native_qmc" / f"{name}.json").read_text())
    if C.ok("schema" in ans, f"qmc_suite: no answer ({ans.get('status')}: {ans.get('note', '')[:300]})"):
        C.ok(not sup.problems(ans), f"qmc_suite: answer breaks support/1: {sup.problems(ans)}")
        C.ok(ans["model_hash"] == h == nq["spin_model_hash"],
             f"qmc_suite: hashes differ: answer {ans['model_hash']}, spin_model {h}, qmc_suite {nq['spin_model_hash']}")
        nat_eng = {k: {"can": bool(v["claims"]), "reason": v["reason"]} for k, v in nq.items()
                   if isinstance(v, dict) and "claims" in v}
        C.ok(len(nat_eng) >= 2, f"qmc_suite: native answer has {len(nat_eng)} engines")

        def q_map(t, nat_eng=nat_eng):
            return {e: nat_eng[e] for e in ad_qmc.TASK_ENGINES[t] if e in nat_eng}
        task_verdicts(C, ans, q_map, ad_qmc.NO_ENGINE, None)
        # every native engine verdict appears in at least one task, unchanged
        seen = {}
        for t in TASK_NAMES:
            seen.update(ans["tasks"][t].get("engines", {}))
        C.ok(seen == nat_eng, f"qmc_suite: engine verdicts in the answer {seen} != the code's {nat_eng}")
        row.append("qmc_suite " + " ".join(
            f"{ABBR[t]}={'+' + ans['tasks'][t]['engine'] if ans['tasks'][t]['can'] else '-'}" for t in TASK_NAMES))
    # ---- dmrg_suite ----
    ans = plan["answers"].get("dmrg_suite", {})
    nd = native_dmrg.get(path)
    if C.ok("schema" in ans, f"dmrg_suite: no answer ({ans.get('status')}: {ans.get('note', '')[:300]})") and \
            C.ok(nd is not None and "refused" not in nd, f"dmrg_suite: no native answer for {path}"):
        C.ok(not sup.problems(ans), f"dmrg_suite: answer breaks support/1: {sup.problems(ans)}")
        C.ok(ans["model_hash"] == h == nd["spin_model_hash"],
             f"dmrg_suite: hashes differ: answer {ans['model_hash']}, spin_model {h}, dmrg_suite {nd['spin_model_hash']}")
        gs = {f"{r['backend']}/{r['symmetry']}": {"can": bool(r["claims"]), "reason": r["reason"]}
              for r in nd["ground_state"]}
        rt = {k: {"can": v["claims"], "reason": v["reason"]} for k, v in nd["evolve"].items()}
        RT = ("tenpy/tdvp", "tenpy/tebd", "itensors/tdvp", "block2/tdvp")

        def d_map(t, gs=gs, rt=rt, nd=nd):
            if t == "ground_state":
                return dict(gs)
            if t == "spectrum":
                return {k: v for k, v in gs.items() if k.split("/")[0] in ("tenpy", "block2")}
            if t == "thermodynamics":
                return {"tenpy/purification": {"can": nd["purification"]["claims"],
                                               "reason": nd["purification"]["reason"]}}
            m = {k: rt[k] for k in RT}
            if t == "dynamics":
                m["ddmrg"] = {"can": nd["ddmrg"]["claims"], "reason": nd["ddmrg"]["reason"]}
            return m
        task_verdicts(C, ans, d_map, ad_dmrg.NO_ENGINE, None)
        C.ok(len(gs) == 6, f"dmrg_suite: {len(gs)} ground-state rows, expected 6 (3 backends x 2 symmetries)")
        row.append("dmrg_suite " + " ".join(
            f"{ABBR[t]}={'+' + ans['tasks'][t]['engine'] if ans['tasks'][t]['can'] else '-'}" for t in TASK_NAMES))
    # ---- crafted expectations ----
    for e in expected.get(name, []):
        a = plan["answers"].get(e["code"], {})
        if not C.ok("tasks" in a, f"crafted {e}: no answer"):
            continue
        ts = a["tasks"][e["task"]]
        if "can" in e:
            C.ok(ts["can"] == e["can"], f"crafted {e['code']} {e['task']}: can = {ts['can']}, expected {e['can']}")
        if "engine" in e:
            C.ok(ts["engine"] == e["engine"], f"crafted {e['code']} {e['task']}: engine {ts['engine']}")
        if "words" in e:
            text = " | ".join(ts["reasons"])
            C.ok(all(w in text for w in e["words"]), f"crafted {e['code']} {e['task']}: {e['words']} not in {text}")
        if "engine_verdict" in e:
            eng, can, words = e["engine_verdict"]
            v = ts.get("engines", {}).get(eng)
            C.ok(v is not None and v["can"] == can and words in v["reason"],
                 f"crafted {e['code']} {e['task']}: engine {eng} verdict {v}, expected can={can} with {words!r}")
    total_checks += C.n
    matrix.append(row)
    print(f"RESULT {name}: {'PASS' if not C.fails else 'FAIL'} ({C.n} checks)")
    for f in C.fails[:20]:
        print(f"  FAIL {f}")
    if C.fails:
        failed_models.append(name)

print("# verdict matrix (+engine = can, by that engine; - = cannot): gs ground_state, sp spectrum, th thermodynamics, "
      "dy dynamics, qu quench, co classical_order")
for row in matrix:
    print("#   " + row[0] + ": " + " | ".join(row[1:]))
print(f"RESULT tier0: {'PASS' if not failed_models else 'FAIL'} ({len(models)} models, {total_checks} checks"
      + (f"; failed: {', '.join(failed_models)}" if failed_models else "") + ")")
sys.exit(1 if failed_models else 0)
