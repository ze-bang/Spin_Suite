import copy
import json

from _util import raises

from spin_suite import jsonschema_lite as js
from spin_suite import support as sup
from spin_suite.tasks import TASK_NAMES

H = "0123456789abcdef" * 4


def good():
    """The answer of the design's example, completed to all six tasks."""
    t = {n: {"can": False, "engine": None, "cost": None, "reasons": [f"no {n} in this code"]} for n in TASK_NAMES}
    t["ground_state"] = {"can": True, "engine": "eigs", "cost": {"core_hours": 0.2, "memory_gb": 3.1}, "reasons": []}
    t["thermodynamics"] = {"can": True, "engine": "ftlm", "cost": None, "reasons": [],
                           "approximation": "sampled trace (finite-temperature Lanczos)"}
    return {"schema": "support/1", "code": "QED_Spin", "version": "0.7.1", "commit": "01b99252", "model_hash": H,
            "spin_model_version": "1.0.0", "tasks": t}


def test_schema_uses_only_implemented_keywords():
    js.check_schema(sup.schema())


def test_good_answer_reads():
    a = sup.read(good())
    assert a.code == "QED_Spin" and a.model_hash == H
    assert a.tasks["ground_state"].can and a.tasks["ground_state"].engine == "eigs"
    assert a.tasks["quench"].reasons == ("no quench in this code",)
    assert a.tasks["thermodynamics"].approximation.startswith("sampled")
    assert sup.read(json.dumps(good())).code == "QED_Spin"


def test_extensions_are_allowed():
    d = good()
    d["answered_by"] = "native"
    d["notes"] = {"anything": 1}                          # top-level extensions: allowed
    d["tasks"]["quench"]["engines"] = {"tebd": {"can": False, "reason": "no real time"}}
    d["tasks"]["quench"]["extra"] = 3                     # per-task extensions: allowed
    sup.read(d)


def _refused(mutate, words):
    d = copy.deepcopy(good())
    mutate(d)
    with raises(sup.SupportError, match=words):
        sup.read(d)


def test_malformed_answers_are_refused_with_the_place_named():
    _refused(lambda d: d.pop("commit"), "missing field 'commit'")
    _refused(lambda d: d.update(schema="support/2"), "$.schema")
    _refused(lambda d: d.update(model_hash="abc"), "$.model_hash")
    _refused(lambda d: d.update(model_hash=H.upper()), "$.model_hash")
    _refused(lambda d: d.update(version=1), "$.version")
    _refused(lambda d: d["tasks"].pop("quench"), "missing field 'quench'")
    _refused(lambda d: d["tasks"].update(phonons=d["tasks"]["quench"]), "unexpected field 'phonons'")
    _refused(lambda d: d["tasks"]["quench"].update(reasons=[]), "$.tasks.quench.reasons: at least 1")
    _refused(lambda d: d["tasks"]["ground_state"].update(reasons=["but slow"]), "$.tasks.ground_state.reasons")
    _refused(lambda d: d["tasks"]["ground_state"].update(engine=None), "$.tasks.ground_state.engine")
    _refused(lambda d: d["tasks"]["ground_state"].update(can="yes"), "$.tasks.ground_state.can")
    _refused(lambda d: d["tasks"]["ground_state"].pop("cost"), "missing field 'cost'")
    _refused(lambda d: d["tasks"]["ground_state"].update(cost={"core_hours": 1}), "missing field 'memory_gb'")
    _refused(lambda d: d["tasks"]["ground_state"].update(cost={"core_hours": -1, "memory_gb": 1}), ">= 0")
    _refused(lambda d: d["tasks"]["ground_state"].update(cost=3.0), "anyOf")
    _refused(lambda d: d["tasks"]["quench"].update(reasons=[""]), "at least 1 characters")
    _refused(lambda d: d["tasks"]["quench"].update(approximation=""), "approximation")
    _refused(lambda d: d["tasks"]["quench"].update(engines={"x": {"can": 1, "reason": ""}}), "engines.x.can")
    _refused(lambda d: d["tasks"]["quench"].update(engines={"x": {"can": True}}), "missing field 'reason'")


def test_every_violation_is_listed():
    d = good()
    d.pop("code")
    d["tasks"]["quench"]["reasons"] = []
    try:
        sup.read(d)
    except sup.SupportError as e:
        assert len(e.problems) == 2, e.problems
    else:
        raise AssertionError("not refused")


def test_not_json_and_not_an_object():
    with raises(sup.SupportError, match="not JSON"):
        sup.read("{not json")
    assert sup.problems([1, 2]) == ["$: a JSON object, not list"]


def test_make_builds_a_valid_answer_and_refuses_a_bad_one():
    t = {n: sup.cannot(f"no {n}") for n in TASK_NAMES}
    t["spectrum"] = sup.can("lanczos", cost={"core_hours": None, "memory_gb": 0.5})
    d = sup.make(code="X", version="1", commit="abc", model_hash=H, spin_model_version="1.0.0", tasks=t,
                 answered_by="native")
    assert sup.read(d).tasks["spectrum"].engine == "lanczos"
    t.pop("dynamics")
    with raises(sup.SupportError, match="dynamics"):
        sup.make(code="X", version="1", commit="abc", model_hash=H, spin_model_version="1.0.0", tasks=t)


def test_validator_rejects_unimplemented_keywords():
    with raises(js.SchemaError, match="not implemented"):
        js.validate(1, {"type": "number", "multipleOf": 2})
    with raises(js.SchemaError):
        js.check_schema({"properties": {"a": {"format": "date"}}})
