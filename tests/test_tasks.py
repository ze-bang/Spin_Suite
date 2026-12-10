import json

from _util import raises

from spin_suite import tasks as tk


def test_six_tasks_named_as_in_support1():
    assert tk.TASK_NAMES == ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
    assert set(tk.CLASSES) == set(tk.TASK_NAMES)


def test_defaults_validate_and_round_trip_through_json():
    for n in tk.TASK_NAMES:
        t = tk.default(n)
        assert t.name == n
        d = json.loads(json.dumps(t.to_dict()))
        assert d["task"] == n
        assert tk.from_dict(d) == t


def test_full_parameters_round_trip():
    ts = [tk.make("ground_state", observables=["energy", "structure_factor"], wavevectors=[[0.5, 0.5]],
                  sector={"Sz": 0}, cluster={"L": [4, 4], "bc": "periodic"}),
          tk.make("spectrum", levels=3, sectors=[{"Sz": 0}, {"Sz": 1, "k": [0.5]}, {"point_group": "A1"}]),
          tk.make("thermodynamics", temperatures=[0.1, 0.5, 2], observables=("energy", "entropy", "susceptibility")),
          tk.make("dynamics", wavevectors=[[0.0], [0.5]], frequencies=[0, 0.5, 1.0], temperature=0.2,
                  components=["zz", "+-"], broadening=0.05),
          tk.make("quench", times=[0, 0.1, 0.2], initial={"kind": "ground_state", "model": "pre.json"}, A="Sx",
                  B="Sz", site=3),
          tk.make("quench", times=[0, 1], initial={"kind": "product", "state": [0.5, -0.5]}),
          tk.make("classical_order", quantities=["ground_states", "ordering_temperature"], temperatures=[0.1, 1],
                  spin_length="quantum")]
    for t in ts:
        assert tk.from_dict(json.loads(json.dumps(t.to_dict()))) == t


def test_refusals_name_the_field():
    bad = [("thermodynamics", {"temperatures": []}, "temperatures"),
           ("thermodynamics", {"temperatures": [1, 0.5]}, "ascending"),
           ("thermodynamics", {"temperatures": [-1]}, "> 0"),
           ("thermodynamics", {"temperatures": [float("nan")]}, "finite"),
           ("thermodynamics", {"temperatures": [1], "observables": ["pressure"]}, "observables"),
           ("ground_state", {"observables": ["structure_factor"]}, "wavevectors"),
           ("ground_state", {"sector": {"Q": 1}}, "unknown keys"),
           ("ground_state", {"sector": {"Sz": 0.3}}, "half-integer"),
           ("spectrum", {"levels": 0}, "levels"),
           ("spectrum", {"levels": True}, "integer"),
           ("dynamics", {"wavevectors": [[0.0]], "frequencies": []}, "frequencies"),
           ("dynamics", {"wavevectors": [[0.0], [0.0, 1.0]], "frequencies": [0]}, "one length"),
           ("dynamics", {"wavevectors": [[0.0]], "frequencies": [0], "temperature": -1}, "temperature"),
           ("dynamics", {"wavevectors": [[0.0]], "frequencies": [0], "components": ["zx"]}, "components"),
           ("quench", {"times": [0, 1], "initial": {"kind": "random"}}, "initial"),
           ("quench", {"times": [0, 1], "initial": {"kind": "product", "state": "spiral"}}, "initial.state"),
           ("quench", {"times": [0, 1], "A": "Sq"}, "A"),
           ("classical_order", {"quantities": ["ordering_temperature"]}, "temperatures"),
           ("classical_order", {"spin_length": "big"}, "spin_length"),
           ("thermodynamics", {"temperatures": [1], "cluster": "4x4"}, "cluster")]
    for name, params, words in bad:
        with raises(tk.TaskError, match=words):
            tk.make(name, **params)


def test_unknown_task_and_parameter():
    with raises(tk.TaskError, match="unknown task"):
        tk.make("ground_states")
    with raises(tk.TaskError, match="unknown parameters"):
        tk.make("thermodynamics", temperatures=[1], temps=[2])
    with raises(tk.TaskError, match="task"):
        tk.from_dict({"name": "spectrum"})
