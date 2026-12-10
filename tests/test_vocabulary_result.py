"""The vocabulary (spin_suite.observables) and the result format (spin_suite.result): every definition consistent,
docs/observables.md carries the same table, the reader refuses what the vocabulary does not allow, and a result
survives the JSON form and, where h5py is importable, the HDF5 file unchanged."""
import tempfile
from pathlib import Path

import numpy as np

from _util import raises
from spin_suite import observables as ob
from spin_suite import result as R
from spin_suite import tasks

MODEL = {"hash": "ab" * 32, "spin_model_version": "1.0.0", "spin_model_commit": "31e2ddd", "name": "m", "N": 4,
         "S": [0.5] * 4, "cluster": None, "file": "m.json"}
RUN = {"method": "DMRG", "code": "dmrg_suite", "code_version": "1.0.0", "code_commit": "bd7e89b", "environment": {}}
SUITE = {"version": "0", "commit": "x"}


def test_vocabulary_is_consistent():
    for d in ob.DEFINITIONS:
        assert d.units in ob.UNITS, d.name
        assert all(a in ob.AXES for a in d.axes), d.name
        assert all(t in tasks.TASK_NAMES for t in d.tasks), d.name
        assert all(e in ob.ESTIMATORS for e in d.estimators), d.name
        assert all(c in ob.COMPONENTS for c in d.components), d.name
        assert d.classical == d.name.startswith(("classical_", "ordering_", "energy_barrier")), d.name
    for need in ("energy_per_site", "gap", "sector_gap", "level_energies", "spin_correlation", "structure_factor",
                 "magnetization", "heat_capacity", "entropy", "free_energy", "susceptibility",
                 "dynamical_structure_factor", "two_time_correlator", "classical_energy_per_site",
                 "ordering_temperature"):
        assert need in ob.BY_NAME


def test_docs_carry_the_table():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "observables.md").read_text()
    assert ob.markdown_table() in doc


def test_check_names_violations():
    assert ob.check("energy_per_site", axes=("T",), estimator={"kind": "exact"}) == []
    assert ob.check("nope")
    assert ob.check("energy_per_site", axes=("q",))
    assert ob.check("spin_correlation", axes=("i", "j"), component=None)
    assert ob.check("heat_capacity", axes=("T",), component="zz")
    assert ob.check("heat_capacity", axes=("T",), estimator={"kind": "variational_upper_bound"})
    assert ob.check_estimator({"kind": "extrapolated"})
    assert ob.check_estimator({"kind": "truncated", "control": {}})
    assert ob.check_estimator({"kind": "truncated", "control": {"chi": 64}}) == []


def point():
    T = np.array([0.5, 1.0])
    return R.Point(task=tasks.make("thermodynamics", temperatures=list(T)).to_dict(), engine="tenpy/purification",
                   observables=[R.Observable("energy_per_site", [-0.3, -0.1], {"kind": "statistical"},
                                             axes={"T": T}, error=[1e-3, 2e-3], samples=np.ones((3, 2))),
                                R.Observable("magnetization", [0.0, 0.0], {"kind": "exact"}, axes={"T": T},
                                             component="z")],
                   validation=R.validated("test"), parameters={"chi": 64}, convergence={"x": [1, 2]})


def quench_point():
    t = np.array([0.0, 0.5])
    C = np.ones((2, 4, 1)) * (0.25 + 0.1j)
    return R.Point(task=tasks.make("quench", times=list(t), site=0).to_dict(),
                   observables=[R.Observable("two_time_correlator", C, {"kind": "exact"},
                                             axes={"t": t, "i": np.arange(4), "j": np.array([0])})],
                   validation=R.unvalidated("test"))


def test_json_round_trip_and_refusals():
    res = R.Result(model=MODEL, run=RUN, suite=SUITE, points=[point(), quench_point()], positions=np.zeros((4, 3)))
    assert res.problems() == []
    d = res.to_dict()
    back = R.Result.from_dict(d)
    assert back.to_dict() == d
    bad = res.to_dict()
    bad["points"][0]["observables"][0]["name"] = "energy"
    assert any("unknown observable" in p for p in R.problems(bad))
    bad = res.to_dict()
    bad["points"][0]["validation"] = {"status": "validated"}
    assert R.problems(bad)
    bad = res.to_dict()
    bad["points"][0]["observables"][0]["value"] = [1.0, 2.0, 3.0]
    assert any("shape" in p for p in R.problems(bad))
    bad = res.to_dict()
    bad["points"][1]["observables"][0]["name"] = "heat_capacity"
    assert R.problems(bad)
    with raises(R.ResultError):
        R.Result(model=MODEL, run=RUN, suite=SUITE, points=[R.Point(task={"task": "ground_state"},
                 observables=[R.Observable("heat_capacity", 1.0, {"kind": "exact"})],
                 validation=R.validated("x"))]).check()


def test_file_round_trip():
    res = R.Result(model=MODEL, run=RUN, suite=SUITE, points=[point(), quench_point()], positions=np.zeros((4, 3)))
    with tempfile.TemporaryDirectory() as d:
        res.write(Path(d) / "r.json")
        assert R.read(Path(d) / "r.json").to_dict() == res.to_dict()
        try:
            import h5py  # noqa: F401
        except ImportError:
            return
        res.write(Path(d) / "r.h5")
        back = R.read(Path(d) / "r.h5")
        a, b = back.to_dict(), res.to_dict()
        assert a["points"] == b["points"] and a["model"] == b["model"] and a["run"] == b["run"]
        assert a["positions"] == b["positions"]
