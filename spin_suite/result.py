"""``suite.result/1``: one file per run (one code on one model), many points per file (docs/result-1.md).

    from spin_suite import result as R
    res = R.Result(model=R.model_record(ref), run={"method": "DMRG", "code": "dmrg_suite", ...})
    res.points.append(R.Point(task=task.to_dict(), engine="tenpy/U1", parameters={...},
                              observables=[R.Observable("energy_per_site", value=-0.4438, estimator=
                                           {"kind": "variational_upper_bound", "control": {"chi": 64}})],
                              validation=R.validated("energy change < 1e-12 between the last two bond dimensions")))
    res.write("run.h5")           # HDF5 (h5py); a ".json" path writes the JSON form
    R.read("run.h5")              # -> Result, checked against the schema and the vocabulary

The JSON form (``Result.to_dict()``) is the transport between a code's environment and the suite (an adapter's
runner never needs h5py); its schema is ``schemas/suite-result-1.json``. The HDF5 file holds the same content:
root attributes ``schema``, ``created``, ``suite``, ``model``, ``run`` (JSON text); ``/model/positions`` (N x 3, if
known); one group ``/points/pNNNN`` per point (attributes ``label``, ``task``, ``engine``, ``approximation``,
``parameters``, ``convergence``, ``validation``, JSON text) with one subgroup ``oNNN`` per observable (attributes
``name``, ``units``, ``estimator``, ``component``, ``note``, ``axes``; datasets ``value``, ``error``, ``samples``,
and ``axis_<name>`` per axis).

A reader never repairs a file: a field missing, an observable outside the vocabulary (``spin_suite.observables``),
a shape that does not match the axes, or a validation status without its "how" or "why not" is refused
(``ResultError``, naming every violation).
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

from . import jsonschema_lite
from . import observables as obs

SCHEMA = "suite.result/1"


class ResultError(ValueError):
    """A suite.result/1 document is malformed; ``problems`` lists every violation."""

    def __init__(self, problems, where=""):
        self.problems = list(problems)
        w = f" ({where})" if where else ""
        super().__init__(f"malformed {SCHEMA}{w}: " + "; ".join(self.problems[:8]) +
                         (f"; and {len(self.problems) - 8} more" if len(self.problems) > 8 else ""))


@lru_cache(maxsize=1)
def schema() -> dict:
    s = json.loads(resources.files("spin_suite").joinpath("schemas", "suite-result-1.json").read_text())
    jsonschema_lite.check_schema(s)
    return s


# ---- arrays <-> JSON ------------------------------------------------------------------------------------------------
def to_json_array(a):
    """A number or nested list; complex arrays as {"re": ..., "im": ...}; None stays None."""
    if a is None:
        return None
    x = np.asarray(a)
    if np.iscomplexobj(x):
        return {"re": x.real.tolist(), "im": x.imag.tolist()}
    if x.dtype.kind in "OUS":
        raise ResultError([f"array of {x.dtype} is not numeric"])
    return x.astype(float).tolist()


def from_json_array(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return np.asarray(v["re"], dtype=float) + 1j * np.asarray(v["im"], dtype=float)
    return np.asarray(v, dtype=float)


def _jdump(x) -> str:
    return json.dumps(x, sort_keys=False, default=_json_default)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON-serialisable: {type(o).__name__}")


# ---- records ------------------------------------------------------------------------------------------------------
@dataclass
class Observable:
    """One quantity of the vocabulary. ``axes``: ordered {axis name: coordinates}; ``value`` (and ``error``,
    ``samples[k]``) have shape (len(axis) for each axis). ``estimator``: {"kind", "control"?}."""
    name: str
    value: object
    estimator: dict
    axes: dict = field(default_factory=dict)
    error: object = None
    samples: object = None
    component: str | None = None
    units: str | None = None          # filled from the vocabulary when None
    note: str = ""

    def __post_init__(self):
        self.value = np.asarray(self.value) if not np.isscalar(self.value) else np.asarray(self.value)
        if self.units is None and self.name in obs.BY_NAME:
            self.units = obs.BY_NAME[self.name].units
        self.axes = {k: np.asarray(v) for k, v in dict(self.axes).items()}
        if self.error is not None:
            self.error = np.asarray(self.error, dtype=float)
        if self.samples is not None:
            self.samples = np.asarray(self.samples)

    @property
    def key(self) -> str:
        return self.name if self.component is None else f"{self.name}[{self.component}]"

    def problems(self) -> list:
        out = obs.check(self.name, axes=tuple(self.axes), component=self.component, estimator=self.estimator,
                        units=self.units)
        shape = tuple(len(v) for v in self.axes.values())
        if self.value.shape != shape:
            out.append(f"{self.key}: value shape {self.value.shape} does not match axes {list(self.axes)} {shape}")
        if self.error is not None and self.error.shape != shape:
            out.append(f"{self.key}: error shape {self.error.shape} does not match {shape}")
        if self.samples is not None and self.samples.shape[1:] != shape:
            out.append(f"{self.key}: samples shape {self.samples.shape} is not (n,) + {shape}")
        if self.samples is not None and self.estimator.get("kind") != "statistical":
            out.append(f"{self.key}: samples belong to a statistical estimator only")
        d = obs.BY_NAME.get(self.name)
        if d is not None and not d.complex_valued and np.iscomplexobj(self.value):
            out.append(f"{self.key}: complex value for a real quantity")
        return out

    def to_dict(self) -> dict:
        return {"name": self.name, "component": self.component, "units": self.units, "estimator": self.estimator,
                "axes": [{"name": k, "values": to_json_array(v)} for k, v in self.axes.items()],
                "value": to_json_array(self.value), "error": to_json_array(self.error),
                "samples": to_json_array(self.samples), "note": self.note}

    @classmethod
    def from_dict(cls, d: dict) -> "Observable":
        return cls(name=d["name"], component=d.get("component"), units=d.get("units"), estimator=d["estimator"],
                   axes={a["name"]: from_json_array(a["values"]) for a in d.get("axes", [])},
                   value=from_json_array(d["value"]), error=from_json_array(d.get("error")),
                   samples=from_json_array(d.get("samples")), note=d.get("note", ""))


def validated(how: str) -> dict:
    """Validation status of a point that was checked: ``how`` names the check (an exact limit reproduced, a
    symmetry or sum rule, or convergence in the controlling parameter, with the numbers)."""
    return {"status": "validated", "how": str(how)}


def unvalidated(why_not: str) -> dict:
    return {"status": "unvalidated", "why_not": str(why_not)}


@dataclass
class Point:
    """One request answered: the task (``tasks.Task.to_dict()``), the engine and the code's own inputs
    (``parameters``), the observables, the convergence record, and the validation status."""
    task: dict
    observables: list
    validation: dict
    engine: str | None = None
    approximation: str | None = None
    parameters: dict = field(default_factory=dict)
    convergence: dict = field(default_factory=dict)
    label: str = ""

    def get(self, name: str, component: str | None = None) -> Observable:
        for o in self.observables:
            if o.name == name and o.component == component:
                return o
        raise KeyError(f"{name}" + (f"[{component}]" if component else ""))

    def to_dict(self) -> dict:
        return {"label": self.label, "task": self.task, "engine": self.engine, "approximation": self.approximation,
                "parameters": self.parameters, "convergence": self.convergence, "validation": self.validation,
                "observables": [o.to_dict() for o in self.observables]}

    @classmethod
    def from_dict(cls, d: dict) -> "Point":
        return cls(task=d["task"], engine=d.get("engine"), approximation=d.get("approximation"),
                   parameters=d.get("parameters", {}), convergence=d.get("convergence", {}),
                   validation=d["validation"], label=d.get("label", ""),
                   observables=[Observable.from_dict(o) for o in d["observables"]])


@dataclass
class Result:
    """One run: one code (``run``) on one model (``model``), any number of points."""
    model: dict
    run: dict
    points: list = field(default_factory=list)
    positions: object = None          # (N, 3) site positions (Cartesian, the lattice's units), if known
    suite: dict = field(default_factory=dict)
    created: str = ""

    def __post_init__(self):
        if not self.suite:
            from . import __version__, provenance
            self.suite = {"version": __version__, "commit": provenance.suite_commit()}
        if not self.created:
            self.created = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        if self.positions is not None:
            self.positions = np.asarray(self.positions, dtype=float)

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "created": self.created, "suite": self.suite, "model": self.model,
                "run": self.run, "positions": to_json_array(self.positions),
                "points": [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, d: dict, where: str = "") -> "Result":
        check_dict(d, where)
        return cls(model=d["model"], run=d["run"], suite=d["suite"], created=d["created"],
                   positions=from_json_array(d.get("positions")),
                   points=[Point.from_dict(p) for p in d["points"]])

    def problems(self) -> list:
        return problems(self.to_dict())

    def check(self) -> "Result":
        p = self.problems()
        if p:
            raise ResultError(p)
        return self

    def write(self, path) -> Path:
        """Write (checked) to ``path``: HDF5, or the JSON form if the name ends in .json."""
        self.check()
        p = Path(path)
        if p.suffix == ".json":
            p.write_text(json.dumps(self.to_dict(), default=_json_default))
        else:
            _write_h5(self, p)
        return p


# ---- checks -------------------------------------------------------------------------------------------------------
def problems(d) -> list:
    """Every violation of suite.result/1 by the JSON form ``d``: the schema, then the vocabulary and shapes."""
    if not isinstance(d, dict):
        return [f"$: an object, not {type(d).__name__}"]
    out = jsonschema_lite.validate(d, schema())
    if out:
        return out
    from .tasks import TaskError, from_dict as task_from_dict
    for i, p in enumerate(d["points"]):
        try:
            task_from_dict(p["task"])
        except TaskError as e:
            out.append(f"points[{i}].task: {e}")
        names = set()
        for o in p["observables"]:
            try:
                ob = Observable.from_dict(o)
            except (KeyError, ValueError, TypeError) as e:
                out.append(f"points[{i}].observables: {type(e).__name__}: {e}")
                continue
            out += [f"points[{i}]: {m}" for m in ob.problems()]
            if ob.key in names:
                out.append(f"points[{i}]: observable {ob.key} given twice")
            names.add(ob.key)
            dfn = obs.BY_NAME.get(ob.name)
            if dfn is not None and p["task"].get("task") not in dfn.tasks:
                out.append(f"points[{i}]: {ob.name} is not a result of task {p['task'].get('task')!r} "
                           f"(it belongs to {list(dfn.tasks)})")
    n = d["model"].get("N")
    pos = d.get("positions")
    if pos is not None and np.asarray(pos).shape != (n, 3):
        out.append(f"positions: shape (N, 3) = ({n}, 3) expected, got {np.asarray(pos).shape}")
    return out


def check_dict(d, where: str = "") -> dict:
    p = problems(d)
    if p:
        raise ResultError(p, where)
    return d


# ---- HDF5 ---------------------------------------------------------------------------------------------------------
def _h5py():
    try:
        import h5py
    except ImportError:
        raise ResultError(["h5py is not importable: HDF5 result files need it (write a .json path instead, or load "
                           "an environment with h5py)"]) from None
    return h5py


def _write_h5(res: Result, path: Path):
    h5py = _h5py()
    tmp = path.with_name(path.name + ".part")
    with h5py.File(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["created"] = res.created
        for k in ("suite", "model", "run"):
            f.attrs[k] = _jdump(getattr(res, k))
        if res.positions is not None:
            f.create_dataset("model/positions", data=res.positions)
        pts = f.create_group("points")
        for i, p in enumerate(res.points):
            g = pts.create_group(f"p{i:04d}")
            g.attrs["label"] = p.label
            g.attrs["engine"] = p.engine if p.engine is not None else ""
            g.attrs["approximation"] = p.approximation if p.approximation is not None else ""
            for k in ("task", "parameters", "convergence", "validation"):
                g.attrs[k] = _jdump(getattr(p, k))
            for j, o in enumerate(p.observables):
                h = g.create_group(f"o{j:03d}")
                h.attrs["name"] = o.name
                h.attrs["units"] = o.units or ""
                h.attrs["component"] = o.component if o.component is not None else ""
                h.attrs["note"] = o.note
                h.attrs["estimator"] = _jdump(o.estimator)
                h.attrs["axes"] = _jdump(list(o.axes))
                h.create_dataset("value", data=o.value)
                if o.error is not None:
                    h.create_dataset("error", data=o.error)
                if o.samples is not None:
                    h.create_dataset("samples", data=o.samples)
                for k, v in o.axes.items():
                    h.create_dataset(f"axis_{k}", data=v)
    tmp.replace(path)


def _read_h5(path: Path) -> dict:
    h5py = _h5py()

    def s(x):
        return x.decode() if isinstance(x, bytes) else str(x)

    with h5py.File(path, "r") as f:
        d = {"schema": s(f.attrs["schema"]), "created": s(f.attrs["created"]),
             **{k: json.loads(s(f.attrs[k])) for k in ("suite", "model", "run")},
             "positions": to_json_array(f["model/positions"][()]) if "model/positions" in f else None,
             "points": []}
        for pk in sorted(f["points"]):
            g = f["points"][pk]
            p = {"label": s(g.attrs["label"]), "engine": s(g.attrs["engine"]) or None,
                 "approximation": s(g.attrs["approximation"]) or None,
                 **{k: json.loads(s(g.attrs[k])) for k in ("task", "parameters", "convergence", "validation")},
                 "observables": []}
            for ok in sorted(g):
                h = g[ok]
                axes = json.loads(s(h.attrs["axes"]))
                p["observables"].append({
                    "name": s(h.attrs["name"]), "units": s(h.attrs["units"]) or None,
                    "component": s(h.attrs["component"]) or None, "note": s(h.attrs["note"]),
                    "estimator": json.loads(s(h.attrs["estimator"])),
                    "axes": [{"name": a, "values": to_json_array(h[f"axis_{a}"][()])} for a in axes],
                    "value": to_json_array(h["value"][()]),
                    "error": to_json_array(h["error"][()]) if "error" in h else None,
                    "samples": to_json_array(h["samples"][()]) if "samples" in h else None})
            d["points"].append(p)
    return d


def read(path) -> Result:
    """A checked Result from an HDF5 file or its JSON form (.json)."""
    p = Path(path)
    d = json.loads(p.read_text()) if p.suffix == ".json" else _read_h5(p)
    return Result.from_dict(d, where=str(p))


# ---- helpers for adapters ---------------------------------------------------------------------------------------------
def model_record(ref, file_name: str | None = None) -> dict:
    """The ``model`` block from a ``spin_suite.model.ModelRef``: hash, spin_model version and commit, name, N, S,
    the cluster used (None = the file's own), the file name."""
    from .model import provenance
    m = ref.model
    return {"hash": m.hash, **provenance(), "name": m.name, "N": int(m.N), "S": [t / 2 for t in m.twoS],
            "cluster": ref.cluster, "file": file_name or Path(ref.path).name}


def positions_of(model):
    """(N, 3) Cartesian site positions from spin_model's geometry record (lattice form), else None."""
    pos = (model.geometry or {}).get("positions")
    if not pos:
        return None
    a = np.zeros((len(pos), 3))
    for i, r in enumerate(pos):
        a[i, :len(r)] = r
    return a
