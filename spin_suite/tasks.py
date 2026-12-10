"""The request language: six tasks, each a small typed record that says what to compute, not how.

    from spin_suite import tasks
    t = tasks.make("thermodynamics", temperatures=[0.25, 0.5, 1.0])
    t.to_dict()      # {"task": "thermodynamics", "params": {...}}  (JSON-serialisable)
    tasks.from_dict(t.to_dict()) == t

Units and conventions (the same for every method; they follow ``spin_model``'s, docs/tasks.md):
- energies, temperatures (k_B = 1) and frequencies (hbar = 1) are in the model file's energy unit;
- times are in hbar / (energy unit);
- wavevectors are in reduced coordinates: q = sum_i q_i b_i, with b_i the reciprocal vectors of the lattice's
  primitive vectors (b_i . a_j = 2 pi delta_ij); a model without a lattice takes the site positions it gives;
- spin operators are spin operators (not Pauli matrices): S^z has eigenvalues -S .. S.

Every task may carry ``cluster``: a spin_model cluster that replaces the cluster of a lattice-form model file (for
example ``{"L": [8, 4], "bc": ["infinite", "periodic"]}``). ``None`` keeps the file's own cluster.

Each record is validated on construction (``TaskError``, a ValueError, names the field at fault).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar

TASK_NAMES = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
SECTOR_KEYS = ("Sz", "S", "k", "point_group")
COMPONENTS = ("zz", "xx", "yy", "+-", "-+", "total")
OPERATORS = ("Sx", "Sy", "Sz", "Sp", "Sm")


class TaskError(ValueError):
    """A task's parameters are malformed; the message names the field."""


# ---- validation helpers -----------------------------------------------------------------------------------------------
def _num(x, what, *, positive=False, nonneg=False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TaskError(f"{what}: a number, not {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise TaskError(f"{what}: finite, not {x!r}")
    if positive and not v > 0:
        raise TaskError(f"{what}: > 0, not {x!r}")
    if nonneg and v < 0:
        raise TaskError(f"{what}: >= 0, not {x!r}")
    return v


def _int(x, what, *, minimum=None) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TaskError(f"{what}: an integer, not {x!r}")
    if minimum is not None and x < minimum:
        raise TaskError(f"{what}: >= {minimum}, not {x!r}")
    return int(x)


def _numbers(xs, what, *, positive=False, nonneg=False, nonempty=True, ascending=False) -> tuple:
    if isinstance(xs, (str, bytes, dict)) or not hasattr(xs, "__iter__"):
        raise TaskError(f"{what}: a list of numbers, not {xs!r}")
    out = tuple(_num(x, f"{what}[{i}]", positive=positive, nonneg=nonneg) for i, x in enumerate(xs))
    if nonempty and not out:
        raise TaskError(f"{what}: at least one value")
    if ascending and any(b <= a for a, b in zip(out, out[1:])):
        raise TaskError(f"{what}: strictly ascending")
    return out


def _vectors(qs, what) -> tuple:
    if isinstance(qs, (str, bytes, dict)) or not hasattr(qs, "__iter__"):
        raise TaskError(f"{what}: a list of vectors, not {qs!r}")
    out = tuple(_numbers(q, f"{what}[{i}]") for i, q in enumerate(qs))
    if not out:
        raise TaskError(f"{what}: at least one vector")
    if len({len(q) for q in out}) != 1 or len(out[0]) > 3:
        raise TaskError(f"{what}: vectors of one length, 1 to 3 components")
    return out


def _choices(xs, what, allowed) -> tuple:
    if isinstance(xs, str):
        xs = (xs,)
    xs = tuple(xs)
    bad = [x for x in xs if x not in allowed]
    if bad or not xs:
        raise TaskError(f"{what}: from {list(allowed)}, not {list(xs)!r}")
    if len(set(xs)) != len(xs):
        raise TaskError(f"{what}: no repeats ({list(xs)})")
    return xs


def _sector(s, what) -> dict:
    if not isinstance(s, dict) or not s:
        raise TaskError(f"{what}: a non-empty object with keys from {list(SECTOR_KEYS)}, not {s!r}")
    bad = [k for k in s if k not in SECTOR_KEYS]
    if bad:
        raise TaskError(f"{what}: unknown keys {bad} (have {list(SECTOR_KEYS)})")
    out = {}
    for k, v in s.items():
        if k in ("Sz", "S"):
            v = _num(v, f"{what}.{k}", nonneg=(k == "S"))
            if abs(2 * v - round(2 * v)) > 1e-12:
                raise TaskError(f"{what}.{k}: an integer or half-integer, not {v}")
            out[k] = v
        elif k == "k":
            out[k] = list(_numbers(v, f"{what}.k"))
        else:
            if not isinstance(v, str) or not v:
                raise TaskError(f"{what}.point_group: an irrep label (string), not {v!r}")
            out[k] = v
    return out


def _cluster(c, what="cluster"):
    if c is None:
        return None
    if not isinstance(c, dict) or not c:
        raise TaskError(f"{what}: a spin_model cluster object or null, not {c!r}")
    return c


# ---- the tasks ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Task:
    """Base of the six tasks. ``name`` is the task's name in ``TASK_NAMES`` and in every support/1 answer."""
    name: ClassVar[str] = ""
    cluster: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "cluster", _cluster(self.cluster))
        self._validate()

    def _validate(self):  # pragma: no cover - overridden
        pass

    def params(self) -> dict:
        d = asdict(self)
        return {k: (_plain(v)) for k, v in d.items()}

    def to_dict(self) -> dict:
        return {"task": self.name, "params": self.params()}


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


GS_OBSERVABLES = ("energy", "gap", "correlations", "structure_factor", "order_parameters")


@dataclass(frozen=True)
class GroundState(Task):
    """Ground-state energy per site, the gap, spin correlations <S_i . S_j>, the equal-time structure factor S(q) at
    ``wavevectors``, order parameters. ``sector``: the symmetry sector to search (e.g. {"Sz": 0}); None = the global
    ground state."""
    name: ClassVar[str] = "ground_state"
    observables: tuple = ("energy",)
    wavevectors: tuple | None = None
    sector: dict | None = None

    def _validate(self):
        object.__setattr__(self, "observables", _choices(self.observables, "observables", GS_OBSERVABLES))
        if self.wavevectors is not None:
            object.__setattr__(self, "wavevectors", _vectors(self.wavevectors, "wavevectors"))
        elif "structure_factor" in self.observables:
            raise TaskError("wavevectors: needed for the structure_factor observable")
        if self.sector is not None:
            object.__setattr__(self, "sector", _sector(self.sector, "sector"))


@dataclass(frozen=True)
class Spectrum(Task):
    """The ``levels`` lowest energies in each symmetry sector of ``sectors`` (e.g. [{"Sz": 0}, {"Sz": 1}]); None = the
    lowest ``levels`` of the whole spectrum."""
    name: ClassVar[str] = "spectrum"
    levels: int = 1
    sectors: tuple | None = None

    def _validate(self):
        object.__setattr__(self, "levels", _int(self.levels, "levels", minimum=1))
        if self.sectors is not None:
            if isinstance(self.sectors, dict) or not self.sectors:
                raise TaskError("sectors: a non-empty list of sector objects")
            object.__setattr__(self, "sectors", tuple(_sector(s, f"sectors[{i}]") for i, s in enumerate(self.sectors)))


TH_OBSERVABLES = ("energy", "heat_capacity", "entropy", "susceptibility", "magnetization")


@dataclass(frozen=True)
class Thermodynamics(Task):
    """Energy, heat capacity, entropy, susceptibility, magnetization per site at each temperature of
    ``temperatures`` (> 0, ascending)."""
    name: ClassVar[str] = "thermodynamics"
    temperatures: tuple = ()
    observables: tuple = ("energy", "heat_capacity")

    def _validate(self):
        object.__setattr__(self, "temperatures", _numbers(self.temperatures, "temperatures", positive=True,
                                                          ascending=True))
        object.__setattr__(self, "observables", _choices(self.observables, "observables", TH_OBSERVABLES))


@dataclass(frozen=True)
class Dynamics(Task):
    """The dynamical structure factor S^{ab}(q, omega) at the ``wavevectors`` and ``frequencies`` (energy unit),
    at ``temperature`` (0 = ground state); ``components`` from zz, xx, yy, +-, -+, total (sum over a = b);
    ``broadening``: the half-width of the Lorentzian each method reports with (None = the method's choice, recorded)."""
    name: ClassVar[str] = "dynamics"
    wavevectors: tuple = ()
    frequencies: tuple = ()
    temperature: float = 0.0
    components: tuple = ("zz",)
    broadening: float | None = None

    def _validate(self):
        object.__setattr__(self, "wavevectors", _vectors(self.wavevectors, "wavevectors"))
        object.__setattr__(self, "frequencies", _numbers(self.frequencies, "frequencies", ascending=True))
        object.__setattr__(self, "temperature", _num(self.temperature, "temperature", nonneg=True))
        object.__setattr__(self, "components", _choices(self.components, "components", COMPONENTS))
        if self.broadening is not None:
            object.__setattr__(self, "broadening", _num(self.broadening, "broadening", positive=True))


@dataclass(frozen=True)
class Quench(Task):
    """The two-time correlator <A_i(t) B_j(0)> at the ``times`` (>= 0, ascending), all sites i, after a sudden change
    of the Hamiltonian: the state at t = 0 is ``initial``, then it evolves under the model of this request.
    ``initial``: {"kind": "ground_state", "model": <path of the pre-quench spin_model file>}, or
    {"kind": "product", "state": "up" | "neel" | [S^z per site]}; "neel" is S^z_i = +S_i on even sites i and -S_i on
    odd ones (the site order of spin_model's expanded model), "up" is S^z_i = +S_i everywhere. ``site``: j, the site
    B acts on (None = every j)."""
    name: ClassVar[str] = "quench"
    times: tuple = ()
    initial: dict = field(default_factory=lambda: {"kind": "product", "state": "neel"})
    A: str = "Sz"
    B: str = "Sz"
    site: int | None = None

    def _validate(self):
        object.__setattr__(self, "times", _numbers(self.times, "times", nonneg=True, ascending=True))
        ini = self.initial
        if not isinstance(ini, dict) or ini.get("kind") not in ("ground_state", "product"):
            raise TaskError(f"initial: {{'kind': 'ground_state' | 'product', ...}}, not {ini!r}")
        if ini["kind"] == "ground_state":
            if set(ini) != {"kind", "model"} or not isinstance(ini["model"], str) or not ini["model"]:
                raise TaskError("initial: a ground_state start names the pre-quench model file: {'kind', 'model'}")
        else:
            st = ini.get("state")
            if set(ini) != {"kind", "state"}:
                raise TaskError("initial: a product start has exactly {'kind', 'state'}")
            if isinstance(st, str):
                if st not in ("up", "neel"):
                    raise TaskError(f"initial.state: 'up', 'neel' or a list of S^z values, not {st!r}")
            else:
                _numbers(st, "initial.state")
                object.__setattr__(self, "initial", {"kind": "product", "state": list(st)})
        for k in ("A", "B"):
            if getattr(self, k) not in OPERATORS:
                raise TaskError(f"{k}: from {list(OPERATORS)}, not {getattr(self, k)!r}")
        if self.site is not None:
            object.__setattr__(self, "site", _int(self.site, "site", minimum=0))


CO_QUANTITIES = ("ground_states", "ordering_temperature", "barriers")


@dataclass(frozen=True)
class ClassicalOrder(Task):
    """The classical limit (each spin a vector of fixed length): classical ground states, the ordering temperature
    from a scan over ``temperatures``, energy barriers between ground states. ``spin_length``: "S" (|S| = S) or
    "quantum" (|S| = sqrt(S(S+1)))."""
    name: ClassVar[str] = "classical_order"
    quantities: tuple = ("ground_states",)
    temperatures: tuple | None = None
    spin_length: str = "S"

    def _validate(self):
        object.__setattr__(self, "quantities", _choices(self.quantities, "quantities", CO_QUANTITIES))
        if self.temperatures is not None:
            object.__setattr__(self, "temperatures", _numbers(self.temperatures, "temperatures", positive=True,
                                                              ascending=True))
        elif "ordering_temperature" in self.quantities:
            raise TaskError("temperatures: needed for the ordering_temperature quantity")
        if self.spin_length not in ("S", "quantum"):
            raise TaskError(f"spin_length: 'S' or 'quantum', not {self.spin_length!r}")


CLASSES = {c.name: c for c in (GroundState, Spectrum, Thermodynamics, Dynamics, Quench, ClassicalOrder)}
assert tuple(CLASSES) == TASK_NAMES


def make(name: str, **params) -> Task:
    """The task ``name`` with ``params`` (TaskError for an unknown name or parameter)."""
    if name not in CLASSES:
        raise TaskError(f"unknown task {name!r}; the tasks are {list(TASK_NAMES)}")
    cls = CLASSES[name]
    known = {f.name for f in fields(cls)}
    bad = sorted(set(params) - known)
    if bad:
        raise TaskError(f"{name}: unknown parameters {bad} (have {sorted(known)})")
    return cls(**params)


def from_dict(d: Any) -> Task:
    """A task from its ``to_dict()`` form: {"task": name, "params": {...}} (params may be omitted)."""
    if not isinstance(d, dict) or "task" not in d or set(d) - {"task", "params"}:
        raise TaskError(f"a task is {{'task': name, 'params': {{...}}}}, not {d!r}")
    params = d.get("params") or {}
    if not isinstance(params, dict):
        raise TaskError("params: an object")
    return make(d["task"], **params)


def default(name: str) -> Task:
    """A task with placeholder parameters, enough for the planner (which asks only whether a code can do the task):
    one temperature, the zero wavevector, a frequency grid, a time grid."""
    stub = {"thermodynamics": {"temperatures": [1.0]},
            "dynamics": {"wavevectors": [[0.0]], "frequencies": [0.0, 1.0]},
            "quench": {"times": [0.0, 1.0]}}
    return make(name, **stub.get(name, {}))
