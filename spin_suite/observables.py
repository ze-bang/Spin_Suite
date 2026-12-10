"""The shared vocabulary of results: one name, one equation, one unit and one normalisation per quantity
(docs/observables.md). Every result file (``suite.result/1``) names its observables from this table, and the
comparison lines up only quantities with the same name.

    from spin_suite import observables as obs
    d = obs.get("heat_capacity")
    d.equation, d.units, d.axes, d.tasks
    obs.check_estimator({"kind": "truncated", "control": {"order": 6}})

Conventions (the same as ``spin_model`` and docs/tasks.md):
- spin operators, not Pauli matrices: S^z has eigenvalues -S .. S; S^+- = S^x +- i S^y;
- each S^a_i is the operator of the model file at site i, in that site's own frame (the frame the file's terms use);
- k_B = 1 and hbar = 1: temperatures, frequencies and energies are in the model file's energy unit ("E"); times in
  1/E;
- N is the number of sites of the cluster the run used; "per site" divides by N;
- wavevectors are in reduced coordinates, q = sum_k q_k b_k with b_k . a_l = 2 pi delta_kl, so that
  q . r_i = 2 pi sum_k q_k x_ik with x_i the fractional coordinates of site i (positions from spin_model's geometry);
- a quantity of the classical limit (each spin a vector of fixed length l = S or sqrt(S(S+1))) has its own name,
  prefixed ``classical_``, so that it is never compared with a quantum one.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---- estimator kinds ------------------------------------------------------------------------------------------------
ESTIMATORS = {
    "exact": "exact to rounding (no statistical or truncation error); ``error`` absent or a rounding bound",
    "variational_upper_bound": "a variational energy: an upper bound on the exact value (e.g. DMRG at finite bond "
                               "dimension, fixed-node GFMC)",
    "statistical": "a Monte Carlo mean; ``error`` is one standard error (from binning or seeds, said in "
                   "``control.error_from``); ``samples`` may hold the bin means for a joint (Hotelling T^2) test",
    "extrapolated": "extrapolated in the variable named by ``control.variable`` (bond dimension, discarded weight, "
                    "cluster size, time step, expansion order); ``error`` is the extrapolation's uncertainty",
    "truncated": "the value at a finite setting of the controlling parameter(s) named in ``control`` (e.g. "
                 "{\"order\": 6} for NLCE, {\"chi\": 256, \"dt\": 0.05} for time evolution); ``error``, if "
                 "given, is the change from the previous setting",
}

# ---- axes -------------------------------------------------------------------------------------------------------
AXES = {
    "T": "temperature (E, k_B = 1)",
    "q": "wavevector, reduced coordinates (one row per wavevector)",
    "omega": "frequency (E, hbar = 1)",
    "t": "time (1/E)",
    "i": "site index i (0 .. N-1)",
    "j": "site index j (0 .. N-1)",
    "site": "site index (0 .. N-1)",
    "level": "level index within a sector (0 = lowest)",
    "sector": "symmetry sector, a JSON object such as {\"Sz\": 0}",
    "config": "configuration index",
    "xyz": "the three components of a classical spin direction, in the site's own frame",
}

COMPONENTS = ("zz", "xx", "yy", "+-", "-+", "total", "x", "y", "z")
UNITS = {
    "E": "the model file's energy unit",
    "1/E": "inverse energy unit",
    "1": "dimensionless (spin units, hbar = 1, or k_B = 1 for heat capacity and entropy)",
}


@dataclass(frozen=True)
class Definition:
    name: str
    symbol: str
    meaning: str
    equation: str
    units: str                  # key of UNITS
    axes: tuple                 # the axes this quantity may carry, in this order (a result uses a subsequence)
    tasks: tuple                # the tasks that report it
    estimators: tuple           # the estimator kinds a code may give for it
    components: tuple = ()      # allowed ``component`` values (empty: none)
    complex_valued: bool = False
    classical: bool = False


_ALL = ("exact", "variational_upper_bound", "statistical", "extrapolated", "truncated")
_NONVAR = ("exact", "statistical", "extrapolated", "truncated")
_SPIN2 = ("zz", "xx", "yy", "+-", "-+", "total")

DEFINITIONS = [
    # ---- ground state and spectrum ----
    Definition("energy_per_site", "e", "energy per site in the task's state: the ground state (ground_state), or the "
               "Gibbs state at temperature T (thermodynamics)",
               "e = <H> / N; ground state: e_0 = E_0 / N with E_0 the lowest eigenvalue of H (the file's constant "
               "included); at temperature T: e(T) = Tr[H exp(-H/T)] / (N Z), Z = Tr exp(-H/T)",
               "E", ("T",), ("ground_state", "thermodynamics"), _ALL),
    Definition("gap", "Delta", "the lowest excitation energy above the ground state, in the whole space or within "
               "the ground_state task's sector",
               "Delta = E_1 - E_0 (total energies, not per site; E_1 the second-lowest eigenvalue, degeneracy "
               "counted, so Delta = 0 for a degenerate ground state)",
               "E", (), ("ground_state",), _ALL),
    Definition("level_energies", "E_n(sigma)", "the lowest levels of each symmetry sector sigma (total energies)",
               "E_n(sigma) = n-th lowest eigenvalue of H restricted to sector sigma (n = 0, 1, ...), degeneracy "
               "counted; total energy, not per site",
               "E", ("sector", "level"), ("spectrum",), _ALL),
    Definition("sector_gap", "Delta(sigma)", "the gap of sector sigma above the global ground state",
               "Delta(sigma) = E_0(sigma) - E_0 (total energies); E_0 the lowest eigenvalue over all sectors "
               "the run searched",
               "E", ("sector",), ("spectrum", "ground_state"), _ALL),
    Definition("spin_correlation", "C^{ab}_{ij}", "equal-time spin correlation between sites i and j",
               "C^{ab}_{ij} = <S^a_i S^b_j> (component ab: zz, xx, yy, +-, -+); total: <S_i . S_j> = sum_a "
               "<S^a_i S^a_j>; no subtraction of <S_i><S_j>; i = j included (<S_i . S_i> = S(S+1))",
               "1", ("T", "i", "j"), ("ground_state", "thermodynamics"), _NONVAR, components=_SPIN2),
    Definition("structure_factor", "S^{ab}(q)", "equal-time structure factor",
               "S^{ab}(q) = (1/N) sum_{ij} exp(i q.(r_i - r_j)) <S^a_i S^b_j> (component as for "
               "spin_correlation; no subtraction of the disconnected part; i = j included)",
               "1", ("T", "q"), ("ground_state", "thermodynamics"), _NONVAR, components=_SPIN2),
    Definition("magnetization", "m^a", "magnetization per site along a (component x, y or z of each site's frame)",
               "m^a = (1/N) sum_i <S^a_i> (ground state, or Gibbs state at T)",
               "1", ("T",), ("ground_state", "thermodynamics"), _NONVAR, components=("x", "y", "z")),
    Definition("local_magnetization", "<S^a_i>", "expectation value of one site's spin component",
               "<S^a_i> (ground state, or Gibbs state at T)",
               "1", ("T", "site"), ("ground_state", "thermodynamics"), _NONVAR, components=("x", "y", "z")),
    # ---- thermodynamics ----
    Definition("heat_capacity", "c", "heat capacity per site",
               "c(T) = (<H^2> - <H>^2) / (N T^2) = (1/N) d<H>/dT (k_B = 1)",
               "1", ("T",), ("thermodynamics",), _NONVAR),
    Definition("entropy", "s", "entropy per site",
               "s(T) = (ln Z + <H>/T) / N (k_B = 1); s -> sum_i ln(2 S_i + 1) / N as T -> infinity",
               "1", ("T",), ("thermodynamics",), _NONVAR),
    Definition("free_energy", "f", "free energy per site",
               "f(T) = -T ln Z / N, Z = Tr exp(-H/T)",
               "E", ("T",), ("thermodynamics",), _NONVAR),
    Definition("susceptibility", "chi^{zz}", "uniform static (isothermal, Kubo) susceptibility per site along z",
               "chi(T) = (1/N) d<M^z>/dh at h = 0 for H - h M^z, M^z = sum_i S^z_i; = (1/N)[int_0^{1/T} dtau "
               "<M^z(tau) M^z> - <M^z>^2 / T]; = (<(M^z)^2> - <M^z>^2) / (N T) when [M^z, H] = 0",
               "1/E", ("T",), ("thermodynamics",), _NONVAR),
    # ---- dynamics ----
    Definition("dynamical_structure_factor", "S^{ab}(q, omega)", "dynamical structure factor",
               "S^{ab}(q, w) = (1/(2 pi N)) sum_{ij} exp(i q.(r_i - r_j)) int dt exp(i w t) <S^a_i(t) S^b_j(0)>_T, "
               "S^a_i(t) = exp(iHt) S^a_i exp(-iHt); then convolved with the broadening kernel named in "
               "``control.kernel`` (default a Lorentzian of half-width ``control.eta``: (eta/pi)/(w^2 + eta^2)). "
               "Sum rule: int dw S^{ab}(q, w) = S^{ab}(q). At T = 0: S^{aa}(q, w) = sum_n |<n|S^a_q|0>|^2 "
               "delta(w - E_n + E_0), S^a_q = N^{-1/2} sum_j exp(-i q.r_j) S^a_j",
               "1/E", ("q", "omega"), ("dynamics",), _NONVAR, components=_SPIN2),
    # ---- quench ----
    Definition("two_time_correlator", "C^{AB}_{ij}(t)", "two-time correlator after a sudden change of H",
               "C^{AB}_{ij}(t) = <psi_0| A_i(t) B_j(0) |psi_0>, A_i(t) = exp(iHt) A_i exp(-iHt), H the model of "
               "the request and psi_0 the task's initial state (complex in general)",
               "1", ("t", "i", "j"), ("quench",), _NONVAR, complex_valued=True),
    Definition("local_expectation", "<A_i(t)>", "one-site expectation value after a sudden change of H",
               "<A_i(t)> = <psi_0| A_i(t) |psi_0> (A the quench task's A)",
               "1", ("t", "site"), ("quench",), _NONVAR),
    # ---- classical limit (never compared with the quantum quantities) ----
    Definition("classical_energy_per_site", "e_cl", "energy per site of the classical limit: of one configuration "
               "(axis config), of the lowest configuration found (ground_state, classical_order), or the thermal "
               "mean at T",
               "e_cl = H_cl(n) / N with H_cl the model's classical limit (spin_model.classical_energy: S^a_i -> "
               "l_i n^a_i, |n_i| = 1, l_i = S_i or sqrt(S_i(S_i+1)) as the support answer's approximation says); "
               "thermal: <H_cl>_T / N over the Boltzmann weight exp(-H_cl/T) on the spheres",
               "E", ("T", "config"), ("ground_state", "thermodynamics", "classical_order"), _ALL, classical=True),
    Definition("classical_heat_capacity", "c_cl", "heat capacity per site of the classical limit",
               "c_cl(T) = (<H_cl^2> - <H_cl>^2) / (N T^2)",
               "1", ("T",), ("thermodynamics", "classical_order"), _NONVAR, classical=True),
    Definition("classical_magnetization", "m_cl^a", "magnetization per site of the classical limit",
               "m_cl^a = (1/N) sum_i l_i <n^a_i> (component x, y, z of each site's frame)",
               "1", ("T", "config"), ("ground_state", "thermodynamics", "classical_order"), _NONVAR,
               components=("x", "y", "z"), classical=True),
    Definition("classical_structure_factor", "S_cl(q)", "equal-time structure factor of the classical limit",
               "S_cl(q) = (1/N) sum_{ij} exp(i q.(r_i - r_j)) l_i l_j <n_i . n_j> (total), or the ab component",
               "1", ("T", "config", "q"), ("ground_state", "thermodynamics", "classical_order"), _NONVAR,
               components=_SPIN2, classical=True),
    Definition("classical_configuration", "n_i", "spin directions of a configuration (unit vectors)",
               "n_i, |n_i| = 1, in site i's own frame (the frame of the model file's terms)",
               "1", ("config", "site", "xyz"), ("ground_state", "classical_order"), ("exact", "statistical",
                                                                                   "truncated"),
               classical=True),
    Definition("classical_dynamical_structure_factor", "S_cl(q, omega)", "dynamical structure factor of the "
               "classical limit (Landau-Lifshitz dynamics from thermal configurations)",
               "S_cl^{ab}(q, w) = (1/(2 pi N)) sum_{ij} exp(i q.(r_i - r_j)) int dt exp(i w t) l_i l_j "
               "<n^a_i(t) n^b_j(0)>_T, broadened as dynamical_structure_factor",
               "1/E", ("q", "omega"), ("dynamics",), _NONVAR, components=_SPIN2, classical=True),
    Definition("ordering_temperature", "T_c", "ordering temperature of the classical limit",
               "T_c: the temperature of the heat-capacity maximum (``control.criterion`` = \"c_peak\") or of the "
               "Binder-cumulant crossing (\"binder\"), as named",
               "E", (), ("classical_order",), _NONVAR, classical=True),
    Definition("energy_barrier", "Delta E_b", "energy barrier between two classical ground states",
               "Delta E_b = max_path H_cl - H_cl(start) along the minimum-energy path (total energy)",
               "E", (), ("classical_order",), _NONVAR, classical=True),
]
BY_NAME = {d.name: d for d in DEFINITIONS}
assert len(BY_NAME) == len(DEFINITIONS)


class ObservableError(ValueError):
    """A result names an observable, unit, axis, component or estimator the vocabulary does not have."""


def get(name: str) -> Definition:
    try:
        return BY_NAME[name]
    except KeyError:
        raise ObservableError(f"unknown observable {name!r}; the vocabulary has {sorted(BY_NAME)}") from None


def names(task: str | None = None, classical: bool | None = None) -> list:
    out = []
    for d in DEFINITIONS:
        if task is not None and task not in d.tasks:
            continue
        if classical is not None and d.classical != classical:
            continue
        out.append(d.name)
    return out


def _is_subsequence(xs, of) -> bool:
    it = iter(of)
    return all(any(x == y for y in it) for x in xs)


def check(name: str, *, axes=(), component=None, estimator=None, units=None) -> list:
    """Every violation of the vocabulary by one observable record (empty list when it conforms)."""
    try:
        d = get(name)
    except ObservableError as e:
        return [str(e)]
    out = []
    axes = tuple(axes)
    if not _is_subsequence(axes, d.axes) or len(set(axes)) != len(axes):
        out.append(f"{name}: axes {list(axes)} are not an ordered selection of {list(d.axes)}")
    if d.components:
        if component not in d.components:
            out.append(f"{name}: component {component!r} not in {list(d.components)}")
    elif component is not None:
        out.append(f"{name}: takes no component (got {component!r})")
    if units is not None and units != d.units:
        out.append(f"{name}: units {units!r}, the vocabulary says {d.units!r}")
    if estimator is not None:
        out += [f"{name}: {p}" for p in check_estimator(estimator, allowed=d.estimators)]
    return out


def check_estimator(est, allowed=tuple(ESTIMATORS)) -> list:
    """Every violation by an estimator record {"kind", "control"?}."""
    if not isinstance(est, dict) or "kind" not in est:
        return [f"estimator {est!r}: an object with 'kind'"]
    out = []
    k = est["kind"]
    if k not in ESTIMATORS:
        return [f"estimator kind {k!r} not in {list(ESTIMATORS)}"]
    if k not in allowed:
        out.append(f"estimator kind {k!r} not allowed here ({list(allowed)})")
    bad = set(est) - {"kind", "control"}
    if bad:
        out.append(f"estimator: unknown keys {sorted(bad)}")
    ctl = est.get("control")
    if ctl is not None and not isinstance(ctl, dict):
        out.append("estimator.control: an object")
    if k == "extrapolated" and not (isinstance(ctl, dict) and isinstance(ctl.get("variable"), str)):
        out.append("an extrapolated estimator names control.variable")
    if k == "truncated" and not (isinstance(ctl, dict) and ctl):
        out.append("a truncated estimator names its controlling parameter(s) in control")
    return out


def markdown_table() -> str:
    """The vocabulary as a Markdown table (docs/observables.md carries it; a test keeps the two equal)."""
    rows = ["| name | symbol | units | axes | tasks | estimators | equation |", "|---|---|---|---|---|---|---|"]
    for d in DEFINITIONS:
        comp = f" (components {', '.join(d.components)})" if d.components else ""
        rows.append(f"| `{d.name}` | {d.symbol} | {d.units} | {', '.join(d.axes) or '-'} | {', '.join(d.tasks)} | "
                    f"{', '.join(d.estimators)} | {d.equation}{comp} |")
    return "\n".join(rows)
