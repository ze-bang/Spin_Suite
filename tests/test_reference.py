"""The reference ED (spin_suite.reference) against closed forms and independent constructions: the Heisenberg dimer in
a field, the free-fermion XX chain after a quench from the Neel state, the Kubo susceptibility against a finite
difference of the magnetization, the dynamical structure factor's sum rule, and spin_model.ed's ground energy."""
import math

import numpy as np

import spin_model
from spin_suite import reference as ref
from spin_suite import tasks
from spin_suite.model import ModelRef

H = 0.2


def dimer():
    doc = {"format": "spin_model/1", "name": "dimer", "N": 2, "S": 0.5,
           "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"c": -H, "ops": [["Sz", 0]]}, {"c": -H, "ops": [["Sz", 1]]}]}
    return spin_model.load(doc)


def chain(L, exchange, bc="open", field=None):
    doc = {"format": "spin_model/1", "name": "c", "lattice": {"vectors": [[1.0]], "basis": [{"pos": [0.0], "S": 0.5}]},
           "cluster": {"L": [L], "bc": bc}, "bonds": {"nn": {"shell": 1}},
           "terms": [{"on": "nn", "exchange": exchange}]}
    if field is not None:
        doc["terms"].append({"on": "sites", "field": field})
    return spin_model.load(doc)


def test_dimer_ground_state_and_spectrum():
    m = dimer()
    obs, conv = ref.ground_state(m, tasks.make("ground_state", observables=["energy", "gap", "correlations"],
                                               sector={"Sz": 0}))
    e = {o.key: o for o in obs}
    assert abs(e["energy_per_site"].value - (-0.375)) < 1e-14
    assert abs(e["gap"].value - 1.0) < 1e-13             # singlet -> triplet m = 0 inside the S^z = 0 sector
    C = e["spin_correlation[total]"].value
    assert abs(C[0, 0] - 0.75) < 1e-13 and abs(C[0, 1] + 0.75) < 1e-13
    obs, _ = ref.spectrum(m, tasks.make("spectrum", levels=2, sectors=[{"Sz": 0}, {"Sz": 1}]))
    E = obs[0].value
    assert np.allclose(E[0], [-0.75, 0.25]) and abs(E[1, 0] - (0.25 - H)) < 1e-13 and np.isnan(E[1, 1])


def test_dimer_thermodynamics_closed_form():
    m = dimer()
    T = np.array([0.1, 0.5, 2.0])
    obs, _ = ref.thermodynamics(m, tasks.make("thermodynamics", temperatures=list(T),
                                              observables=["energy", "heat_capacity"]))
    o = {x.key: x.value for x in obs}
    lev = np.array([-0.75, 0.25 - H, 0.25, 0.25 + H])
    M = np.array([0, 1, 0, -1.0])
    for k, t in enumerate(T):
        p = np.exp(-lev / t)
        Z = p.sum()
        p /= Z
        u = p @ lev
        assert abs(o["energy_per_site"][k] - u / 2) < 1e-13
        assert abs(o["heat_capacity"][k] - (p @ lev ** 2 - u * u) / t ** 2 / 2) < 1e-12
        assert abs(o["free_energy"][k] - (-t * math.log(Z) / 2)) < 1e-12
        assert abs(o["entropy"][k] - (math.log(Z) + u / t) / 2) < 1e-12
        assert abs(o["magnetization[z]"][k] - (p @ M) / 2) < 1e-13
        assert abs(o["susceptibility"][k] - (p @ M ** 2 - (p @ M) ** 2) / t / 2) < 1e-12


def test_kubo_susceptibility_equals_finite_difference():
    # transverse-field Ising ring: S^z not conserved, so the Kubo formula (not the fluctuation one) applies
    T, d = 0.7, 1e-5
    def mz(h):
        m = chain(4, [0.0, 0.0, 1.0], "periodic", [-0.6, 0.0, -h])
        obs, _ = ref.thermodynamics(m, tasks.make("thermodynamics", temperatures=[T]))
        return {o.key: o.value for o in obs}
    o0 = mz(0.0)
    fd = (mz(d)["magnetization[z]"][0] - mz(-d)["magnetization[z]"][0]) / (2 * d)
    assert abs(o0["susceptibility"][0] - fd) < 1e-7


def test_xx_quench_matches_free_fermions():
    L = 6
    m = chain(L, [1.0, 1.0, 0.0])
    t = np.linspace(0, 2, 11)
    obs, _ = ref.quench(m, tasks.make("quench", times=list(t), initial={"kind": "product", "state": "neel"}, site=0))
    loc = {o.name: o for o in obs}["local_expectation"].value
    h = np.zeros((L, L))
    for i in range(L - 1):
        h[i, i + 1] = h[i + 1, i] = 0.5                  # J (SxSx + SySy) = (J/2)(c+_i c_i+1 + h.c.)
    w, v = np.linalg.eigh(h)
    for k, tt in enumerate(t):
        U = v @ np.diag(np.exp(-1j * w * tt)) @ v.T
        n = (np.abs(U[:, 0::2]) ** 2).sum(axis=1)       # Neel: even sites up = occupied
        assert np.max(np.abs(loc[k] - (n - 0.5))) < 1e-12
    C = {o.name: o for o in obs}["two_time_correlator"].value
    assert np.max(np.abs(C[:, :, 0] - 0.5 * loc)) < 1e-12   # S^z_0 |Neel> = +1/2 |Neel>


def test_dynamics_sum_rule_and_ground_energy():
    m = chain(6, 1.0, "periodic")
    om = np.linspace(-1, 6, 3501)
    task = tasks.make("dynamics", wavevectors=[[0.5]], frequencies=list(om), components=["zz"])
    obs, _ = ref.dynamics(m, task, kernel={"kind": "gaussian", "sigma": 0.05})
    S = obs[0].value[0]
    gs, _ = ref.ground_state(m, tasks.make("ground_state", observables=["energy", "structure_factor"],
                                           wavevectors=[[0.5]], sector={"Sz": 0}))
    Sq = {o.key: o for o in gs}["structure_factor[zz]"].value[0]
    trap = getattr(np, "trapezoid", None) or np.trapz
    assert abs(trap(S, om) - Sq) < 1e-6
    e0 = spin_model.ed.ground_energy(m)["E0"] / 6
    assert abs({o.key: o for o in gs}["energy_per_site"].value - e0) < 1e-12


def test_result_file_of_the_reference():
    m = dimer()
    r = ModelRef(path="/x/dimer.json", cluster=None, model=m)
    res = ref.result(r, [tasks.make("ground_state"), tasks.make("dynamics", wavevectors=[[0.0]],
                                                                frequencies=[0.0, 1.0])])
    assert res.problems() == []
    assert [p.task["task"] for p in res.points] == ["ground_state"]
    assert res.run["skipped"][0]["task"] == "dynamics" and "geometry" in res.run["skipped"][0]["why"]
