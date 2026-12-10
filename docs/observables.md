# Observables: the shared vocabulary of results

Every result file (`suite.result/1`, docs/result-1.md) names its quantities from this table, and `spin-suite compare`
lines up only quantities with the same name. The table is `spin_suite.observables` (`spin-suite observables` prints
it); a test keeps this page equal to it.

## Conventions
- **Spin operators, not Pauli matrices.** S^a_i (a = x, y, z) is the spin operator of site i, with S^z eigenvalues
  -S_i, ..., S_i; S^+ = S^x + i S^y and S^- = S^x - i S^y. Each S^a_i acts in site i's own frame, the frame the
  model file's terms are written in.
- **Units.** k_B = 1 and hbar = 1. "E" is the model file's energy unit; temperatures T and frequencies omega are in
  E, times t in 1/E. "1" means dimensionless (spin units, or k_B for heat capacity and entropy).
- **Per site.** N is the number of sites of the cluster the run used; "per site" divides by N.
- **Wavevectors** q are in reduced coordinates: q = sum_k q_k b_k with b_k . a_l = 2 pi delta_kl (a_l the lattice's
  primitive vectors), so q . r_i = 2 pi sum_k q_k x_ik, with x_ik the fractional coordinates of site i.
- **The classical limit** (each spin a vector of fixed length l_i = S_i or sqrt(S_i(S_i + 1))) has its own names,
  prefixed `classical_`, so a classical number is never compared with a quantum one.
- **Sectors.** A `sector` axis indexes the task's list of sectors (for example [{"Sz": 0}, {"Sz": 1}], total S^z).

## Estimator kinds
Each observable says how its number was obtained:

| kind | meaning | `error` | `control` |
|---|---|---|---|
| `exact` | exact to rounding | absent | optional |
| `variational_upper_bound` | an energy that bounds the exact one from above (DMRG at finite bond dimension, fixed-node GFMC) | optional | the bond dimension or guide |
| `statistical` | a Monte Carlo mean | one standard error | `error_from` (seeds or bins); `samples` may hold the per-seed or per-bin means for a joint test |
| `extrapolated` | extrapolated in a variable | the extrapolation's uncertainty | `variable` names it (bond dimension, discarded weight, cluster size, time step, order) |
| `truncated` | the value at a finite setting of the controlling parameter | optional: the change from the previous setting | the setting, e.g. {"order": 6} or {"chi": 256, "dt": 0.05}; a broadening kernel for spectra |

## The quantities
In the equations: H is the Hamiltonian of the model file (its constant included); E_n are its eigenvalues;
Z = Tr exp(-H/T) is the partition function at temperature T; <...> is the expectation value in the task's state (the
ground state, or the Gibbs state exp(-H/T)/Z); M^z = sum_i S^z_i is the total magnetization along z; r_i is the
position of site i; n_i is the unit vector of a classical spin.

| name | symbol | units | axes | tasks | estimators | equation |
|---|---|---|---|---|---|---|
| `energy_per_site` | e | E | T | ground_state, thermodynamics | exact, variational_upper_bound, statistical, extrapolated, truncated | e = <H> / N; ground state: e_0 = E_0 / N with E_0 the lowest eigenvalue of H (the file's constant included); at temperature T: e(T) = Tr[H exp(-H/T)] / (N Z), Z = Tr exp(-H/T) |
| `gap` | Delta | E | - | ground_state | exact, variational_upper_bound, statistical, extrapolated, truncated | Delta = E_1 - E_0 (total energies, not per site; E_1 the second-lowest eigenvalue, degeneracy counted, so Delta = 0 for a degenerate ground state) |
| `level_energies` | E_n(sigma) | E | sector, level | spectrum | exact, variational_upper_bound, statistical, extrapolated, truncated | E_n(sigma) = n-th lowest eigenvalue of H restricted to sector sigma (n = 0, 1, ...), degeneracy counted; total energy, not per site |
| `sector_gap` | Delta(sigma) | E | sector | spectrum, ground_state | exact, variational_upper_bound, statistical, extrapolated, truncated | Delta(sigma) = E_0(sigma) - E_0 (total energies); E_0 the lowest eigenvalue over all sectors the run searched |
| `spin_correlation` | C^{ab}_{ij} | 1 | T, i, j | ground_state, thermodynamics | exact, statistical, extrapolated, truncated | C^{ab}_{ij} = <S^a_i S^b_j> (component ab: zz, xx, yy, +-, -+); total: <S_i . S_j> = sum_a <S^a_i S^a_j>; no subtraction of <S_i><S_j>; i = j included (<S_i . S_i> = S(S+1)) (components zz, xx, yy, +-, -+, total) |
| `structure_factor` | S^{ab}(q) | 1 | T, q | ground_state, thermodynamics | exact, statistical, extrapolated, truncated | S^{ab}(q) = (1/N) sum_{ij} exp(i q.(r_i - r_j)) <S^a_i S^b_j> (component as for spin_correlation; no subtraction of the disconnected part; i = j included) (components zz, xx, yy, +-, -+, total) |
| `magnetization` | m^a | 1 | T | ground_state, thermodynamics | exact, statistical, extrapolated, truncated | m^a = (1/N) sum_i <S^a_i> (ground state, or Gibbs state at T) (components x, y, z) |
| `local_magnetization` | <S^a_i> | 1 | T, site | ground_state, thermodynamics | exact, statistical, extrapolated, truncated | <S^a_i> (ground state, or Gibbs state at T) (components x, y, z) |
| `heat_capacity` | c | 1 | T | thermodynamics | exact, statistical, extrapolated, truncated | c(T) = (<H^2> - <H>^2) / (N T^2) = (1/N) d<H>/dT (k_B = 1) |
| `entropy` | s | 1 | T | thermodynamics | exact, statistical, extrapolated, truncated | s(T) = (ln Z + <H>/T) / N (k_B = 1); s -> sum_i ln(2 S_i + 1) / N as T -> infinity |
| `free_energy` | f | E | T | thermodynamics | exact, statistical, extrapolated, truncated | f(T) = -T ln Z / N, Z = Tr exp(-H/T) |
| `susceptibility` | chi^{zz} | 1/E | T | thermodynamics | exact, statistical, extrapolated, truncated | chi(T) = (1/N) d<M^z>/dh at h = 0 for H - h M^z, M^z = sum_i S^z_i; = (1/N)[int_0^{1/T} dtau <M^z(tau) M^z> - <M^z>^2 / T]; = (<(M^z)^2> - <M^z>^2) / (N T) when [M^z, H] = 0 |
| `dynamical_structure_factor` | S^{ab}(q, omega) | 1/E | q, omega | dynamics | exact, statistical, extrapolated, truncated | S^{ab}(q, w) = (1/(2 pi N)) sum_{ij} exp(i q.(r_i - r_j)) int dt exp(i w t) <S^a_i(t) S^b_j(0)>_T, S^a_i(t) = exp(iHt) S^a_i exp(-iHt); then convolved with the broadening kernel named in ``control.kernel`` (default a Lorentzian of half-width ``control.eta``: (eta/pi)/(w^2 + eta^2)). Sum rule: int dw S^{ab}(q, w) = S^{ab}(q). At T = 0: S^{aa}(q, w) = sum_n |<n|S^a_q|0>|^2 delta(w - E_n + E_0), S^a_q = N^{-1/2} sum_j exp(-i q.r_j) S^a_j (components zz, xx, yy, +-, -+, total) |
| `two_time_correlator` | C^{AB}_{ij}(t) | 1 | t, i, j | quench | exact, statistical, extrapolated, truncated | C^{AB}_{ij}(t) = <psi_0| A_i(t) B_j(0) |psi_0>, A_i(t) = exp(iHt) A_i exp(-iHt), H the model of the request and psi_0 the task's initial state (complex in general) |
| `local_expectation` | <A_i(t)> | 1 | t, site | quench | exact, statistical, extrapolated, truncated | <A_i(t)> = <psi_0| A_i(t) |psi_0> (A the quench task's A) |
| `classical_energy_per_site` | e_cl | E | T, config | ground_state, thermodynamics, classical_order | exact, variational_upper_bound, statistical, extrapolated, truncated | e_cl = H_cl(n) / N with H_cl the model's classical limit (spin_model.classical_energy: S^a_i -> l_i n^a_i, |n_i| = 1, l_i = S_i or sqrt(S_i(S_i+1)) as the support answer's approximation says); thermal: <H_cl>_T / N over the Boltzmann weight exp(-H_cl/T) on the spheres |
| `classical_heat_capacity` | c_cl | 1 | T | thermodynamics, classical_order | exact, statistical, extrapolated, truncated | c_cl(T) = (<H_cl^2> - <H_cl>^2) / (N T^2) |
| `classical_magnetization` | m_cl^a | 1 | T, config | ground_state, thermodynamics, classical_order | exact, statistical, extrapolated, truncated | m_cl^a = (1/N) sum_i l_i <n^a_i> (component x, y, z of each site's frame) (components x, y, z) |
| `classical_structure_factor` | S_cl(q) | 1 | T, config, q | ground_state, thermodynamics, classical_order | exact, statistical, extrapolated, truncated | S_cl(q) = (1/N) sum_{ij} exp(i q.(r_i - r_j)) l_i l_j <n_i . n_j> (total), or the ab component (components zz, xx, yy, +-, -+, total) |
| `classical_configuration` | n_i | 1 | config, site, xyz | ground_state, classical_order | exact, statistical, truncated | n_i, |n_i| = 1, in site i's own frame (the frame of the model file's terms) |
| `classical_dynamical_structure_factor` | S_cl(q, omega) | 1/E | q, omega | dynamics | exact, statistical, extrapolated, truncated | S_cl^{ab}(q, w) = (1/(2 pi N)) sum_{ij} exp(i q.(r_i - r_j)) int dt exp(i w t) l_i l_j <n^a_i(t) n^b_j(0)>_T, broadened as dynamical_structure_factor (components zz, xx, yy, +-, -+, total) |
| `ordering_temperature` | T_c | E | - | classical_order | exact, statistical, extrapolated, truncated | T_c: the temperature of the heat-capacity maximum (``control.criterion`` = "c_peak") or of the Binder-cumulant crossing ("binder"), as named |
| `energy_barrier` | Delta E_b | E | - | classical_order | exact, statistical, extrapolated, truncated | Delta E_b = max_path H_cl - H_cl(start) along the minimum-energy path (total energy) |

## Notes
- **Degenerate ground states.** The reference averages correlations over the whole ground-state manifold (the
  T -> 0 limit). A method that returns one state of a degenerate manifold gives other correlations; the comparison
  then says "not compared" rather than disagree.
- **Broadening.** A spectrum is only comparable with another spectrum broadened by the same kernel. Each method
  records its kernel in `control.kernel` ({"kind": "lorentzian", "eta": ...} or {"kind": "gaussian", "sigma": ...});
  the comparison recomputes the exact spectrum with that kernel.
- **Finite-temperature estimates of levels.** A quantum Monte Carlo estimate of a sector's lowest level is the thermal
  energy inside the sector at the run's temperature (`control.T`); the comparison computes the exact thermal sector
  energy at that temperature.
