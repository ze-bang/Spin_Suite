# Tasks: what to compute

A task says what to compute, never how. The same task goes to every method. `spin_suite.tasks` holds them as small
typed records, validated on construction and serialisable to JSON as `{"task": name, "params": {...}}`.

| task | asks for | parameters (defaults) |
|---|---|---|
| `ground_state` | energy per site, gap, correlations <S_i . S_j>, equal-time structure factor S(q), order parameters | `observables` (energy), `wavevectors` (needed for structure_factor), `sector` (e.g. {"Sz": 0}) |
| `spectrum` | the lowest levels in each symmetry sector | `levels` (1), `sectors` (list of {"Sz", "S", "k", "point_group"}) |
| `thermodynamics` | energy, heat capacity, entropy, susceptibility, magnetization per site against temperature | `temperatures` (required, > 0, ascending), `observables` (energy, heat_capacity) |
| `dynamics` | the dynamical structure factor S^{ab}(q, omega) | `wavevectors`, `frequencies` (required), `temperature` (0), `components` (zz), `broadening` |
| `quench` | <A_i(t) B_j(0)> after a sudden change of the Hamiltonian | `times` (required), `initial` (product Néel state: S^z_i = +S_i on even sites i, -S_i on odd ones; "up"; a list of S^z per site; or the ground state of a pre-quench model file), `A`, `B` (Sz), `site` |
| `classical_order` | classical ground states, ordering temperature, energy barriers (spins as vectors) | `quantities` (ground_states), `temperatures`, `spin_length` ("S" or "quantum" = sqrt(S(S+1))) |

Every task also takes `cluster`, a `spin_model` cluster that replaces a lattice-form file's own.

Units and conventions, the same for every method:
- energies, temperatures (k_B = 1) and frequencies (hbar = 1) are in the model file's energy unit; times in hbar
  per energy unit;
- wavevectors in reduced coordinates, q = sum_i q_i b_i with b_i . a_j = 2 pi delta_ij (a_j the lattice's
  primitive vectors);
- spin operators, not Pauli matrices: S^z has eigenvalues -S, ..., S; quantities are per site.
