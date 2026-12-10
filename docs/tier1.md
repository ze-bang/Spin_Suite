# Tier 1: the larger models across methods (stage U3)

Tier 0 checks every method against exact diagonalization on small clusters. Tier 1 checks the methods against each
other on systems beyond exact diagonalization, where physics says they must agree, and shows them side by side where
they cannot. It is one campaign (`validation/tier1/tier1.toml`), launched by one command on the cluster:

    spin-suite submit validation/tier1/tier1.toml --submit

The after job runs `spin-suite crosscheck <campaign_dir>`, which writes `report/crosscheck.md` (every check, its
numbers and verdict, the runs and the commits they used), `report/crosscheck.json` and one figure per model.
`spin-suite crosscheck <campaign_dir> --out DIR` re-renders the report into another folder and leaves the after job's
report as it was. The figures leave out temperature points whose own error is more than half their value (an
expansion used outside its convergence range, such as NLCE below about 1 J); the tables keep every point.

## Models

- **Triangular XXZ** (spin_model example `triangular_xxz`): H = J sum_<ij> [S^x_i S^x_j + S^y_i S^y_j + Delta S^z_i
  S^z_j], J = 1, Delta = 0.5. Frustrated, so QMC has a sign problem; DMRG, NLCE and classical Monte Carlo run it.
- **Square-lattice Heisenberg antiferromagnet** (`validation/models/square_heisenberg.json`): H = J sum_<ij> S_i . S_j,
  J = 1. Bipartite and sign-free: QMC joins.

Cylinders are 12 columns long (open ends) and 6 sites around (periodic): 72 sites. Temperatures are T = 0.5 x
2^(k/2) J, k = 0..10 (0.5 to 16 J), the same for every method.

| run | method | system | what |
|---|---|---|---|
| tri-dmrg-gs, -half | DMRG | cylinder | ground state, bond dimension 1024 and 512; S(q) at K = (2/3, 1/3), M = (1/2, 0), Gamma |
| tri-dmrg-th-L12, -L6 | DMRG | cylinders of 12 and 6 columns | purification at bond dimension 256 (partner 128) |
| tri-nlce | NLCE | infinite lattice | site expansion to 9 sites |
| tri-cl-th, tri-cl-gs | classical MC | 12 x 12 torus; the cylinder | parallel tempering (spin length sqrt(S(S+1))); annealing (length S) |
| sq-dmrg-gs, -half, sq-dmrg-th | DMRG | cylinder | as above; S(q) at (1/2, 1/2) and Gamma |
| sq-qmc-cyl | QMC | the same cylinder | thermodynamics; ground state at T = 0.01 J with S^zz(q) (16 seeds) |
| sq-qmc-torus | QMC | 16 x 16 torus | thermodynamics (16 seeds) |
| sq-nlce | NLCE | infinite lattice | site expansion to 11 sites |
| sq-cl-th, sq-cl-gs | classical MC | 16 x 16 torus; the cylinder | as for the triangular model |

## Checks and acceptance (fixed before the runs)

Each check compares side a with side b point by point (temperatures or wavevectors in common). The allowance at
each point is

    5 sqrt(sigma_a^2 + sigma_b^2) + 2 (delta_a + delta_b) + rtol max(|a|, |b|)

with sigma a statistical standard error (QMC over seeds; classical Monte Carlo), delta a systematic error (DMRG and
NLCE: the change from a partner run at half the bond dimension, or from the previous NLCE order) and rtol a stated
physics allowance. "agree": |a - b| within the allowance everywhere compared; "bound": a - b within it; "show": side
by side, with the reason they need not agree. A side may compare only where it is converged (`converged_rtol`: its own
error at most that fraction of its value) or inside a temperature window.

| check | kind | physics |
|---|---|---|
| sq-e0-dmrg-qmc | agree | the same cylinder: DMRG ground state vs QMC at T = 0.01 J, far below the lowest triplet gap (~0.2 J) |
| sq-szz-dmrg-qmc | agree | S^zz at (1/2, 1/2) and 0, same state (a singlet, Lieb-Mattis) |
| sq-e-dmrg-qmc-cyl, sq-c-dmrg-qmc-cyl | agree | the same cylinder at every temperature where DMRG is converged in bond dimension (change from 128 to 256 at most 1e-3 of e, 1e-2 of c) |
| sq-e-nlce-qmc, sq-c-nlce-qmc | agree | infinite lattice (NLCE where its last two orders agree to 1e-3 / 1e-2) vs the 16 x 16 torus at T >= 0.7 J (correlation length below 2 spacings) |
| sq-e0-bound, tri-e0-bound | bound | e_0 <= the classical energy with spin length S (a product of coherent states is a variational state) |
| tri-e-nlce-dmrg, tri-c-nlce-dmrg | agree | infinite lattice vs the bulk of the circumference-6 cylinder, (72 x_12 - 36 x_6)/36, at T >= 1 J; rtol 2e-3 (e) and 1e-2 (c) for the finite circumference (a periodic direction of 6 sites matches the infinite lattice's high-temperature series through 5 bonds) |
| tri-sq-dmrg-chi | show | DMRG S(q) at bond dimension 1024 vs 512 (no other method gives S(q) of this model) |
| *-classical | show | classical vectors are not quantum spins: equal only at leading order in J/T as T -> infinity |

Tier 1 passes when no check is DISAGREE or VIOLATED, every agree and bound check has data and compares at least one
point. `VALIDATION.txt` records the outcome with every code's commit.
