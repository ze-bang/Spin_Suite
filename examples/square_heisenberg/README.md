# Worked example: the square-lattice Heisenberg model, from one model file to one comparison figure

The model: spins 1/2 on the square lattice with nearest-neighbour antiferromagnetic exchange,

    H = J Σ⟨ij⟩ Sᵢ · Sⱼ,      J = 1 (the energy unit; temperatures in units of J, k_B = 1)

written once, in [model.json](model.json) (`spin_model/1` format: a one-site unit cell, bonds of the first
neighbour shell, one exchange term). Its default cluster is a **cylinder of 3 open columns by 4 sites around**: 12
sites, 2^12 = 4096 states, small enough for exact diagonalization, and bipartite, so quantum Monte Carlo has no sign
problem.

The laptop-size run takes a few minutes on one core; the cluster-size run is the same model on 72 and 256 sites.

## Before you start

Install the suite, QMC_Spin and DMRG_Spin, and write a profile that says where the two codes live
(the main [README](../../README.md#install); this folder's [profile.example.toml](profile.example.toml)):

    export SPIN_SUITE_PROFILE=~/spin_suite_profile.toml

## The whole example in one command

    ./run_small.sh            # writes ./out (or ./run_small.sh OUT_DIR)

It runs the four steps below. Set `CODES=qmc_suite,dmrg_suite,QED_NLCE_Spin,Classical_MCMC_Spin` to ask more codes,
once they are installed and in your profile.

## Step 1: the plan

    spin-suite plan model.json --task all --codes qmc_suite,dmrg_suite --json out/plan.json

Each code answers, for each of the six tasks ([docs/tasks.md](../../docs/tasks.md)), "can" (with the engine it would
use) or "cannot" (with its reasons, word for word as a run would refuse). Quantum Monte Carlo, for example, says
"can" for the ground state, the spectrum (the lowest level of each S^z sector) and thermodynamics, because the model
is sign-free, and "cannot" for dynamics, quenches and classical order, each with its reason; DMRG says "cannot" for
classical order (it simulates quantum spins). The planner also prints the model's facts from `spin_model`: its hash,
Hermiticity, the conserved quantities and the sign certificate. Nothing runs at this step.

## Step 2: the runs

The ground state, by both codes, with the exact answer beside them (`--reference`):

    spin-suite run model.json --task ground_state \
        --params '{"observables": ["energy", "structure_factor"], "wavevectors": [[0.5, 0.5], [0.0, 0.0]]}' \
        --codes qmc_suite,dmrg_suite --option qmc_suite.ground_engine=qmc-gsse --option qmc_suite.seeds=16 \
        --reference --out out/ground_state

- `energy`: the ground-state energy per site, e₀ = E₀ / N (J per site).
- `structure_factor`: the equal-time structure factor S^zz(q) = (1/N) Σᵢⱼ exp(i q·(rᵢ − rⱼ)) ⟨SᶻᵢSᶻⱼ⟩, at the Néel
  wavevector q = (1/2, 1/2) (that is (π, π); wavevectors are in units of the reciprocal lattice vectors) and at q = 0.
- DMRG finds the ground state variationally; at its default bond dimension (256) the 12-site state is exact.
  Quantum Monte Carlo samples it at a temperature far below the cluster's gap (`gs_T` = 0.02 J; the option
  `ground_engine=qmc-gsse` picks the stochastic series expansion, which needs no JAX), over 16 independent seeds.

Thermodynamics, by quantum Monte Carlo, with the exact answer:

    spin-suite run model.json --task thermodynamics \
        --params '{"observables": ["energy", "heat_capacity"], "temperatures": [0.5, 1.0, 2.0, 4.0]}' \
        --codes qmc_suite --option qmc_suite.seeds=16 --reference --out out/thermodynamics

- `energy`: e(T) = ⟨H⟩_T / N; `heat_capacity`: c(T) = (⟨H²⟩_T − ⟨H⟩²_T) / (N T²), per site.
- DMRG could do this task too (purification), but on a 12-site 2D cluster it is exact only at bond dimension 4096
  and slow at any size that is: the example leaves it out ([docs/validation.md](../../docs/validation.md)).

Each run writes one result file per code, `out/<task>/model-<code>.h5`, and the reference's,
`out/<task>/model-reference.h5` ([docs/result-1.md](../../docs/result-1.md)): every value with its error bar, unit,
estimator kind (exact, variational, statistical) and validation status, the model's hash and the code's commit.
A task a code cannot do is recorded in its file with the code's reason and is never run.

## Step 3: the comparison and the figure

    spin-suite compare out/ground_state/*.h5 out/thermodynamics/*.h5 --model model.json --out out/compare

writes `out/compare.csv` and `out/compare.json` (one row per code, task and observable, with its verdict) and
`out/compare.png`: one panel per task and observable, each method's values with error bars, the exact answer as a
black line. The verdicts ([docs/compare.md](../../docs/compare.md)):

- DMRG's energy and S^zz(q) agree with exact diagonalization to 1e-9 and 1e-6 (a variational energy may not lie
  below the exact one);
- quantum Monte Carlo's values agree within their error bars: a Hotelling T² test over the 16 per-seed means, jointly
  over the compared points (p >= 1e-4 and every |z| <= 5). S^zz(q = 0) is 0 in every seed (the 12-site ground state
  is a singlet, total S^z = 0), so it has no error bar: it is compared as an exact value, within 1e-6.

## At cluster size

[cluster.toml](cluster.toml) is the same model beyond exact diagonalization, as one campaign of batch jobs:

- DMRG ground state on a cylinder of 12 open columns by 6 sites around (72 sites) at bond dimension 1024, and a
  partner run at 512 whose change bounds the truncation error;
- quantum Monte Carlo on the same cylinder (thermodynamics, and the ground state at T = 0.01 J) and on a 16 x 16
  torus (thermodynamics);
- NLCE for the infinite lattice (site expansion to 11 sites);
- classical Monte Carlo (parallel tempering on the torus, annealing on the cylinder), the classical limit.

Each check between methods, and its allowance, is written in the file before the runs. Campaigns run from a git
clone of Spin_Suite (`git clone https://github.com/ze-bang/Spin_Suite`): every job checks that the clone is still at
the commit the campaign was written for, which a pip install does not have. With a profile that has a `[cluster]`
table (its `suite_setup` lines put the clone on PYTHONPATH) and a pinned build of each code
([docs/jobs.md](../../docs/jobs.md)), from the clone:

    spin-suite submit examples/square_heisenberg/cluster.toml             # the jobs, resources and cost; no submit
    spin-suite submit examples/square_heisenberg/cluster.toml --submit

A gate job runs the unit tests, checks the pinned builds and runs every run once on a small cluster; the runs
wait for it. When they have ended, an after job runs `spin-suite crosscheck`, which writes the report and its
figures into the campaign folder. These are the square-lattice runs of the suite's tier-1 test at the same settings;
their results (DMRG and quantum Monte Carlo ground-state energies on the 72-site cylinder, −0.657008 and
−0.657005 ± 0.000017 J per site; NLCE and quantum Monte Carlo thermodynamics agreeing for T >= 1.41 J) are in
[docs/validation.md](../../docs/validation.md).
