# Spin_Suite

One front door to every simulation method for quantum spin models.

Describe a model once, as a [`spin_model/1`](https://github.com/ze-bang/spin_model) file, and ask for a task:
ground state, spectrum, thermodynamics, dynamical structure factor, quench, or classical order. Spin_Suite then:

1. **plans**: asks every connected code whether it can do the task on this model, and prints which methods can
   (with the engine and, where the code gives one, a cost estimate) and which cannot, with the code's own reason
   (for example "QMC: sign problem from the frustrated bonds", "NLCE gives thermodynamics only");
2. **runs** the methods that can, each through the code that implements it and in that code's own environment;
3. returns every answer in **one result format** (`suite.result/1`: units, error bars, estimator kind, validation
   status, the model's hash and the code's commit);
4. **compares** the methods with each other, and with exact diagonalization where the cluster is small enough.

The import name and the command are `spin_suite` and `spin-suite`.

## Methods and the codes behind them

| method | code | what the suite runs with it |
|---|---|---|
| quantum Monte Carlo (stochastic series expansion, Green's-function Monte Carlo) | [QMC_Spin](https://github.com/ze-bang/QMC_Spin) (import `qmc_suite`) | thermodynamics, ground states, sector energies; sign-free models only |
| DMRG (matrix-product states) | [DMRG_Spin](https://github.com/ze-bang/DMRG_Spin) (import `dmrg_suite`) | ground and excited states, purification thermodynamics, S(q, ω) at T = 0, quenches |
| numerical linked-cluster expansion (NLCE) | [QED_NLCE_Spin](https://github.com/ze-bang/QED_NLCE_Spin) | thermodynamics of the infinite lattice |
| classical Monte Carlo and spin dynamics | [Classical_MCMC_Spin](https://github.com/ze-bang/Classical_MCMC_Spin) | classical ground states, parallel tempering, classical S(q, ω) |
| exact diagonalization (reference) | built in, on `spin_model`'s own solver | the exact answer on small clusters (`--reference`) |
| exact diagonalization (large clusters) | [QED_Spin](https://github.com/ze-bang/QED_Spin) | listed as "not answering" until it gives its own `support/1` answer |

Each code stays its own package with its own releases; a Spin_Suite release is the list of code versions that passed
the shared test together (`spin-suite manifest`, [docs/validation.md](docs/validation.md)). What each adapter runs,
and its limits, is in [docs/adapters.md](docs/adapters.md).

## Install

Spin_Suite itself is pure Python (3.11 or later; numpy, scipy, h5py and `spin_model`):

    python -m pip install "spin_suite @ git+https://github.com/ze-bang/Spin_Suite"
    python -m pip install "spin_suite[plot,test] @ git+https://github.com/ze-bang/Spin_Suite"   # with matplotlib, pytest

That is enough for the planner's own checks, the reference exact diagonalization, the result format and the
comparison. To run a method, install its code in **its own environment** (their dependencies conflict: C++ and MPI
builds, JAX, TeNPy), following that code's README, and tell the suite where each environment is in a small
**profile** file ([docs/profile.md](docs/profile.md)). For the worked example below, two Python environments:

    python -m venv ~/venvs/qmc  && ~/venvs/qmc/bin/pip install "qmc-spin @ git+https://github.com/ze-bang/QMC_Spin@v1.2.0"
    python -m venv ~/venvs/dmrg && ~/venvs/dmrg/bin/pip install "dmrg-spin[tenpy,models] @ git+https://github.com/ze-bang/DMRG_Spin@v1.2.0"
    cp examples/square_heisenberg/profile.example.toml ~/spin_suite_profile.toml
    export SPIN_SUITE_PROFILE=~/spin_suite_profile.toml

DMRG_Spin's `models` extra installs `spin_model`, without which it cannot read a model file. QMC_Spin 1.2.0 and
DMRG_Spin 1.2.0 are the first public versions that answer the planner's question (`support/1`); with 1.1.0 the
planner reports an error for that code. Spin_Suite 1.0.1 was tested with these two releases (tier 0 from a fresh
install, [docs/validation.md](docs/validation.md)); the development commits of every code its tiers 0 and 1 ran with
are listed by `spin-suite manifest`. A code that is not installed is reported by the planner as an error for that
code, and the others still run.

## Worked example: one model, every method, one figure

[examples/square_heisenberg](examples/square_heisenberg/README.md): the spin-1/2 Heisenberg antiferromagnet on the
square lattice, H = J Σ⟨ij⟩ **S**ᵢ · **S**ⱼ (J = 1, nearest neighbours). At laptop size, on a cylinder of 3 x 4 = 12
sites (a few minutes on one core):

    cd examples/square_heisenberg
    ./run_small.sh          # plan -> runs -> compare -> out/compare.png

which does, step by step:

    spin-suite plan model.json --task all --codes qmc_suite,dmrg_suite --json out/plan.json
    spin-suite run model.json --task ground_state \
        --params '{"observables": ["energy", "structure_factor"], "wavevectors": [[0.5, 0.5], [0.0, 0.0]]}' \
        --codes qmc_suite,dmrg_suite --option qmc_suite.ground_engine=qmc-gsse --option qmc_suite.seeds=16 \
        --reference --out out/ground_state
    spin-suite run model.json --task thermodynamics \
        --params '{"observables": ["energy", "heat_capacity"], "temperatures": [0.5, 1.0, 2.0, 4.0]}' \
        --codes qmc_suite --option qmc_suite.seeds=16 --reference --out out/thermodynamics
    spin-suite compare out/ground_state/*.h5 out/thermodynamics/*.h5 --model model.json --out out/compare

At cluster size, the same model on a 72-site cylinder and a 16 x 16 torus by DMRG, quantum Monte Carlo, NLCE and
classical Monte Carlo is one campaign file, written and submitted as batch jobs by one command
(`spin-suite submit examples/square_heisenberg/cluster.toml --submit`, from a git clone of this repository;
[docs/jobs.md](docs/jobs.md)). Its results are in [docs/validation.md](docs/validation.md).

## Commands

    spin-suite tasks                                   # the six tasks and their parameters
    spin-suite observables                             # the shared vocabulary of results
    spin-suite plan MODEL.json --task NAME|all         # which methods can, and why the others cannot
    spin-suite support MODEL.json --code CODE          # one code's support/1 answer (JSON)
    spin-suite run MODEL.json --task NAME --params JSON --out DIR [--codes A,B] [--option CODE.KEY=VALUE] [--reference]
    spin-suite compare FILES... [--model MODEL.json] --out STEM    # table (.csv, .json) and figure (.png)
    spin-suite submit CAMPAIGN.toml [--submit]         # batch jobs on a cluster
    spin-suite crosscheck CAMPAIGN_DIR                 # a campaign's cross-method checks and report
    spin-suite pins [--check] | manifest [--check]     # pinned code builds; the code versions tested together

## Documentation

| file | what it covers |
|---|---|
| [docs/tasks.md](docs/tasks.md) | the six tasks, their parameters, units and conventions |
| [docs/support-1.md](docs/support-1.md) | `support/1`: the "can or cannot, and why" answer every code gives |
| [docs/planner.md](docs/planner.md) | the planner and its output |
| [docs/observables.md](docs/observables.md) | the shared vocabulary: names, equations, units, estimator kinds |
| [docs/result-1.md](docs/result-1.md) | the result file, `suite.result/1` |
| [docs/adapters.md](docs/adapters.md) | what each code runs for each task, and the adapters' limits |
| [docs/compare.md](docs/compare.md) | running and comparing; the tolerances |
| [docs/profile.md](docs/profile.md), [docs/profile.example.toml](docs/profile.example.toml) | the profile: where each code's environment is |
| [docs/jobs.md](docs/jobs.md) | campaigns of batch jobs, pinned builds, the release manifest |
| [docs/tier1.md](docs/tier1.md) | cross-method checks beyond exact diagonalization |
| [docs/validation.md](docs/validation.md) | the shared test (tiers 0 and 1) and what it showed |

## What the suite will not claim

Every method has a physics limit, and the plan states it: quantum Monte Carlo is exact only without a sign problem;
exact diagonalization is limited by the 2^N states of N spins 1/2; NLCE gives thermodynamics only, above the
temperature where its expansion stops converging; classical Monte Carlo treats spins as classical vectors; DMRG
treats 2D lattices as cylinders, accurate up to a width set by the entanglement. A "cannot, because ..." in the plan
is part of the answer.

## Tests

    python -m pytest tests            # or, without pytest: python tests/run.py

The unit tests need only the suite. The shared test of the methods themselves (`validation/tier0/tier0.py`,
`validation/tier1/tier1.toml`) needs the codes installed and runs on a cluster; see [docs/validation.md](docs/validation.md).

## Citing

See [CITATION.cff](CITATION.cff). Please also cite the codes whose results you use (each lists its own citation).

## License

MIT ([LICENSE](LICENSE)).
