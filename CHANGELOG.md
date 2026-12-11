# Changelog

## 1.0.2
Continuous integration, documentation and one fix: no change to the adapters' defaults, the comparison rules or any
number a run gives.
- Fix: a relative output folder (`spin-suite run ... --out out/ground_state`, as in the README's command list, or
  `tier0.py out/tier0`) made every task a code can do fail with "the call exited with code 1 and wrote no answer"
  (FileNotFoundError for request.json): the code's process starts inside its run folder and was handed that
  folder's relative path again. The run folder and the answer file are now passed as absolute paths
  (`Adapter.call_runner`, `profile.call_python`); an absolute output folder, as in `run_small.sh`, runs as before.
  Found by the integration workflow's first dry run; tests/test_adapters.py `test_call_with_a_relative_run_folder`.
- New workflow `.github/workflows/integration.yml`: installs QMC_Spin 1.2.0 and DMRG_Spin 1.2.0 from their GitHub
  tags, each in its own environment, exactly as the README's "Install" says, and runs tier 0's integration subset
  (`validation/tier0/integration.json`: a frustrated square-lattice cluster that quantum Monte Carlo refuses for
  its sign problem, a two-spin model, a spin-1 chain; every task asked of both codes). It fails on any FAIL or
  DISAGREE, or on a verdict other than the subset expects, and keeps tier0.json as an artifact. It runs weekly, by
  hand, and on pushes to main that touch the adapters, the planner, the release manifest or the workflow, so that a
  code release or a dependency release (TeNPy, numpy) that breaks the suite shows up. The plain CI still installs
  no simulation code.
- `validation/tier0/integration.py` (the subset's tier0.py arguments and its judge); tests/test_integration_ci.py.
- docs/validation.md: what the integration workflow checks, and that GitHub turns a scheduled workflow off after
  60 days without a commit.

## 1.0.1 (first public release)
1.0.0 was never made public; 1.0.1 is the first public version. It changes the validation harness and the
documentation only: the adapters, their defaults and the comparison rules are those of 1.0.0, so a run gives the same
numbers as with 1.0.0. Tested with the public QMC_Spin 1.2.0 and DMRG_Spin 1.2.0 (tier 0 from a fresh install;
docs/validation.md).
- Install (README, examples/square_heisenberg/profile.example.toml): the codes' pip lines name the tested releases
  (`@v1.2.0`), and DMRG_Spin's line adds its `models` extra, which installs `spin_model`; without it DMRG_Spin cannot
  read a model file and the planner reported an error for it.
- Tier 0: the 12-site Ising ring at its critical field (`tfim_chain`) runs a quantum Monte Carlo ground state
  by qmc-gsse (QMC_Spin without GFMC) at gs_T = 0.005 J instead of the adapter's 0.02 J. Its gap is 0.0328 J, so
  at 0.02 J the next level kept 16% of the weight and the energy per site came out 4.4e-4 high (DISAGREE); at
  0.005 J the bias is 4e-6. The adapter's default is unchanged; docs/adapters.md says gs_T must lie well below
  the gap.
- Tier 0: `tier0.py --codes X` no longer reports KNOWN-ISSUE-GONE for known issues of codes not in X (they were
  not run, so their issue can be neither seen nor gone).
- docs/validation.md: the public code releases 1.0.1 was tested with, and tier 0's result with them (196 agree,
  0 fail or disagree; 10 quantum Monte Carlo ground states are adapter limits without Green's-function Monte Carlo).

## 1.0.0 (not released publicly)
- Documentation for users: the README (what the suite does, install, the worked example, commands),
  docs/profile.md (the profile: where each code's environment is), docs/validation.md (the shared test and what
  it showed), alongside the existing docs on tasks, support/1, the planner, observables, suite.result/1, adapters,
  comparison, jobs and tier 1.
- Worked example (examples/square_heisenberg): one model file, the plan, the runs by quantum Monte Carlo and DMRG,
  the comparison with exact diagonalization and its figure, at laptop size (`run_small.sh`, 12 sites, a few minutes)
  and at cluster size (`cluster.toml`, one campaign: 72-site cylinder, 16 x 16 torus and the infinite lattice by
  DMRG, quantum Monte Carlo, NLCE and classical Monte Carlo).
- The release manifest's status is "release": tiers 0 and 1 passed with exactly its code versions.
- Tests: the example's campaign is tier 1's square-lattice runs at the same settings, and its model tier 1's model;
  tests that need a private cluster profile skip without one (`tests/run.py` reports skips).
- Continuous integration: unit tests, and the worked example's exact-diagonalization part, on every push.
- `spin-suite compare`: a statistical point with no spread over the seeds (every seed gave the same value, such as
  quantum Monte Carlo's S^zz(q = 0) = 0 in a singlet) is compared as an exact value within the observable's
  tolerance, instead of requiring bit-for-bit equality with exact diagonalization (whose rounding made |z|
  infinite and the verdict DISAGREE); the verdict's detail says how many such points there were.
- LICENSE (MIT) and CITATION.cff.

## 0.3.0 (stage U3: running at scale)
- `spin-suite submit` (`spin_suite.jobs`): batch scripts for a campaign of runs from a campaign file and the cluster
  profile's `[cluster]` table (account, modules, environment paths, campaign folder, cost cap and the command that
  registers a batch, all outside this package): one job per run or a job array, a gate job (unit tests, pins, every
  run on a small cluster) that the runs wait for, an after job; one result file per code per run, work folders packed
  into one tarball; the billed core-hours a campaign can cost, refused above the profile's cap. `spin-suite
  campaign-run` (`spin_suite.campaign`) is what each job runs.
- Pinned builds (`spin_suite.pins`, `spin-suite pins`): each code's profile entry names one frozen build by commit and
  path, with file hashes, the builds it runs on and a fingerprint of its Python environment; result files record it.
- The release manifest (`spin_suite/manifest.toml`, `spin-suite manifest`): the code versions and commits tested
  together, and each tier's result.
- `spin-suite crosscheck` (`spin_suite.crosscheck`): methods against each other beyond exact diagonalization, with
  checks and allowances declared before the runs (agree, bound, show), bulk values from two cylinder lengths,
  convergence and temperature windows; a report (Markdown, JSON) and a figure per model.
- QMC adapter: option `ground_engine` (e.g. low-temperature qmc-gsse for a sign-free model whose first choice is
  GFMC), and S^zz(q) at wavevectors with phases +-1 from qmc-gsse's M2 and Ms2.
- Tier 1 (`validation/tier1/tier1.toml`, docs/tier1.md): the triangular XXZ model on a cylinder 6 sites around (DMRG,
  NLCE, classical Monte Carlo) and the square-lattice Heisenberg model (with QMC), 72 to 256 sites.
- Tier 1 passed (VALIDATION.txt): 15 checks, none disagreeing; the release manifest records it.
- `spin-suite crosscheck --out DIR` re-renders a campaign's report into another folder; the report's Runs table shows
  a `git describe` commit in full; figures leave out temperature points whose own error exceeds half their value.

## 0.2.0 (stage U2: results, runs and comparison)
- `spin_suite.observables`: the shared vocabulary of results: 23 quantities, each with one name, equation, unit,
  axes and the estimator kinds a code may give (exact, variational upper bound, statistical, extrapolated,
  truncated); docs/observables.md.
- `suite.result/1` (`spin_suite.result`, schema `schemas/suite-result-1.json`): one HDF5 file per run (one code on one
  model), many points per file, with the model hash, the code's commit and environment, the task, the code's
  parameters and convergence record, each observable's value, error, units and estimator, and a validation status
  (validated with how, or unvalidated with why not); a JSON form for transport; docs/result-1.md.
- Adapters run the codes (`run_task`), each in its own environment, through a runner or the code's command line,
  and read the code's own output into the vocabulary: DMRG (dmrg_suite: ground state and correlations, excited
  levels per S^z sector, purification, the zz dynamical structure factor from real-time correlators, quenches from
  product states), QMC (qmc_suite: qmc-gsse thermodynamics and sector energies over independent seeds, GFMC or
  low-temperature qmc-gsse ground states), NLCE (QED_NLCE_Spin: thermodynamics), classical Monte Carlo
  (Classical_MCMC_Spin: annealing, parallel tempering, Landau-Lifshitz S(q, omega)). qmc_suite, QED_NLCE_Spin and
  Classical_MCMC_Spin now answer support/1 natively; QED_Spin is still "not answering".
- `spin-suite run` (`spin_suite.runs`): ask every code, run every "can", record every "cannot" with its reasons and
  every adapter limitation, one result file per code.
- `spin_suite.reference`: exact diagonalization of small clusters on spin_model's own solver (ground state,
  correlations, S^z-sector levels, thermodynamics with the Kubo susceptibility, S(q, omega) with any broadening
  kernel, quenches), the yardstick of tier 0.
- `spin-suite compare` (`spin_suite.compare`): line up every method against the exact answer per model and task;
  tolerances per method, Hotelling T^2 for statistical estimates, NLCE only at high temperature; one table (CSV,
  JSON) and one figure; docs/compare.md.
- The shared test set grows to 22 models (`validation/models/`: an XX chain for the exact quench and dynamics, a
  low-temperature Heisenberg chain, a ladder, a honeycomb lattice, an easy-axis chain, an explicit-form dimer, and
  stage U1's three crafted refusals); tier 0 (`validation/tier0/tier0.py`, `cases.json`) runs every model, task and
  code against the reference.

## 0.1.0 (stage U1: the planner)
- Package skeleton (`pyproject.toml`: Python >= 3.11, numpy, spin_model 1.0.0 pinned to 31e2ddd).
- `spin_suite.tasks`: the six tasks (`ground_state`, `spectrum`, `thermodynamics`, `dynamics`, `quench`,
  `classical_order`) as validated, JSON-serialisable records (docs/tasks.md).
- `support/1`: the schema (`spin_suite/schemas/support-1.json`) and a reader that refuses a malformed answer with every
  violation named (`spin_suite.support`; dependency-free validator `spin_suite.jsonschema_lite`); docs/support-1.md.
- Adapters: qmc_suite and dmrg_suite, translating their own support answers (called in each code's own environment,
  as a separate process); QED_Spin, QED_NLCE_Spin and Classical_MCMC_Spin reported as "not answering" until their
  native support/1 answers land.
- The planner (`spin-suite plan MODEL.json --task NAME`): asks every code, checks every answer and its model hash,
  adds the model's facts from spin_model, prints one table and writes JSON (docs/planner.md).
- The cluster profile (`spin_suite.profile`, template docs/profile.example.toml), kept outside the package.
