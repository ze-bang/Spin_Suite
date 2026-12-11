# Validation: the shared test

Two tiers of one shared test check that the suite reports every code faithfully and that the codes, run through it,
give the right answers. A Spin_Suite release is the list of code versions that passed both together
(`spin_suite/manifest.toml`; `spin-suite manifest` prints it).

## The code versions of this release

| code | method | commit tested (the code's development history) | public repository |
|---|---|---|---|
| spin_model 1.0.0 | model file, reference exact diagonalization | 31e2ddd | [spin_model](https://github.com/ze-bang/spin_model) |
| qmc_suite 1.1.0 + native `support/1` | quantum Monte Carlo | 02b8d6f | [QMC_Spin](https://github.com/ze-bang/QMC_Spin) |
| dmrg_suite 1.1.0 + native `support/1` | DMRG | 2147f15 | [DMRG_Spin](https://github.com/ze-bang/DMRG_Spin) |
| QED_NLCE_Spin 0.1.0 + `support/1` | NLCE | 6b1a45b (with QED_Spin 1b4db6b as its cluster solver) | [QED_NLCE_Spin](https://github.com/ze-bang/QED_NLCE_Spin) |
| Classical_MCMC_Spin + `support/1` | classical Monte Carlo | 4cad0a0 | [Classical_MCMC_Spin](https://github.com/ze-bang/Classical_MCMC_Spin) |

QED_Spin does not yet answer `support/1` itself, so the planner lists it as "not answering" (neither can nor cannot).

Tiers 0 and 1 ran on the development commits above. For 1.0.1, tier 0 and the worked example were run again from a
fresh install with the public releases that the README's install lines name:

| code | public release | installed from |
|---|---|---|
| QMC_Spin | 1.2.0 | `git+https://github.com/ze-bang/QMC_Spin@v1.2.0` (commit fa4b850), its own environment; it has no Green's-function Monte Carlo engine |
| DMRG_Spin | 1.2.0 | `git+https://github.com/ze-bang/DMRG_Spin@v1.2.0` (commit 8ecc476) with its `tenpy` and `models` extras, its own environment (spin_model 1.1.0, its own pin) |
| spin_model | 1.0.0 | the suite's own pin (31e2ddd) |

QED_NLCE_Spin and Classical_MCMC_Spin ran from the commits in the first table. The suite's unit tests also pass
with spin_model 1.1.0 in place of its pin.

## Tier 0: every method against exact diagonalization, on small clusters

`validation/tier0/tier0.py` runs 22 models (the 13 examples of `spin_model` and 9 models of `validation/models/`), each on a
cluster small enough for full exact diagonalization (at most 4096 states per S^z sector), with all six tasks. For
each model and task every connected code is asked; each "can" runs, in the code's own environment, and is compared
with the reference exact diagonalization within the tolerances of [compare.md](compare.md): energy per site 1e-9;
levels and gaps 1e-7; correlations 1e-6; quantum Monte Carlo by a Hotelling T^2 test over per-seed means; NLCE only
at high temperature (T >= 16 J) on clusters that can stand for the infinite lattice there; classical energies of
fixed spin configurations 1e-12. Each "cannot" must carry the code's reason.

Result with the public QMC_Spin 1.2.0 and DMRG_Spin 1.2.0 (1.0.1 from a fresh install, 2026-12-10): **PASS**. 196
comparisons agree, 194 refusals carry their reasons, none fails or disagrees. Also reported, none of them a failure
of the suite:

- 4 rows that say a known issue is gone: the two dmrg_suite 2147f15 bugs listed in
  `validation/tier0/known_issues.json` (see the development-build result below) are fixed in DMRG_Spin 1.2.0, and
  those 4 runs agree with exact diagonalization. The entries stay in the file for the development build;
- 6 skipped rows, as below;
- 10 adapter limits, all quantum Monte Carlo ground states for which tier 0 asks for S^zz(q) inside a total-S^z
  sector. Without Green's-function Monte Carlo, QMC_Spin computes every ground state as qmc-gsse's low-temperature
  limit, and the adapter reads S^zz(q) only from qmc-gsse's whole ensemble ([adapters.md](adapters.md)), so it
  runs neither. On the development build, 8 of these 10 ran by Green's-function Monte Carlo and agreed;
- 59 runs with nothing exact to compare with (classical-limit quantities, NLCE on 2D clusters too small to stand for
  the infinite lattice).

Compared with the development-build result below: the 5 models with a sign problem, or with terms acting on three
or more sites, that the development build answered "can, by fixed-node Green's-function Monte Carlo" (an adapter
limit there) are refusals with QMC_Spin 1.2.0, each with its reason. The 2-site model's quantum Monte Carlo ground
state, which the development build returned without error bars (not compared), now has 16 seeds and agrees.

The quantum Monte Carlo ground state of the 12-site transverse-field Ising ring at its critical field (`tfim_chain`)
runs qmc-gsse at the temperature gs_T = 0.005 J, well below the ring's gap of 0.0328 J (energies in units of the
Ising coupling J). Its energy per site E/N, the mean over 16 independent seeds with the seed-to-seed standard error,
is −0.319204 ± 0.000035, against the exact −0.319221: a difference of 0.49 standard errors. Every seed's loop
updates covered the configuration (loop coverage = loops per sweep × mean loop length / (2 × the number of
operators) is at least 1.15 in every seed; a seed that has stopped moving has coverage below 0.5).

Result on the development builds (1.0.0 from a fresh install, 2026-12-10): **PASS**. 199 comparisons agree, 189
refusals carry their reasons, none fails or disagrees.
Also reported, none of them a failure of the suite:

- 4 rows from two bugs of dmrg_suite 2147f15 itself, listed in `validation/tier0/known_issues.json` and reported to
  its maintainers: on a 2-site model its support answer says "can" and TeNPy's two-site DMRG then stops; on the
  3 x 4 periodic ring-exchange cluster its second level does not converge (the adapter marks it "not converged");
- 6 skipped rows: DMRG purification on the 12-site 2D clusters needs bond dimension 4096 to be exact, so it is judged
  on open 6-8-site clusters of the same models instead, where it agrees;
- 7 adapter limits: 5 for models with a sign problem (no fixed-node Green's-function Monte Carlo), and 2 for the
  quantum Monte Carlo ground state of the spin-1 and mixed-spin chains, where tier 0 asks for S^zz(q) inside the
  total-S^z = 0 sector and the adapter reads S^zz(q) only from the whole ensemble ([adapters.md](adapters.md)), so
  it runs neither; their energies agreed with exact diagonalization in 0.2.0, before the adapter gained S^zz(q) in 0.3.0;
- 60 runs with nothing exact to compare with (classical-limit quantities, NLCE on 2D clusters too small to stand for
  the infinite lattice).

## Tier 1: methods against each other, beyond exact diagonalization

`validation/tier1/tier1.toml` (one campaign, started by one `spin-suite submit`; [tier1.md](tier1.md)) runs two
models on clusters far beyond exact diagonalization, each check and its allowance fixed in the file before the runs:
the triangular XXZ model (Δ = 0.5, frustrated: DMRG, NLCE, classical Monte Carlo) and the square-lattice Heisenberg
model (sign-free: quantum Monte Carlo joins), on a cylinder of 12 open columns by 6 sites around (72 sites) and on
16 x 16 and 12 x 12 tori. Temperatures T = 0.5 x 2^(k/2) J, k = 0..10. 150 billed core-hours in all.

Result (2026-12-10): **PASS**, 15 checks, none disagreeing. Energies per site in units of J; S(q) = (1/N) Σᵢⱼ
exp(i q·(rᵢ − rⱼ)) ⟨SᶻᵢSᶻⱼ⟩ (spin operators; q in units of the reciprocal lattice vectors).

| check | compared | outcome |
|---|---|---|
| square lattice, ground-state energy | DMRG (bond dimension 1024) vs quantum Monte Carlo at T = 0.01 J, same 72-site cylinder | −0.657008 vs −0.657005 ± 0.000017: agree |
| square lattice, S^zz at the Néel wavevector (1/2, 1/2) | DMRG vs quantum Monte Carlo, same cylinder | 3.3662 vs 3.3670 ± 0.0006: agree |
| square lattice, energy and heat capacity against T | NLCE (infinite lattice) vs quantum Monte Carlo (16 x 16 torus) | agree at all 8 temperatures T >= 1.41 J where NLCE has converged |
| square lattice, energy and heat capacity against T | DMRG purification vs quantum Monte Carlo, same cylinder | agree where DMRG has converged in bond dimension (energy at T = 16 J, heat capacity at T >= 5.7 J) |
| triangular XXZ, energy and heat capacity against T | NLCE vs the bulk of DMRG cylinders of 12 and 6 columns | agree where both have converged (T = 16 J; heat capacity T >= 5.7 J) |
| both models, ground-state energy | DMRG vs the classical minimum (annealing) | e₀ below the classical energy, as it must be: −0.6570 <= −0.4792 (square), −0.4544 <= −0.3542 (triangular) |
| classical against quantum thermodynamics | shown, not judged | classical vectors are not quantum spins; they meet only as T → ∞ |

Limits found, stated in the report and not disagreements:

- DMRG purification of a width-6 cylinder at bond dimension 256 converges in bond dimension only at high
  temperature (its change from bond dimension 128 grows like β³; at T = 2 J the square-lattice energy is 4e-3 J above
  quantum Monte Carlo's). For 2D thermodynamics prefer quantum Monte Carlo where it is sign-free and NLCE above
  ~1.4 J; spend DMRG on ground states (bond dimension 1024 on this cylinder took 10-20 minutes on 12 cores).
- NLCE (site expansion to 9 and 11 sites) diverges below about 1 J; it is compared where its last two orders agree.

The worked example's cluster campaign ([examples/square_heisenberg/cluster.toml](../examples/square_heisenberg/cluster.toml))
is the square-lattice half of tier 1 at the same settings, without DMRG thermodynamics: the square-lattice rows above
are its results.

## Running the shared test yourself

Both tiers need the codes installed and a profile ([profile.md](profile.md)); both are meant for a cluster.

    python validation/tier0/tier0.py OUT_DIR --workers 12          # inside a batch job: ~1 hour on 12 cores
    spin-suite submit validation/tier1/tier1.toml --submit          # batch jobs from the profile's [cluster] table

Tier 0 prints one RESULT line per case and check and a final RESULT line, and writes one comparison table and figure
per case; tier 1's after job writes the cross-method report (`spin-suite crosscheck`).

## Continuous integration with the codes installed

The plain CI ([ci.yml](../.github/workflows/ci.yml)) runs the unit tests, the command line and the worked example
with the reference exact diagonalization only; it installs no simulation code. The integration workflow
([integration.yml](../.github/workflows/integration.yml)) installs QMC_Spin and DMRG_Spin from the GitHub tags that
the README's install lines name, each in its own environment and exactly as the README says (Python 3.12, one thread
per process), and runs tier 0's integration subset:

    python validation/tier0/tier0.py out/tier0 --workers 4 $(python validation/tier0/integration.py args)
    python validation/tier0/integration.py check out/tier0/tier0.json

The subset ([integration.json](../validation/tier0/integration.json)) is three cases of tier 0, each with every task
asked of both codes:

| case | what it checks |
|---|---|
| `square_j1j2` (spin-1/2 J1-J2 model, 3 x 4 periodic square cluster) | quantum Monte Carlo refuses ground state, spectrum and thermodynamics for the sign problem; DMRG's ground state and spectrum agree with exact diagonalization |
| `dimer_field` (two spins 1/2 in a field) | quantum Monte Carlo's ground state, spectrum and thermodynamics agree; DMRG on the smallest model it accepts, with a quench, agrees |
| `spin1_chain_d` (spin-1 chain with single-ion anisotropy, 6 sites, periodic) | quantum Monte Carlo's spectrum and thermodynamics agree and its ground state is an adapter limit; DMRG's ground state, spectrum, thermodynamics and dynamical structure factor agree |

The job fails on any FAIL or DISAGREE row, and on any verdict other than the one the subset expects (for example a
code that should answer but reports an error, or a refusal for another reason). It uploads tier0.json, tier 0's log
and each environment's `pip freeze` as an artifact. It runs weekly, by hand (Actions tab, "Run workflow"), and on
pushes to main that touch the adapters, the planner, the release manifest, the subset or the workflow, so that a
release of QMC_Spin or DMRG_Spin, or of a package they use (TeNPy, numpy, scipy, h5py), that breaks how the suite
plans with or runs them shows up within a week. GitHub turns a scheduled workflow off after 60 days without a commit
to the repository; the weekly run then needs turning on again (Actions tab, "Enable workflow") or a new commit.

Before 1.0.2 was released, the workflow's own steps were run on a 4-core Linux machine with Python 3.12 (numpy
2.5.5, scipy 1.18.1, TeNPy 1.1.1 as pip resolved them on 2026-12-11): all 27 expected verdicts, no FAIL or
DISAGREE, tier 0 in about 2 minutes and the whole job in about 4. That run also found the relative-folder bug fixed
in 1.0.2 (CHANGELOG), which the workflow now guards against by calling tier 0 with a relative output folder.
