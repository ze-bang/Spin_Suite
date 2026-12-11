# Adapters: what each code runs

An adapter turns a task into the code's own input, runs the code in its own environment (a separate process, set
up by the cluster profile), and reads the code's own output back into the vocabulary (docs/observables.md). It never
recomputes physics: every number is the code's. It may change units and normalisation (a total energy divided by N),
and may form a Fourier sum of correlations the code computed (said in the observable's note).

Each adapter's settings have defaults for small clusters; every one can be overridden
(`spin-suite run ... --option dmrg_suite.chi=512`). A part of a task the adapter does not pass to the code yet is
reported as "not run (adapter limitation)", never as the code's "cannot".

## dmrg_suite (DMRG)
The support answer is dmrg_suite's own (`spinmodel.support_answer`, main 2147f15 and later), passed on unchanged; the
runs use the same build of the code.

| task | what runs | observables | limits of this adapter |
|---|---|---|---|
| ground_state | `run.ground_state` (TeNPy unless the support answer names another backend), bond dimension ramp to `chi` (256), `final_sweeps` (6) sweeps at the end; in the task's S^z sector, or without symmetry when none is given; `run.excited` (2 states) for the gap, re-run with twice the final sweeps (at most `sweep_rounds` = 3 runs) until the last two sweeps of both states agree to 1e-10 | energy per site (variational), gap, <S^z_i S^z_j> and <S_i . S_j> (TeNPy's correlation functions), S(q), magnetization | S^z sectors only; correlations need TeNPy |
| spectrum | `run.excited` per S^z sector, `levels` states each, re-run with twice the final sweeps until every state's last two sweeps agree to 1e-10 (at most `sweep_rounds` = 3 runs); validated only if they do | level energies, sector gaps | S^z sectors only |
| thermodynamics | `thermal.cool` (purification; dmrg_suite's own choice of TEBD or TDVP), step `thermal_dt` (0.025) in beta/2, bond dimension `evo_chi` (256), and a partner run at `evo_chi` x `thermal_partner` (0.5) | e, c, s, f, m^z per site; `error` = the change from the partner (estimator "truncated") | no susceptibility; METTS is not run |
| dynamics | ground state, then `dynamics.correlator` with coefficients exp(-i q.r_j)/sqrt(N) and `spectrum_from_time` (Gaussian window, t up to `t_max` = 20, sigma_t = t_max/5, so a Gaussian broadening of width 5/t_max) | S^zz(q, omega) | T = 0, the zz component, wavevectors whose phases are real |
| quench | `evolve.certify` from the product state: the run and a partner at chi x 2, dt / 2; TEBD (order 4, dt 0.05) whenever dmrg_suite says TEBD can, since two-site TDVP from a product state cannot grow the bond dimension across a term between sites far apart in the MPS order (a ring's closing bond) and so misses it; TDVP otherwise | <S^z_i(t)>, and <S^z_i(t) S^z_j(0)> = m_j <S^z_i(t)> (S^z_j's eigenvalue m_j on the product start) | A = B = S^z, product starts; `error` = the change from the partner |

Known failure of dmrg_suite 2147f15 (the code's, not the adapter's): on a model of 2 sites its support answer names
TeNPy for ground_state and spectrum, and TeNPy's two-site DMRG then stops (it needs more than 2 sites). Tier 0 lists it
in `validation/tier0/known_issues.json`.
A second, in dmrg_suite 2147f15 too: an excited state can fail to converge at an exact bond dimension (no discarded
weight). On the 3 x 4 periodic ring-exchange cluster the second level of the S^z = 0 sector still changes by ~1e-4 per
sweep after 24 to 96 final sweeps and ends 2e-5 to 3e-4 above the exact level, differently on every run. The adapter
marks such a point not converged (validation status unvalidated); tier 0 lists it in `known_issues.json` as kind
"disagree", which excuses the disagreement only while the point carries that mark.

Purification is exact when the model's Hilbert-space dimension is at most `evo_chi` (256: 8 spins 1/2); on larger 2D
clusters it is truncated, and the change from the partner run can understate the error (tier 0 round 3: 12-site 2D
clusters at bond dimension 128 differed from exact diagonalization by up to 4e-2 in energy per site, beyond twice the
change from bond dimension 64). Tier 0 checks DMRG thermodynamics on 2D models on open clusters of 6-8 sites.

## qmc_suite (quantum Monte Carlo)
| task | what runs | observables | limits of this adapter |
|---|---|---|---|
| thermodynamics | `qmc-gsse` at the task's temperatures, once per seed (`seeds` = 8, `sweeps` = 50000, `therm` = 10000) | e, c, chi_zz, m^z per site: the mean over seeds, its standard error, and the per-seed means (for the joint test) | no entropy or free energy |
| spectrum | `qmc-gsse sectors=` at temperature `spectrum_T` (0.25) | the thermal energy inside each total-S^z sector, as an estimate of its lowest level (level 0 only) | S^z sectors only |
| ground_state | GFMC when the support answer names it (sign-free, exact), else `qmc-gsse` at `gs_T` (0.02), which must lie well below the cluster's gap Delta (a level Delta up keeps a weight of about exp(-Delta/gs_T); the 12-site Ising ring at its critical field has Delta = 0.033 J, so tier 0 runs it at gs_T = 0.005); option `ground_engine` = "qmc-gsse" runs qmc-gsse instead when the answer lets it | energy per site; with qmc-gsse, S^zz(q) at wavevectors whose phases exp(i q.r_j) are all +-1: q uniform from qmc-gsse's M2 = <M^2>/N, one staggered q per run from Ms2 = <M_s^2>/N (`pattern=file:` with s_j = +-1) | GFMC: the S^z = 0 sector of an S^z-conserving model, no fixed-node runs; S^zz(q) only without a sector, at most one staggering pattern per run |

## QED_NLCE_Spin (linked-cluster expansion)
| task | what runs | observables | limits of this adapter |
|---|---|---|---|
| thermodynamics | `qed_nlce.spinmodel.run.run` with the support answer's expansion (site), to `max_order` (5) | e, c, s, f per site of the infinite lattice: the partial sum at the last order, with the change from the previous order as `error`; Euler and Wynn resummations in the convergence record | none (the code gives no susceptibility) |

## Classical_MCMC_Spin (classical Monte Carlo and spin dynamics)
| task | what runs | observables | limits of this adapter |
|---|---|---|---|
| ground_state | `spin_solver` simulated annealing (`trials` = 4) on the model's explicit form, and the energies of fixed random configurations (zero annealing steps) | classical energy per site and the configuration of the best trial | |
| thermodynamics, classical_order | `spin_solver` parallel tempering, one replica per temperature (the task's temperatures must form a geometric ladder) | classical energy and heat capacity per site; the ordering temperature at the heat-capacity peak | no energy barriers |
| dynamics | `spin_solver` molecular dynamics with the dynamical structure factor, at the task's temperature (a small one when it is 0) | classical S(q, omega) on the code's own frequency grid | components zz, xx, yy, total; models without local frames |
