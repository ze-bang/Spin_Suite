# Comparing methods

    spin-suite run MODEL.json --task ground_state --task thermodynamics \
        --params '{"observables": ["energy", "gap"]}' --params '{"temperatures": [0.5, 1, 2]}' --out res --reference
    spin-suite compare res/*.h5 --model MODEL.json --out res/MODEL-compare

`spin-suite run` asks every connected code whether it can do each task (docs/support-1.md), runs every "can" through
the code's adapter in the code's own environment, and writes one result file per code (docs/result-1.md); a
"cannot" is recorded with the code's reasons and never run. `--reference` adds the reference exact diagonalization
(`spin_suite.reference`, built on spin_model's own solver; small clusters only).

`spin-suite compare` groups results by model hash and task, lines up each observable along its axes, and gives
every method's observable a verdict against the exact answer:

| method's estimator | agrees when |
|---|---|
| exact, variational, truncated | max |difference| <= the tolerance of `spin_suite.compare.TOLERANCES` (energy per site 1e-9; levels and gaps 1e-7; correlations 1e-6; DMRG purification thermodynamics 1e-5, heat capacity 1e-4); a variational energy may not lie below the exact one. A truncated estimator that gives an `error` (the change from a partner run: DMRG purification at half the bond dimension, DMRG quench at twice the bond dimension and half the step) is compared within max(tolerance, 2 x that change) (`PARTNER_FACTOR`; it bounds the remaining error when that error is at most 1/1.5 of the partner's) |
| statistical with per-seed samples | Hotelling T^2 test of the per-seed means against the exact values, jointly over the compared points: p >= 1e-4 and every |z| <= 5. A point where every seed gave the same value (no spread, so no error bar: S^zz(q = 0) = 0 in a singlet ground state, for example) is compared as an exact value, within the tolerance of the row above, and left out of the test |
| statistical without samples | every |z| = |difference| / error <= 5 |
| NLCE (an infinite-lattice expansion) | compared with exact diagonalization of the finite cluster only at high temperature, T >= 16 J (J: the largest coupling times S^2), relative 1e-3 in energy, free energy and entropy, 1e-2 in heat capacity; and only on clusters periodic in every direction that need at least 5 of H's terms to wrap around (`NLCE_MIN_WINDING`, `geometry.winding_bound`). Why: a cumulant of H of order m involves connected sets of at most m terms, so a periodic cluster has the infinite lattice's high-temperature series only through the order below that number k, and differs from it at relative order (J/T)^(k-2) in e(T). The first tier-0 run (2026-12-10) showed it: on 3 x 4 square and triangular clusters (k = 3) NLCE differed from the cluster's ED by 0.6-2.7 % at T = 16 J, while its orders 4 and 5 agreed to 6e-4 (square J1-J2 model) |
| a spectrum S(q, omega) | max |difference| <= 2e-3 of the exact spectrum's maximum, the exact one recomputed with the method's own broadening kernel |

"not compared" says why: no exact answer, a degenerate ground state (correlations not unique), outside NLCE's window (low T, or a cluster too small to stand for the infinite lattice).
The output is one table (`.csv`, `.json`) and one figure (`.png`): a panel per task and observable, each method's
values with error bars, the exact answer as a black line. With only the exact answer (no method's result) the table has no rows and no figure is drawn.
