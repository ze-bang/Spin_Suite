# The planner

    spin-suite plan model.json --task thermodynamics --params '{"temperatures": [0.5, 1.0]}' --json plan.json
    spin-suite plan model.json --task all              # all six tasks
    spin-suite support model.json --code dmrg_suite    # one code's support/1 answer
    spin-suite check-support answer.json               # is it well formed?

The planner reads the model with `spin_model`, records its facts (size, spins, hash, Hermiticity, symmetry hints from
`spin_model.check`, the QMC sign certificate from `spin_model.sign_certificate`), then asks every connected code for
its `support/1` answer (docs/support-1.md). Each code is asked through its adapter, in the code's own environment, as
a separate process (docs/profile.example.toml). It checks every answer against the schema and the model hash, and
prints one table per task:

| column | meaning |
|---|---|
| method (code) | the method family and the code that implements it |
| verdict | `can`, `cannot`, or why there is no verdict: `not answering` (no support/1 yet), `error` (the call failed), `malformed` (the answer broke support/1), `wrong model` (another model's hash) |
| engine | which engine inside the code |
| cost | core-hours and memory, when the code estimates them |
| reasons / approximation | why not, in the code's words; or what a "can" gives up |

With `--json` the same goes to a file (`spin_suite.plan/1`): the task, the model's facts, one row per code and task,
and every code's full answer. The planner runs nothing.

## Connected codes (version 0.2)

| method | code | how it answers |
|---|---|---|
| exact diagonalization | QED_Spin | not yet (its native support/1 answer is being added) |
| linked-cluster expansion | QED_NLCE_Spin | native: `qed_nlce.support(model)` (asked without a maximum order, so that `cost` is null) |
| classical Monte Carlo and spin dynamics | Classical_MCMC_Spin | native: `spin_solver --support FILE` on the explicit form of the model |
| quantum Monte Carlo | qmc_suite | native: `qmc_suite.spinmodel.support_answer(model)` (per task, with each engine's verdict) |
| DMRG | dmrg_suite | adapter of `dmrg_suite.spinmodel.support` (per backend and symmetry) and `dmrg_suite.evolve.support` (per time-evolution method and backend), plus the purification and correction-vector checks |

A native answer is passed on unchanged. The dmrg_suite adapter's only own content is its task table: which of the
code's engines computes which task. Every verdict and reason is the code's, verbatim (kept per engine under
`engines`).

dmrg_suite: ground_state from every backend and symmetry (tenpy, block2, itensors); spectrum from tenpy and block2
(excited states on finite MPS, the excitation ansatz on infinite MPS); thermodynamics from purification (tenpy);
dynamics from real-time evolution (tenpy TDVP and TEBD, itensors TDVP) and the correction vector (DDMRG); quench from
real-time evolution; no classical order.
