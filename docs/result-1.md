# suite.result/1: the result file

One file per run: one code (or the reference) on one model, any number of points. HDF5 (`.h5`, needs h5py), or its
JSON form (`.json`), which is also how a code's environment hands results to the suite. Schema of the JSON form:
`spin_suite/schemas/suite-result-1.json`; reader and writer: `spin_suite.result` (`read`, `Result.write`).

| part | holds |
|---|---|
| `schema`, `created` | "suite.result/1"; the time written (UTC) |
| `suite` | the suite's version and commit |
| `model` | the model hash (spin_model's SHA-256 of the canonical explicit form, with the run's cluster), spin_model's version and commit, name, N (sites), S per site, the cluster that replaced the file's (or null), the file name |
| `run` | method, code, the code's version and commit, its environment (the profile entry it ran in), host, batch job, wall time; `refused` (each task the code said it cannot do, with its reasons), `not_run` (adapter limitations), `failed` |
| `positions` | N x 3 site positions (Cartesian, the lattice's units), when the model has a lattice |
| `points[]` | one answered request each: `task` ({"task", "params"}, spin_suite.tasks), `engine`, `approximation` (what a "can" gives up), `parameters` (the code's own inputs), `convergence` (the code's own record: sweeps, bond dimensions, seeds, flags), `validation`, `observables[]` |
| `validation` | {"status": "validated", "how": ...} (an exact limit reproduced, a symmetry or sum rule, or convergence in the controlling parameter, with the numbers) or {"status": "unvalidated", "why_not": ...} |
| `observables[]` | `name` (docs/observables.md), `component`, `units`, `estimator` ({"kind", "control"}), `axes` (ordered: name and coordinates), `value`, `error`, `samples` (per-seed or per-bin means, statistical only), `note` |

HDF5 layout: root attributes `schema`, `created`, and `suite`, `model`, `run` as JSON text; dataset
`/model/positions`; one group `/points/pNNNN` per point (attributes `label`, `engine`, `approximation`, and `task`,
`parameters`, `convergence`, `validation` as JSON text), and in it one group `oNNN` per observable (attributes `name`,
`units`, `component`, `note`, `estimator`, `axes`; datasets `value`, `error`, `samples`, `axis_<name>`). Many points
go into one file, never one file per point.

The reader refuses (never repairs) a file with a field missing, an observable or unit outside the vocabulary, an
axis the quantity does not have, a shape that does not match the axes, a quantity that does not belong to the
point's task, or a validation status without its "how" or "why not".
