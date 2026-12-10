# Running at scale: campaigns, pinned builds and the release manifest

## A campaign in one command

    spin-suite submit CAMPAIGN.toml              # write the batch scripts; print the jobs, their resources and cost
    spin-suite submit CAMPAIGN.toml --submit     # and submit them; print the command that registers the batch

A campaign file names models, runs, and optionally a gate job, an after job and cross-method checks
(`spin_suite/jobs.py` documents every key; `validation/tier1/tier1.toml` is a full example):

| table | what it holds |
|---|---|
| `[campaign]` | `name` (the folder is `<runs_dir>/<name>-<suite commit>`), `description`, `defaults` (cpus, mem, time), `array` (true: runs asking the same resources share one job array) |
| `[models]` | short names for model files: `"example:NAME"` (a spin_model example) or a path relative to the campaign file |
| `[[runs]]` | `id`, `model`, `cluster`, `codes`, `tasks` (`[{task, params}]`), `options` (`{code: {option: value}}`), `cpus`, `mem`, `time`, `smoke` (a small cluster, options or tasks for the gate), `note` |
| `[gate]` | runs first; every run waits for it to succeed (`afterok`, cancelled otherwise): the unit tests, `spin-suite pins --check --freeze` for every code the runs use, and every run once on its smoke cluster |
| `[after]` | runs when every other job has ended, whatever the outcome (`afterany`): `command` (`{suite}`, `{campaign_dir}`), then packs the logs into one tarball |
| `[[checks]]` | cross-method checks, fixed before the runs (docs/tier1.md, `spin_suite/crosscheck.py`) |

A smoke run checks that a run goes through end to end, not that it converges: give a DMRG ground state or spectrum at least the exact bond dimension of its smoke cluster ((2S + 1)^floor(N/2), 64 for 12 spins 1/2). Below it the final sweep truncates, and TeNPy 1.1 stops a ground-state search whose final sweep discards more than 1e-4, so the gate would fail on the smoke setting.

Each run is one batch job (one code per run is the usual choice: each method gets the resources it needs) that runs
`spin-suite campaign-run <campaign_dir>/spec.json --id <run>`: `spin_suite.runs.run` on the run's model, cluster,
tasks, codes and options. It writes into `<campaign_dir>/results/<run>/` one `suite.result/1` file per code
(`<run>-<code>.h5`), the run report (`<run>.json`: what ran, what was refused, what failed) and each code's work folder
packed into one tarball, so that a run leaves a handful of files (clusters limit file counts).

Every job script checks that the suite checkout is still at the commit the campaign was written for, with no tracked
changes, and refuses to run otherwise: a campaign records one suite commit. `SPIN_SUITE_THREADS` is set to the job's
cores; a profile's setup lines pass it to the code (`OMP_NUM_THREADS=${SPIN_SUITE_THREADS:-1}`).

`--submit` refuses when a code the runs use has no pinned build in the profile, or when the campaign could bill more
than the profile's `max_core_hours` (the sum over jobs of max(cores, memory / `mem_per_core_gb`) x the time limit;
`--max-core-hours` raises it, after asking whoever pays). It strips the variables of an enclosing batch job
(`SLURM_*`, ...) before calling sbatch, so it can itself run inside a short interactive job.

## The cluster profile's `[cluster]` table

Machine detail stays out of this package; the job writer reads it from the profile (`docs/profile.example.toml`):

| key | meaning |
|---|---|
| `account`, `partition`, `sbatch_lines` | `#SBATCH` lines of every job |
| `runs_dir` | where campaign folders go |
| `suite_setup` | shell lines that enter the suite's own environment (`{suite}` = the suite checkout) |
| `mem_per_core_gb`, `max_core_hours` | the cost estimate and its cap |
| `register` | a command printed after `--submit`, with `{campaign}`, `{job_ids}` (space separated), `{job_ids_csv}`; never run |

## Pinned builds

Each code's profile entry names the one frozen build it runs, in `[codes.<code>.pin]` (`spin_suite/pins.py`): its
`commit` and `version`, its `path`, a `commit_file` under the path that names the commit (`"git"` for a checkout),
optional `files` with their sha256, `deps` (other frozen builds it runs on, each with path, commit and commit file),
and `freeze_sha256`, the sha256 of `python -m pip freeze --all | LC_ALL=C sort` in the code's environment (for a
Python environment the build does not own; `freeze = false` for a code without one).

    spin-suite pins --check            # paths, commit files, file hashes and dependencies
    spin-suite pins --check --freeze   # and the environment fingerprint (runs pip in each code's environment:
                                       # inside a batch job or a short interactive job only)

Each result file records the pin it ran under (`run.environment.pin`) and whether it is the release's
(`run.environment.release_match`).

## The release manifest

`spin_suite/manifest.toml` lists the code versions and commits that pass the shared test together, with the result of
each tier. A suite release is that list; each code keeps its own repository and release pace.

    spin-suite manifest                # the list, and how the profile's pins compare
    spin-suite manifest --check        # exit 1 unless every pinned code is the release's commit

The manifest's `status` is `candidate` until every tier has passed with exactly those commits (then `release`).
