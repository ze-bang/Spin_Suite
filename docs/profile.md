# The profile: where each code's environment is

Spin_Suite never imports a simulation code into its own Python process. It calls each code as a separate process,
inside that code's own environment, through a short probe or runner script:

    bash -c '<setup lines>; exec <python> -c <probe> <args>'      (bash -lc when login_shell = true)

in an empty working folder, with the caller's PYTHONPATH, PYTHONHOME and VIRTUAL_ENV removed. The **profile** is a
TOML file that says, for each code, which setup lines enter its environment. It describes your machine, so it lives
outside the package, and never in a public repository.

## Where the suite finds it

1. `spin-suite --profile PATH ...` (or `profile=` in Python);
2. `$SPIN_SUITE_PROFILE`;
3. `~/.config/spin_suite/profile.toml`.

Without a profile every code is called with `python` from the PATH, in the calling shell's environment minus its
Python settings; that works when every code is installed in the environment you run the suite from.

## One table per code

    [codes.qmc_suite]                 # the code's name, as in `spin-suite plan` (qmc_suite, dmrg_suite,
                                      # QED_NLCE_Spin, Classical_MCMC_Spin)
    setup = ["source $HOME/venvs/qmc/bin/activate"]    # shell lines, in order
    python = "python"                 # the interpreter after the setup lines (default "python")
    login_shell = false               # true: bash -l, a clean login environment (needed for `module` on clusters)
    timeout_s = 900                   # a probe or run that takes longer is an error, not an answer

    [codes.qmc_suite.env]             # extra environment variables, set before the setup lines
    OMP_NUM_THREADS = "1"

What each code needs from its setup lines:

| code | needs |
|---|---|
| `qmc_suite` (QMC_Spin) | `import qmc_suite` works and the `qmc-gsse` program is on the PATH (a pip install gives both); for a build used in place, `QMC_CORE_DIR` (the compiled core) and `QMC_BIN_DIR` (the programs). GFMC ground states also need JAX. |
| `dmrg_suite` (DMRG_Spin) | `import dmrg_suite` works, with the engine its support answer names (TeNPy by default) |
| `QED_NLCE_Spin` | `import qed_nlce` works, with QED_Spin (its cluster solver) and `spin_model` importable |
| `Classical_MCMC_Spin` | `SPIN_SOLVER` set to the `spin_solver` program; MPI available. `SPIN_SUITE_MPIEXEC` replaces `mpiexec` (for example `mpiexec --oversubscribe`) |

`SPIN_SUITE_THREADS` is set by the job writer to a batch job's cores (unset elsewhere); a setup line can pass it on:
`export OMP_NUM_THREADS=${SPIN_SUITE_THREADS:-1}`.

Check a profile with `spin-suite plan MODEL.json --task all`: every code you configured should answer "can" or
"cannot" with reasons; a code whose environment does not start shows the error it printed.

## For clusters: pinned builds and batch jobs

Two optional parts of the profile serve batch campaigns ([jobs.md](jobs.md)):

- `[codes.<code>.pin]`: the one frozen build of the code that this entry runs, by commit and path, with file hashes
  and a fingerprint of its Python environment; `spin-suite pins --check` verifies it and every result file records
  it, with whether it is the release's (`spin-suite manifest`).
- `[cluster]`: the batch system's account and options, where campaign folders go, the lines that enter the suite's
  own environment in a job, the cost cap of one campaign, and a command printed after submitting.

A full template with both is [profile.example.toml](profile.example.toml); the worked example's laptop profile is
[examples/square_heisenberg/profile.example.toml](../examples/square_heisenberg/profile.example.toml).
