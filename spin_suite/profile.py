"""The cluster profile: where each code's environment lives, and how to enter it (docs/profile.example.toml).

The profile is a TOML file kept outside this package, because it holds machine detail (module lines, environment
paths) that the package itself never carries. It is found at, in order:
  1. the path given to ``load(path)`` (``spin-suite --profile PATH``);
  2. ``$SPIN_SUITE_PROFILE``;
  3. ``~/.config/spin_suite/profile.toml``.
Without a profile every code runs with ``python`` from the PATH, in the calling shell's environment minus its
Python settings (PYTHONPATH, PYTHONHOME, VIRTUAL_ENV).

    [codes.qmc_suite]
    setup = ["module load python/3.11", "source /path/to/venvs/qmc_suite/bin/activate"]   # shell lines, in order
    python = "python"           # the interpreter, after the setup lines
    login_shell = false         # true: run under ``bash -l`` (a clean login environment, e.g. for module systems)
    timeout_s = 900             # a call that takes longer is an error, not an answer
    [codes.qmc_suite.env]       # extra environment variables, set before the setup lines
    OMP_NUM_THREADS = "1"
    [codes.qmc_suite.pin]       # the frozen build this entry runs (spin_suite.pins checks it; docs/jobs.md)
    commit = "02b8d6f..."       # the code's commit; path/commit_file must start with it
    path = "/path/to/frozen/qmc_suite-02b8d6f"

    [cluster]                   # batch jobs (spin_suite.jobs, ``spin-suite submit``; docs/jobs.md)
    account = "my-account"
    runs_dir = "/path/to/campaigns"
    suite_setup = ["module load python/3.11", "export PYTHONPATH={suite}:/path/to/spin_model"]

Each code is called as a separate process: ``bash -c '<setup lines>; exec <python> -c <probe> <args>'`` in an empty
working folder, so the suite's own Python modules never mix with the code's.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "PYTHONSAFEPATH")


class ProfileError(ValueError):
    """The profile file is malformed."""


@dataclass(frozen=True)
class CodeEnv:
    code: str
    setup: tuple = ()
    python: str = "python"
    login_shell: bool = False
    timeout_s: float = 900.0
    env: dict = field(default_factory=dict)
    pin: dict = field(default_factory=dict)     # the pinned build: commit, path, ... (spin_suite.pins.PIN_KEYS)


@dataclass(frozen=True)
class Profile:
    path: str | None
    codes: dict
    cluster: dict = field(default_factory=dict)  # batch-job settings (spin_suite.jobs.CLUSTER_KEYS)

    def env_for(self, code: str) -> CodeEnv:
        return self.codes.get(code) or CodeEnv(code)


def default_path() -> Path | None:
    p = os.environ.get("SPIN_SUITE_PROFILE")
    if p:
        return Path(p)
    q = Path.home() / ".config" / "spin_suite" / "profile.toml"
    return q if q.exists() else None


def load(path=None) -> Profile:
    p = Path(path) if path else default_path()
    if p is None:
        return Profile(path=None, codes={})
    try:
        doc = tomllib.loads(p.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ProfileError(f"profile {p}: {e}") from None
    return Profile(path=str(p.resolve()), codes=parse(doc, str(p)), cluster=parse_cluster(doc, str(p)))


def parse_cluster(doc: dict, where: str = "profile") -> dict:
    """The ``[cluster]`` table (batch jobs), checked against spin_suite.jobs.CLUSTER_KEYS; {} when absent."""
    from .jobs import CLUSTER_KEYS
    c = doc.get("cluster", {})
    if not isinstance(c, dict):
        raise ProfileError(f"{where}: [cluster] must be a table")
    bad = sorted(set(c) - set(CLUSTER_KEYS))
    if bad:
        raise ProfileError(f"{where}: [cluster] unknown keys {bad} (have {sorted(CLUSTER_KEYS)})")
    for k in ("suite_setup", "sbatch_lines"):
        v = c.get(k, [])
        if isinstance(v, str) or not all(isinstance(x, str) for x in v):
            raise ProfileError(f"{where}: cluster.{k} must be a list of strings")
    return dict(c)


def parse(doc: dict, where: str = "profile") -> dict:
    codes = doc.get("codes", {})
    if not isinstance(codes, dict):
        raise ProfileError(f"{where}: [codes] must be a table")
    out = {}
    allowed = {"setup", "python", "login_shell", "timeout_s", "env", "pin"}
    for name, c in codes.items():
        if not isinstance(c, dict):
            raise ProfileError(f"{where}: [codes.{name}] must be a table")
        bad = sorted(set(c) - allowed)
        if bad:
            raise ProfileError(f"{where}: [codes.{name}] unknown keys {bad} (have {sorted(allowed)})")
        setup = c.get("setup", [])
        if isinstance(setup, str) or not all(isinstance(s, str) for s in setup):
            raise ProfileError(f"{where}: codes.{name}.setup must be a list of shell lines")
        env = c.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
            raise ProfileError(f"{where}: codes.{name}.env must map names to strings")
        t = c.get("timeout_s", 900.0)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
            raise ProfileError(f"{where}: codes.{name}.timeout_s must be a positive number")
        pin = c.get("pin", {})
        if not isinstance(pin, dict):
            raise ProfileError(f"{where}: codes.{name}.pin must be a table")
        from .pins import PIN_KEYS
        badp = sorted(set(pin) - set(PIN_KEYS))
        if badp:
            raise ProfileError(f"{where}: [codes.{name}.pin] unknown keys {badp} (have {sorted(PIN_KEYS)})")
        if pin and not isinstance(pin.get("commit"), str):
            raise ProfileError(f"{where}: codes.{name}.pin needs a commit (a string)")
        out[name] = CodeEnv(code=name, setup=tuple(setup), python=str(c.get("python", "python")),
                            login_shell=bool(c.get("login_shell", False)), timeout_s=float(t), env=dict(env),
                            pin=dict(pin))
    return out


@dataclass(frozen=True)
class CallResult:
    returncode: int
    stdout: str
    stderr: str
    output: str | None          # the text the probe wrote to its output file, None if it wrote none


class CallError(RuntimeError):
    """The code's process failed, timed out, or wrote no answer (the message ends with its stderr)."""


def shell_script(ce: CodeEnv) -> str:
    return "\n".join([*ce.setup, 'exec "$SPIN_SUITE_PY" -c "$SPIN_SUITE_PROBE" "$@"'])


def _env(ce: CodeEnv) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(ce.env)
    return env


def _finish(ce: CodeEnv, r, text) -> CallResult:
    if r.returncode != 0 or text is None:
        tail = "\n".join((r.stderr or "").strip().splitlines()[-12:])
        raise CallError(f"{ce.code}: the call exited with code {r.returncode}"
                        f"{'' if text is not None else ' and wrote no answer'}; stderr ends:\n{tail}")
    return CallResult(r.returncode, r.stdout, r.stderr, text)


def call_python(ce: CodeEnv, probe_source: str, args, workdir: str | None = None, *, cwd: str | None = None,
                timeout_s: float | None = None) -> CallResult:
    """Run ``probe_source`` (Python text) in the code's environment as ``python -c probe out.json *args``; the probe
    writes its answer to out.json (its first argument). Runs in an empty temporary folder (under ``workdir``, else
    $SLURM_TMPDIR), or in ``cwd`` when given (a run folder the caller keeps; out.json is written there)."""
    env = _env(ce)
    env["SPIN_SUITE_PY"] = ce.python
    env["SPIN_SUITE_PROBE"] = probe_source
    limit = timeout_s or ce.timeout_s

    def go(folder):
        out = Path(folder).absolute() / "out.json"     # the probe starts in ``folder``: a relative path would miss it
        argv = ["bash", "-lc" if ce.login_shell else "-c", shell_script(ce), "spin_suite-probe", str(out),
                *[str(a) for a in args]]
        try:
            r = subprocess.run(argv, cwd=folder, env=env, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            raise CallError(f"{ce.code}: no answer within {limit:g} s") from None
        return _finish(ce, r, out.read_text() if out.exists() else None)

    if cwd is not None:
        Path(cwd).mkdir(parents=True, exist_ok=True)
        return go(cwd)
    base = workdir or os.environ.get("SLURM_TMPDIR") or None
    with tempfile.TemporaryDirectory(prefix="spin_suite_", dir=base) as tmp:
        return go(tmp)


def call_shell(ce: CodeEnv, script: str, cwd: str, *, timeout_s: float | None = None) -> CallResult:
    """Run shell lines ``script`` in the code's environment (after its setup lines), in folder ``cwd``. For codes
    run as programs (a command line, a parameter file); output is the script's stdout."""
    limit = timeout_s or ce.timeout_s
    Path(cwd).mkdir(parents=True, exist_ok=True)
    argv = ["bash", "-lc" if ce.login_shell else "-c", "\n".join([*ce.setup, script])]
    try:
        r = subprocess.run(argv, cwd=cwd, env=_env(ce), capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        raise CallError(f"{ce.code}: no answer within {limit:g} s") from None
    return _finish(ce, r, r.stdout)
