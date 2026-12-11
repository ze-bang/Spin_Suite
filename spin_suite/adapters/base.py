"""The adapter contract: one adapter per code turns (model, task) into that code's input, runs the code, and reads
its answers back into the suite's formats (docs/adapters.md).

- ``support(ref, profile)``: the code's support/1 answer (stage U1).
- ``run_task(req, task, profile)``: run one task the code said it can do, in the code's own environment, as a
  separate process, in the run folder ``req.workdir``; return a ``suite.result/1`` Point. It is ``prepare`` (write the
  code's input), the call, and ``read`` (turn the code's own output into the vocabulary's quantities) in one; each
  adapter keeps its ``read`` a pure function of the code's output so that it is unit-tested without the code.

An adapter never imports its code into the suite's process, and never recomputes physics: every number comes from
the code's own output. It may change units and normalisation (a total energy divided by N), and form a Fourier sum
of correlations the code computed (said in the observable's note)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .. import profile as prof
from ..model import ModelRef


class NotAnswering(Exception):
    """The code gives no support/1 answer yet: neither "can" nor "cannot". The message says why and what will
    change it."""


class AdapterError(RuntimeError):
    """The code was asked and failed to answer (its environment is missing, the call crashed or timed out). Not an
    answer: the planner shows the error and never reads it as "cannot"."""


class NotRun(RuntimeError):
    """The code can do the task, but this adapter does not pass that part of the task to it yet (named in the
    message). Recorded as "not run, adapter limitation", never as the code's "cannot"."""


@dataclass
class RunRequest:
    """What an adapter needs to run tasks: the model, the code's support/1 answer (which engine per task), a run
    folder to keep, and code-specific options that override the adapter's defaults."""
    ref: ModelRef
    answer: object                      # spin_suite.support.SupportAnswer
    workdir: Path
    options: dict = field(default_factory=dict)

    def opt(self, key, default):
        return self.options.get(key, default)


class Adapter:
    code = ""            # the code's name, as in its support/1 answer
    method = ""          # the method family, as the planner prints it
    probe = None         # file name of the probe in adapters/probes/, run in the code's environment

    @property
    def label(self) -> str:
        return f"{self.method} ({self.code})"

    def support(self, ref: ModelRef, profile: prof.Profile) -> dict:
        """The code's support/1 answer for the model (a dict, checked by the planner), or NotAnswering, or
        AdapterError."""
        raise NotImplementedError

    runner = None        # file name of the runner in adapters/runners/, run in the code's environment

    def run_task(self, req: RunRequest, task, profile: prof.Profile):
        """One task the code said it can do: a suite.result/1 Point (AdapterError, NotRun)."""
        raise NotRun(f"{self.code}: this adapter runs no task yet")

    def run_environment(self, profile: prof.Profile) -> dict:
        """How the code ran, for the result file: the profile entry (setup lines, interpreter)."""
        from .. import manifest
        ce = profile.env_for(self.code)
        env = {"profile": profile.path, "setup": list(ce.setup), "python": ce.python,
               "login_shell": ce.login_shell}
        if ce.pin:
            env["pin"] = {k: v for k, v in ce.pin.items() if k in ("commit", "version", "path", "deps")}
        env["release_match"] = manifest.release_match(profile, self.code)
        return env

    def runner_source(self) -> str:
        return resources.files("spin_suite.adapters").joinpath("runners", self.runner).read_text()

    def call_runner(self, req: RunRequest, task, profile: prof.Profile, request: dict, folder: str,
                    timeout_s: float | None = None) -> dict:
        """Run this adapter's runner in the code's environment, in ``req.workdir/folder``, on ``request`` (written
        to request.json there); the runner's JSON record (out.json) as a dict. The folder is made absolute: the runner
        starts inside it, so a relative run folder (``spin-suite run --out out/x``) would name its request twice."""
        d = Path(req.workdir).absolute() / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "request.json").write_text(json.dumps(request, indent=1, default=str))
        ce = profile.env_for(self.code)
        try:
            r = prof.call_python(ce, self.runner_source(), [str(d / "request.json")], cwd=str(d),
                                 timeout_s=timeout_s)
        except prof.CallError as e:
            raise AdapterError(str(e)) from None
        (d / "stderr.txt").write_text(r.stderr[-20000:])
        try:
            return json.loads(r.output)
        except json.JSONDecodeError as e:
            raise AdapterError(f"{self.code}: the runner's record is not JSON ({e})") from None

    # ---- helpers ----
    def probe_source(self) -> str:
        return resources.files("spin_suite.adapters").joinpath("probes", self.probe).read_text()

    def call_probe(self, ref: ModelRef, profile: prof.Profile) -> dict:
        """Run this adapter's probe in the code's environment on the model; its JSON answer as a dict."""
        ce = profile.env_for(self.code)
        try:
            r = prof.call_python(ce, self.probe_source(), [ref.path, json.dumps(ref.cluster)])
        except prof.CallError as e:
            raise AdapterError(str(e)) from None
        try:
            return json.loads(r.output)
        except json.JSONDecodeError as e:
            raise AdapterError(f"{self.code}: the probe's answer is not JSON ({e})") from None
