"""spin_suite: one front door to every simulation method for quantum spin models.

    from spin_suite import tasks
    from spin_suite.plan import plan
    task = tasks.make("thermodynamics", temperatures=[0.5, 1.0])
    p = plan("model.json", task)           # ask every connected code whether it can, and why not
    print(p.table())                       # method, can or cannot, engine, approximation, reasons, cost
    p.to_dict()                            # the same as JSON (spin_suite.plan/1)

A model is a ``spin_model/1`` file (github.com/ze-bang/spin_model). Each code answers with a ``support/1`` document
(``spin_suite.support``, schema ``schemas/support-1.json``). Adapters (``spin_suite.adapters``) ask each code in its
own environment, as a separate process; where a code's environment lives is set in a cluster profile kept outside
this package (``spin_suite.profile``, template ``docs/profile.example.toml``).

Running and comparing:

    from spin_suite import runs, compare
    rep = runs.run("model.json", [task], "results/", reference=True)    # one suite.result/1 file per code
    compare.compare(["results/model-dmrg_suite.h5", "results/model-reference.h5"]).table()

Results use one vocabulary (``spin_suite.observables``, docs/observables.md) and one file format
(``spin_suite.result``, ``suite.result/1``, docs/result-1.md).

Running at scale: ``spin-suite submit CAMPAIGN.toml`` writes and submits batch jobs from the cluster
profile (``spin_suite.jobs``); each code runs one pinned build (``spin_suite.pins``); the release manifest
(``spin_suite/manifest.toml``) lists the code versions tested together; ``spin_suite.crosscheck`` compares methods
with each other beyond exact diagonalization (docs/jobs.md, docs/tier1.md). A worked example, from one model file to one comparison
figure: examples/square_heisenberg.
"""
from __future__ import annotations

__version__ = "1.0.0"

from . import observables, plan, result, support, tasks  # noqa: E402  (modules; the planner is spin_suite.plan.plan)

__all__ = ["__version__", "tasks", "support", "plan", "observables", "result"]
