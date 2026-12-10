"""The model as the suite sees it: a ``spin_model/1`` file read by the reference reader, its hash, and its facts
(``spin_model.check`` and ``spin_model.sign_certificate``)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import spin_model


@dataclass(frozen=True)
class ModelRef:
    """What an adapter needs to ask a code about a model: the file (absolute path), the cluster that replaces a
    lattice-form file's own (or None), and the model read by spin_model in the suite's process."""
    path: str
    cluster: dict | None
    model: object

    @property
    def hash(self) -> str:
        return self.model.hash


def load(path, cluster: dict | None = None) -> ModelRef:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"model file {path} not found")
    m = spin_model.load(str(p), cluster)
    return ModelRef(path=str(p), cluster=cluster, model=m)


def provenance() -> dict:
    return {"spin_model_version": spin_model.__version__, "spin_model_commit": spin_model.commit()}


def facts(ref: ModelRef) -> dict:
    """The model's own facts, from spin_model's reference reader: size, spins, boundary, hash, Hermiticity and the
    symmetry hints (``spin_model.report``), and the QMC sign certificate (``spin_model.sign_certificate``). A
    non-Hermitian H is a fact too (every code refuses it); ``check`` would raise, ``report`` records it."""
    m = ref.model
    r = spin_model.report(m)
    try:
        cert = spin_model.sign_certificate(m)
    except Exception as e:  # noqa: BLE001 - a fact we could not establish is recorded, not hidden
        cert = {"sign_free": None, "error": f"{type(e).__name__}: {e}"}
    S = sorted(set(float(s) for s in (r["S"] if isinstance(r["S"], list) else [r["S"]])))
    out = {"name": m.name, "hash": m.hash, "N": int(m.N), "S": S, "bc": r["bc"], "infinite": bool(m.infinite),
           "hermitian": bool(r["hermitian"]), "hermiticity_defects": r["hermiticity_defects"],
           "symmetry_hints": {k: r["hints"][k] for k in ("U1:Sz", "SU2", "real")},
           "n_canonical_terms": r["n_canonical_terms"],
           "sign_certificate": _cert_summary(cert), **provenance()}
    return json.loads(json.dumps(out, default=str))


def _cert_summary(c: dict) -> dict:
    if c.get("sign_free") is None:
        return {"sign_free": None, "error": c.get("error", "")}
    if c["sign_free"]:
        return {"sign_free": True, "gauge": c.get("gauge_text", "")}
    return {"sign_free": False, "why": [k.get("why", "") for k in c.get("carriers", [])][:3]}
