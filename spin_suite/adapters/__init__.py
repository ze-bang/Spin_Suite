"""Adapters, one per code. ``ADAPTERS`` lists them in the order the planner prints them."""
from __future__ import annotations

from .base import Adapter, AdapterError, NotAnswering, NotRun, RunRequest
from .classical import ClassicalAdapter
from .dmrg import DmrgAdapter
from .nlce import NlceAdapter
from .pending import PENDING, PendingAdapter
from .qmc import QmcAdapter


def all_adapters() -> list:
    """Every connected code: exact diagonalization (not answering yet), linked-cluster expansion, classical Monte
    Carlo, quantum Monte Carlo, DMRG. PEPS joins in a later stage."""
    return [PendingAdapter("QED_Spin"), NlceAdapter(), ClassicalAdapter(), QmcAdapter(), DmrgAdapter()]


def by_code(codes) -> list:
    known = {a.code: a for a in all_adapters()}
    bad = [c for c in codes if c not in known]
    if bad:
        raise ValueError(f"unknown codes {bad}; the suite knows {list(known)}")
    return [known[c] for c in codes]


__all__ = ["Adapter", "AdapterError", "NotAnswering", "NotRun", "RunRequest", "QmcAdapter", "DmrgAdapter",
           "NlceAdapter", "ClassicalAdapter", "PendingAdapter", "PENDING", "all_adapters", "by_code"]
