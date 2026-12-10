"""Codes that do not answer support/1 yet. Each one's adapter says so (neither "can" nor "cannot") and names the
work that gives the code its own answer. When that work is released, the code gets a real adapter here."""
from __future__ import annotations

from .base import Adapter, NotAnswering

PENDING = {
    # code: (method, the work that adds the code's native support/1 answer)
    "QED_Spin": ("ED", "QED_Spin's support/1 answer (qed.support), in a release after 0.7.1"),
}


class PendingAdapter(Adapter):
    def __init__(self, code: str):
        self.code = code
        self.method, self.work_item = PENDING[code]

    def support(self, ref, profile):
        raise NotAnswering(f"{self.code} does not answer support/1 yet (neither can nor cannot); "
                           f"its answer comes with {self.work_item}")
