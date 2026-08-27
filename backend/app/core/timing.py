"""
Stage timer used by every pipeline component so per-stage latency can be
logged consistently and shown on the Failure Analysis / Evaluation
dashboards (Features 14, 18 in the spec).

Usage:

    from backend.app.core.timing import StageTimer

    timer = StageTimer()
    with timer.stage("embedding"):
        ... do embedding work ...
    with timer.stage("retrieval"):
        ... do retrieval work ...

    timer.as_dict()
    # {"embedding": 0.042, "retrieval": 0.118, "total": 0.160}
"""

from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    def __init__(self) -> None:
        self._durations: dict[str, float] = {}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self._durations[name] = time.perf_counter() - start

    def as_dict(self) -> dict[str, float]:
        out = dict(self._durations)
        out["total"] = time.perf_counter() - self._start
        return out
