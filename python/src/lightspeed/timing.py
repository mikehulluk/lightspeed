from __future__ import annotations

from typing import Protocol, Sequence


class TimingProbeLike(Protocol):
    """Told how long each query took: `log(label, start, fields)` after
    `start()` (an application sends these to its own log)."""

    def start(self) -> float: ...

    def log(self, label: str, start_time: float, fields: Sequence[tuple[str, object]] = ()) -> None: ...
