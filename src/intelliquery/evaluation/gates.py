"""Minimum scores a run must reach.

`gates.toml` holds one table per mode, mapping a metric to its minimum:

    [offline]                     # --offline: lexical embedder, retrieval only (CI)
    "retrieval.hit_rate" = 0.9

    [models]                      # the configured embedding and chat models
    "answering.fact_recall" = 0.7

A metric the run did not measure (answering, in a retrieval-only run) is skipped
rather than failed.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from intelliquery.evaluation.dataset import DatasetError

MODES = ("offline", "models")


@dataclass(frozen=True)
class GateResult:
    metric: str
    minimum: float
    actual: float | None

    @property
    def skipped(self) -> bool:
        return self.actual is None

    @property
    def passed(self) -> bool:
        return self.actual is None or self.actual >= self.minimum


def load_gates(path: Path, mode: str) -> dict[str, float]:
    if not path.is_file():
        return {}
    try:
        tables = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise DatasetError(f"{path}: {exc}") from None
    unknown = set(tables) - set(MODES)
    if unknown:
        raise DatasetError(f"{path}: unknown mode(s) {', '.join(sorted(unknown))}")
    gates = tables.get(mode, {})
    for metric, minimum in gates.items():
        if isinstance(minimum, bool) or not isinstance(minimum, int | float):
            raise DatasetError(f"{path}: [{mode}] {metric} must be a number")
    return {metric: float(minimum) for metric, minimum in gates.items()}


def check_gates(gates: dict[str, float], metrics: dict[str, float]) -> list[GateResult]:
    return [GateResult(metric, minimum, metrics.get(metric)) for metric, minimum in gates.items()]
