"""Shared helpers for the experiments: seeds, timing, mean and spread, saving.

Every experiment runs headless over at least five seeds (Scope 10.1) and saves
its raw rows as CSV (git-ignored) and a summary that the report quotes.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

RESULTS = Path("experiments/results")
SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)


def timed(function: Callable[[], Any]) -> tuple[Any, float]:
    """(result, seconds) of one call. O(call)."""
    start = time.perf_counter()
    out = function()
    return out, time.perf_counter() - start


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for one value). O(n)."""
    if not values:
        return math.nan, math.nan
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, math.sqrt(var)


def summarise(
    rows: Iterable[dict[str, Any]], by: Sequence[str], fields: Sequence[str]
) -> list[dict[str, Any]]:
    """Group rows by ``by`` and give mean and sd of each field. O(n)."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row)
    out = []
    for key, members in groups.items():
        record: dict[str, Any] = dict(zip(by, key, strict=True))
        record["runs"] = len(members)
        for name in fields:
            m, s = mean_sd([float(r[name]) for r in members])
            record[name] = round(m, 6)
            record[f"{name}_sd"] = round(s, 6)
        out.append(record)
    return out


def save(
    name: str, rows: list[dict[str, Any]], summary: list[dict[str, Any]], out: Path = RESULTS
) -> None:
    """Raw rows to CSV and the summary to JSON. O(n)."""
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2))


def figure(name: str, out: Path = RESULTS) -> Any:
    """A new matplotlib figure and axes (Agg backend). O(1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.name = name  # type: ignore[attr-defined]
    return fig, ax


def finish(fig: Any, name: str, out: Path = RESULTS) -> None:
    """Save and close a figure. O(1)."""
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
