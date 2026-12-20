"""Rebooking tab: cancellations, rebooked passengers and search statistics (Scope 8.3)."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.widgets import Kpi, fill, module_part, table


class RebookingTab(QWidget):
    """Cancel a flight, choose the search, compare algorithms."""

    cancel_requested = Signal(str)
    algorithm_selected = Signal(str)
    compare_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.victim = QComboBox()
        cancel = QPushButton("Cancel flight")
        cancel.clicked.connect(lambda: self.cancel_requested.emit(self.victim.currentText()))
        self.algorithm = QComboBox()
        self.algorithm.activated.connect(
            lambda _: self.algorithm_selected.emit(self.algorithm.currentText())
        )
        compare = QPushButton("Compare all searches on the last cancellation")
        compare.clicked.connect(self.compare_requested)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Flight:"))
        controls.addWidget(self.victim, 1)
        controls.addWidget(cancel)
        controls.addSpacing(20)
        controls.addWidget(QLabel("Search:"))
        controls.addWidget(self.algorithm)
        controls.addWidget(compare)
        controls.addStretch(1)

        self.kpis = {
            k: Kpi(c)
            for k, c in (
                ("rebooked", "rebooked"),
                ("overnight", "overnight"),
                ("seats", "seats sold"),
                ("cache", "cache hits / misses"),
            )
        }
        tiles = QHBoxLayout()
        for widget in self.kpis.values():
            tiles.addWidget(widget)
        self.cancellations = table(
            ["flight", "time", "passengers", "rebooked", "overnight", "search"]
        )
        self.recent = table(["passenger", "search", "new route", "arrives", "late by (min)"])
        self.stats = table(["search", "runs", "found", "nodes expanded", "generated", "total cost"])
        self.comparison = table(
            ["search", "passengers", "found", "expanded", "generated", "mean cost", "mean legs"]
        )

        left = QVBoxLayout()
        box = QGroupBox("Cancelled flights")
        QVBoxLayout(box).addWidget(self.cancellations)
        left.addWidget(box)
        box = QGroupBox("Most recent rebookings (served most urgent first from our heap)")
        QVBoxLayout(box).addWidget(self.recent)
        left.addWidget(box, 2)
        right = QVBoxLayout()
        box = QGroupBox("Search statistics so far")
        QVBoxLayout(box).addWidget(self.stats)
        right.addWidget(box)
        box = QGroupBox("Same passengers, every algorithm (nothing booked)")
        inner = QVBoxLayout(box)
        inner.addWidget(self.comparison)
        note = QLabel(
            "A* and UCS find the same lowest cost; A* expands fewer nodes. BFS finds the fewest "
            "legs."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        inner.addWidget(note)
        right.addWidget(box)
        body = QHBoxLayout()
        body.addLayout(left, 3)
        body.addLayout(right, 2)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(tiles)
        layout.addLayout(body, 1)

    def set_flights(self, flights: list[str]) -> None:
        """Flights the user may cancel. O(f)."""
        self.victim.clear()
        self.victim.addItems(flights)

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Refresh from a new minute. O(rows)."""
        part = module_part(snapshot, "rebooking")
        assert isinstance(part, Mapping)
        names = list(part.get("algorithms", ()))
        if [self.algorithm.itemText(i) for i in range(self.algorithm.count())] != names:
            self.algorithm.clear()
            self.algorithm.addItems(names)
        self.algorithm.setCurrentText(str(part.get("algorithm", "A*")))
        cache = part.get("cache", {})
        assert isinstance(cache, Mapping)
        self.kpis["rebooked"].set(part.get("rebooked", 0))
        self.kpis["overnight"].set(part.get("overnight", 0))
        self.kpis["seats"].set(part.get("seats_sold", 0))
        self.kpis["cache"].set(f"{cache.get('hits', 0)} / {cache.get('misses', 0)}")
        fill(
            self.cancellations,
            [
                [
                    c["flight"],
                    theme.clock(c["time"]),
                    c["passengers"],
                    c["rebooked"],
                    c["overnight"],
                    c["algorithm"],
                ]
                for c in part.get("cancellations", ())
            ],
        )
        fill(
            self.recent,
            [
                [
                    r["pnr"],
                    r["algorithm"],
                    " > ".join(r["flights"]) or "overnight",
                    None if r["arrival"] is None else _when(r["arrival"]),
                    r["lateness"],
                ]
                for r in reversed(part.get("recent", ()))
            ],
        )
        fill(
            self.stats,
            [
                [s["name"], s["runs"], s["found"], s["expanded"], s["generated"], s["total_cost"]]
                for s in part.get("stats", ())
            ],
        )
        fill(
            self.comparison,
            [
                [
                    c["algorithm"],
                    c["passengers"],
                    c["found"],
                    c["expanded"],
                    c["generated"],
                    c["mean_cost"],
                    c["mean_legs"],
                ]
                for c in part.get("comparison", ())
            ],
        )


def _when(minute: int) -> str:
    day, rest = divmod(minute, 1440)
    return theme.clock(rest) + ("" if day == 0 else f" +{day}d")
