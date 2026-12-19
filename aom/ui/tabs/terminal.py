"""Terminal tab: queues at every counter and lane, waits, and the staffing plan (Scope 8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.widgets import BarChart, Kpi, module_part, scrolled


class TerminalTab(QWidget):
    """Live queues plus the annealed staffing plan."""

    reoptimise_requested = Signal()
    lanes_set = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.counters = BarChart(
            "Check-in counter queues (circular queues)",
            theme.CHART_COUNTERS,
            unit="waiting",
            key="x: counter",
        )
        self.lanes = BarChart(
            "Security lane queues (deques)",
            theme.CHART_LANES,
            unit="waiting",
            key="x: lane, BIZ = business lane",
        )
        self.plan = BarChart(
            "Staffing plan by hour",
            theme.CHART_PLAN,
            unit="security lanes",
            key="bars: lanes open, ticks: check-in counters / 3, lit bar: the hour now",
        )
        self.kpis = {
            k: Kpi(c)
            for k, c in (
                ("checkin", "avg wait at check-in (min)"),
                ("security", "avg wait at security (min)"),
                ("boarded", "boarded"),
                ("missed", "missed"),
                ("risk", "at risk of missing"),
                ("cost", "plan cost J"),
            )
        }
        tiles = QHBoxLayout()
        for widget in self.kpis.values():
            tiles.addWidget(widget)
        self.little = QLabel("-")
        self.little.setObjectName("muted")
        self.little.setWordWrap(True)
        self.alerts = QListWidget()
        rerun = QPushButton("Re-run staffing optimiser from now")
        rerun.clicked.connect(self.reoptimise_requested)
        self.hour = QSpinBox()
        self.hour.setRange(0, 23)
        self.count = QSpinBox()
        self.count.setRange(1, 8)
        apply = QPushButton("Set lanes")
        apply.clicked.connect(lambda: self.lanes_set.emit(self.hour.value(), self.count.value()))
        manual = QHBoxLayout()
        manual.addWidget(QLabel("Hour"))
        manual.addWidget(self.hour)
        manual.addWidget(QLabel("lanes"))
        manual.addWidget(self.count)
        manual.addWidget(apply)
        manual.addStretch(1)
        manual.addWidget(rerun)

        queues = QGroupBox("Queues now")
        q = QVBoxLayout(queues)
        q.addWidget(self.counters)
        q.addWidget(self.lanes)
        q.addWidget(self.little)
        plan = QGroupBox("Staffing plan (simulated annealing)")
        pl = QVBoxLayout(plan)
        pl.addWidget(self.plan)
        pl.addLayout(manual)
        alerts = QGroupBox("Alerts")
        QVBoxLayout(alerts).addWidget(self.alerts)
        right = QVBoxLayout()
        right.addWidget(plan, 2)
        right.addWidget(alerts, 1)
        body = QHBoxLayout()
        body.addWidget(queues, 1)
        body.addLayout(right, 1)
        inner = QWidget()
        stack = QVBoxLayout(inner)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addLayout(tiles)
        stack.addLayout(body, 1)
        inner.setMinimumHeight(430)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scrolled(inner))

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Refresh from a new minute. O(servers + 24)."""
        part = module_part(snapshot, "terminal")
        if not isinstance(part, Mapping) or not part:
            return
        counters: Sequence[int] = part.get("counters", ())
        self.counters.set_data(counters, [str(i + 1) for i in range(len(counters))])
        lanes = list(part.get("lanes", ()))[: int(part.get("open_lanes", 1))]
        lanes.append(int(part.get("priority_lane", 0)))
        self.lanes.set_data(lanes, [str(i + 1) for i in range(len(lanes) - 1)] + ["BIZ"])
        plan: Sequence[int] = part.get("lane_plan", ())
        counter_plan: Sequence[int] = part.get("counter_plan", ())
        self.plan.set_data(
            plan,
            [f"{h:02d}" for h in range(len(plan))],
            [c / 3 for c in counter_plan],
            snapshot.clock // 60,
        )
        states = part.get("states", {})
        assert isinstance(states, Mapping)
        self.kpis["checkin"].set(part.get("avg_wait_check_in"))
        self.kpis["security"].set(part.get("avg_wait_security"))
        self.kpis["boarded"].set(f"{states.get('boarded', 0):,}")
        self.kpis["missed"].set(states.get("missed", 0))
        self.kpis["risk"].set(part.get("at_risk", 0))
        self.kpis["cost"].set(f"{part.get('plan_cost', 0):,.0f}")
        little = part.get("little", {})
        assert isinstance(little, Mapping)
        self.little.setText(
            f"Little's law at security: L = {little.get('L')}, lambda x W = "
            f"{little.get('lambda')} x {little.get('W')} = "
            f"{round(float(little.get('lambda', 0)) * float(little.get('W', 0)), 3)}.  "
            f"Overflow queue: {part.get('overflow', 0)}"
        )
        lines = list(part.get("alerts", ()))
        if [self.alerts.item(i).text() for i in range(self.alerts.count())] != lines:
            self.alerts.clear()
            self.alerts.addItems(lines or ["No alerts: the plan keeps every flight on time."])
