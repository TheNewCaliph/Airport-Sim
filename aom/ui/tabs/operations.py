"""Operations tab: the live gate chart, conflicts and the day's KPIs (Scope 8.1).

Each row is a gate and each bar a turn. Delayed turns are amber, turns M4
thinks are at risk have an orange edge, and the flights the last repair moved
are green. Drag a bar onto another gate to ask M2 to move it (validated, and
undoable with the Undo button).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.widgets import Kpi, module_part

ROW = 17
LABEL = 44
WINDOW_BEFORE = 30
WINDOW_AFTER = 330


class GateChart(QWidget):
    """Gates x time, drawn from the gate module's plan."""

    move_requested = Signal(str, str)  # flight id, gate id

    def __init__(self) -> None:
        super().__init__()
        self.plan: Mapping[str, Any] = {}
        self.gates: list[str] = []
        self.now = 0
        self.moved: set[str] = set()
        self.delayed: set[str] = set()
        self.clashing: set[str] = set()
        self._bars: list[tuple[QRectF, str, str]] = []  # rect, first flight id, gate
        self._drag: tuple[str, str, float] | None = None
        self._drag_y = 0.0
        self.setMouseTracking(True)

    def set_data(self, snapshot: Snapshot, gates: list[str]) -> None:
        """Take this minute's plan. O(turns)."""
        part = module_part(snapshot, "gates")
        assert isinstance(part, Mapping)
        self.plan = part.get("plan", {})
        self.moved = set(part.get("moved", ()))
        self.clashing = {str(c["turn"]) for c in part.get("conflicts", ())}
        self.delayed = {f.flight_id for f in snapshot.flights if f.delay >= 15}
        self.gates = gates
        self.now = snapshot.clock
        self.setMinimumHeight(ROW * (len(gates) + 2))
        self.update()

    def _x(self, minute: float) -> float:
        span = WINDOW_BEFORE + WINDOW_AFTER
        return LABEL + (self.width() - LABEL - 6) * (minute - self.now + WINDOW_BEFORE) / span

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.colour(theme.PANEL))
        font = QFont()
        font.setPointSizeF(7)
        p.setFont(font)
        top = ROW
        start = (self.now - WINDOW_BEFORE) // 60 * 60
        for minute in range(start, self.now + WINDOW_AFTER + 60, 60):
            x = self._x(minute)
            if x < LABEL:
                continue
            p.setPen(QPen(theme.colour(theme.LINE), 1))
            p.drawLine(QPointF(x, top), QPointF(x, self.height()))
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QPointF(x + 2, 11), theme.clock(minute))
        self._bars = []
        for row, gate in enumerate(self.gates):
            y = top + row * ROW
            if row % 2:
                p.fillRect(QRectF(0, y, self.width(), ROW), theme.colour(theme.STRIPE))
            p.setPen(theme.colour(theme.INK))
            p.drawText(QRectF(4, y, LABEL - 6, ROW), Qt.AlignmentFlag.AlignVCenter, gate)
            for turn in self.plan.get(gate, ()):
                x0 = max(self._x(turn["start"]), LABEL)
                x1 = self._x(turn["end"])
                if x1 < LABEL:
                    continue
                flights = list(turn["flights"])
                rect = QRectF(x0, y + 2, max(3.0, x1 - x0), ROW - 4)
                fill = theme.ACCENT
                if turn["turn"] in self.clashing:
                    fill = theme.BAD
                elif any(f in self.moved for f in flights):
                    fill = theme.GOOD
                elif any(f in self.delayed for f in flights):
                    fill = theme.WARN
                p.setBrush(theme.colour(fill, 150 if turn["locked"] else 220))
                edge = theme.AT_RISK if turn["at_risk"] else theme.BAR_EDGE
                p.setPen(QPen(theme.colour(edge), 1.6 if turn["at_risk"] else 0.6))
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(theme.colour(theme.ON_FILL))
                p.drawText(
                    rect.adjusted(3, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, " ".join(flights)
                )
                self._bars.append((rect, flights[0], gate))
        x = self._x(self.now)
        p.setPen(QPen(theme.colour(theme.BAD), 1.5))
        p.drawLine(QPointF(x, top), QPointF(x, self.height()))
        if self._drag is not None:
            p.setPen(QPen(theme.colour(theme.INK), 1, Qt.PenStyle.DashLine))
            row = int((self._drag_y - top) // ROW)
            if 0 <= row < len(self.gates):  # only outline a row that exists
                p.drawRect(QRectF(LABEL, top + row * ROW, self.width() - LABEL, ROW))
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        for rect, flight, gate in self._bars:
            if rect.contains(event.position()):
                self._drag = (flight, gate, event.position().y())
                self._drag_y = event.position().y()
                return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        if self._drag is not None:
            self._drag_y = event.position().y()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        if self._drag is None:
            return
        flight, gate, _ = self._drag
        self._drag = None
        row = int((event.position().y() - ROW) // ROW)
        if 0 <= row < len(self.gates) and self.gates[row] != gate:
            self.move_requested.emit(flight, self.gates[row])
        self.update()


class OperationsTab(QWidget):
    """Gate chart on the left, KPIs, conflicts and repair statistics on the right."""

    move_requested = Signal(str, str)
    undo_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.chart = GateChart()
        self.chart.move_requested.connect(self.move_requested)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.chart)
        side = QVBoxLayout()
        kpis = QGroupBox("Today")
        grid = QGridLayout(kpis)
        self.kpis = {
            name: Kpi(caption)
            for name, caption in (
                ("departed", "departed"),
                ("arrived", "arrived"),
                ("delayed", "delays"),
                ("cancelled", "cancelled"),
                ("delay_minutes", "delay minutes"),
                ("remote", "on remote stands"),
            )
        }
        for k, widget in enumerate(self.kpis.values()):
            grid.addWidget(widget, k // 2, k % 2)
        side.addWidget(kpis)
        solver = QGroupBox("Gate solver (M2)")
        solver_layout = QVBoxLayout(solver)
        self.solver = QLabel("-")
        self.solver.setWordWrap(True)
        self.solver.setMinimumHeight(54)  # three lines, so none hides behind the button
        solver_layout.addWidget(self.solver)
        undo = QPushButton("Undo last manual move")
        undo.clicked.connect(self.undo_requested)
        solver_layout.addWidget(undo)
        side.addWidget(solver)
        messages = QGroupBox("Conflicts and rejected moves")
        messages_layout = QVBoxLayout(messages)
        self.messages = QListWidget()
        self.messages.setMinimumHeight(90)
        messages_layout.addWidget(self.messages)
        side.addWidget(messages, 1)
        legend = QLabel(
            theme.legend(
                [
                    (theme.ACCENT, "planned"),
                    (theme.WARN, "delayed"),
                    (theme.GOOD, "moved by repair"),
                    (theme.BAD, "clash"),
                ]
            )
            + "<br>Orange edge: M4 expects it to run late. Drag a bar to another gate to move it."
        )
        legend.setObjectName("muted")
        legend.setWordWrap(True)
        legend.setMinimumHeight(legend.sizeHint().height())
        side.addWidget(legend)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll, 3)
        holder = QWidget()
        holder.setLayout(side)
        # The column is scrolled rather than squeezed. Without this, a short
        # window shrinks the panels below the height their text needs and the
        # KPI numbers, the solver's last line and the legend are all sliced.
        column = QScrollArea()
        column.setWidgetResizable(True)
        column.setFrameShape(QScrollArea.Shape.NoFrame)
        column.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        column.setWidget(holder)
        column.setMinimumWidth(300)
        column.setMaximumWidth(348)
        layout.addWidget(column)

    def show_snapshot(self, snapshot: Snapshot, gates: list[str]) -> None:
        """Refresh from a new minute. O(turns)."""
        self.chart.set_data(snapshot, gates)
        for name, widget in self.kpis.items():
            if name in snapshot.metrics:
                widget.set(f"{snapshot.metrics[name]:,}")
        part = module_part(snapshot, "gates")
        assert isinstance(part, Mapping)
        stats = part.get("stats", {})
        assert isinstance(stats, Mapping)
        self.kpis["remote"].set(part.get("remote_turns", 0))
        self.solver.setText(
            f"CSP: {stats.get('nodes', 0):,} nodes, {stats.get('backtracks', 0):,} backtracks, "
            f"{stats.get('pruned', 0):,} values pruned<br>"
            f"Repairs: {stats.get('repairs', 0)} ({stats.get('repair_steps', 0)} min-conflicts "
            "steps), "
            f"re-solves {stats.get('resolves', 0)}, holds {stats.get('holds', 0)}<br>"
            f"Manual moves {stats.get('manual_moves', 0)}, undone {stats.get('undos', 0)}, "
            f"rejected {stats.get('rejected', 0)}, undo depth {part.get('undo_depth', 0)}"
        )
        lines = [f"clash at {c['gate']}: {c['turn']}" for c in part.get("conflicts", ())]
        lines += [f"rejected: {r}" for r in part.get("rejections", ())]
        if [self.messages.item(i).text() for i in range(self.messages.count())] != lines:
            self.messages.clear()
            self.messages.addItems(lines)
