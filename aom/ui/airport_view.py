"""The 2D airport, drawn above every tab.

Runway along the bottom, a taxiway, three terminals with their contact gates
and a row of remote stands. Every aircraft on the field is drawn at the point
its phase (approach, landing, taxi in, at gate, pushback, taxi out, holding,
take-off) and progress put it, so the picture is a pure function of the
snapshot. The sky is tinted by the observed weather.

Landings and take-offs both use the runway from east to west (right to left).
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from aom.engine.snapshot import FlightView, Snapshot
from aom.ui import theme

WIDTH, HEIGHT = 1000.0, 300.0
TAXIWAY_Y = 168.0
RUNWAY_Y = 250.0
EXIT_X = 430.0
HOLD_X = 955.0
TERMINALS = {"A": (70.0, 330.0), "B": (360.0, 620.0), "C": (650.0, 790.0)}
REMOTE = (820.0, 975.0)
LABELS = {"A": "Terminal A  domestic", "B": "Terminal B  international", "C": "C  wide-body"}
STAND_Y = 112.0
Point = tuple[float, float]


def along(path: list[Point], t: float) -> tuple[Point, float]:
    """The point a fraction ``t`` of the way along a polyline, and the heading there. O(len)."""
    lengths = [math.dist(a, b) for a, b in zip(path, path[1:], strict=False)]
    total = sum(lengths) or 1.0
    target = max(0.0, min(1.0, t)) * total
    last = len(lengths) - 1
    for k, length in enumerate(lengths):
        if target <= length or k == last:
            a, b = path[k], path[k + 1]
            f = min(1.0, target / length) if length else 0.0
            point = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
            return point, math.atan2(b[1] - a[1], b[0] - a[0])
        target -= length
    a, b = path[-2], path[-1]
    return b, math.atan2(b[1] - a[1], b[0] - a[0])


class AirportView(QWidget):
    """Paints the airport from the latest snapshot; click an aircraft to select it."""

    flight_clicked = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(220)
        self.snapshot: Snapshot | None = None
        self.gates: list[str] = []
        self.stands: dict[str, Point] = {}
        self.selected: str | None = None
        self._hits: list[tuple[QPointF, str]] = []

    def set_gates(self, gates: list[str]) -> None:
        """Place every gate along its terminal's front, remote stands in their own row. O(g)."""
        self.gates = gates
        groups: dict[str, list[str]] = {}
        for gate in gates:
            groups.setdefault(gate[0], []).append(gate)
        self.stands = {}
        for letter, members in groups.items():
            lo, hi = TERMINALS.get(letter, REMOTE)
            y = STAND_Y if letter in TERMINALS else STAND_Y + 18
            step = (hi - lo) / (len(members) + 1)
            for k, gate in enumerate(members, start=1):
                self.stands[gate] = (lo + step * k, y)
        self.update()

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Redraw for a new minute. O(1) here; painting is O(flights)."""
        self.snapshot = snapshot
        self.update()

    # ------------------------------------------------------------------ geometry

    def stand(self, flight: FlightView) -> Point:
        if flight.gate_id and flight.gate_id in self.stands:
            return self.stands[flight.gate_id]
        return (REMOTE[0] + 20, STAND_Y + 18)

    def position(self, flight: FlightView) -> tuple[Point, float] | None:
        """Where the flight's aircraft is drawn, and its heading. O(1)."""
        gx, gy = self.stand(flight)
        p = flight.progress
        phase = flight.phase
        if phase == "approach":
            return along([(1060.0, 150.0), (940.0, RUNWAY_Y)], p)
        if phase == "landing":
            return along([(940.0, RUNWAY_Y), (EXIT_X, RUNWAY_Y)], p)
        if phase == "taxi_in":
            return along([(EXIT_X, RUNWAY_Y), (EXIT_X, TAXIWAY_Y), (gx, TAXIWAY_Y), (gx, gy)], p)
        if phase == "at_gate":
            return (gx, gy), -math.pi / 2
        if phase == "pushback":
            return along([(gx, gy), (gx, gy + 26)], p)[0], -math.pi / 2
        if phase == "taxi_out":
            return along(
                [(gx, gy + 26), (gx, TAXIWAY_Y), (HOLD_X, TAXIWAY_Y), (HOLD_X, RUNWAY_Y - 16)], p
            )
        if phase == "holding":
            return (HOLD_X, RUNWAY_Y - 16), math.pi / 2
        if phase == "take_off":
            (x, y), _ = along([(HOLD_X, RUNWAY_Y), (40.0, RUNWAY_Y)], p)
            return (x, y - 40 * p * p), math.pi
        return None

    # ------------------------------------------------------------------ painting

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), theme.colour(theme.GRASS))
        scale = min(self.width() / WIDTH, self.height() / HEIGHT)
        dx = (self.width() - WIDTH * scale) / 2
        dy = (self.height() - HEIGHT * scale) / 2
        painter.translate(dx, dy)
        painter.scale(scale, scale)
        self._scale, self._dx, self._dy = scale, dx, dy
        self._ground(painter)
        self._aircraft(painter)
        self._overlay(painter)
        painter.end()

    def _ground(self, p: QPainter) -> None:
        p.fillRect(QRectF(0, 0, WIDTH, HEIGHT), theme.colour(theme.GRASS))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.TARMAC))
        p.drawRect(QRectF(50, 90, 935, 95))  # apron
        p.drawRect(QRectF(EXIT_X - 6, TAXIWAY_Y, 12, RUNWAY_Y - TAXIWAY_Y))
        p.drawRect(QRectF(HOLD_X - 6, TAXIWAY_Y, 12, RUNWAY_Y - TAXIWAY_Y))
        p.setBrush(theme.colour(theme.RUNWAY))
        p.drawRect(QRectF(30, RUNWAY_Y - 11, 950, 22))
        dash = QPen(theme.colour("#ffffff"), 1.6, Qt.PenStyle.DashLine)
        p.setPen(dash)
        p.drawLine(QPointF(45, RUNWAY_Y), QPointF(965, RUNWAY_Y))
        p.setPen(QPen(theme.colour("#f5d90a"), 1.2))
        p.drawLine(QPointF(55, TAXIWAY_Y), QPointF(975, TAXIWAY_Y))
        font = QFont()
        font.setPointSizeF(8)
        p.setFont(font)
        for letter, (lo, hi) in TERMINALS.items():
            p.setPen(QPen(theme.colour("#94a3b8"), 1))
            p.setBrush(theme.colour(theme.TERMINAL))
            p.drawRoundedRect(QRectF(lo, 20, hi - lo, 58), 6, 6)
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QRectF(lo, 22, hi - lo, 20), Qt.AlignmentFlag.AlignCenter, LABELS[letter])
        area = QRectF(REMOTE[0], 80, REMOTE[1] - REMOTE[0], 16)
        p.drawText(area, Qt.AlignmentFlag.AlignCenter, "remote stands")
        busy = set()
        if self.snapshot is not None:
            for f in self.snapshot.flights:
                if f.phase in ("at_gate", "taxi_in", "pushback") and f.gate_id:
                    busy.add(f.gate_id)
        small = QFont()
        small.setPointSizeF(6)
        p.setFont(small)
        for gate, (x, y) in self.stands.items():
            p.setPen(QPen(theme.colour("#64748b"), 0.8))
            if gate[0] in TERMINALS:
                p.drawLine(QPointF(x, 78), QPointF(x, y - 7))  # jet bridge
            p.setBrush(theme.colour("#cbd5e1" if gate in busy else "#e2e8f0"))
            p.drawRect(QRectF(x - 9, y - 9, 18, 18))
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QRectF(x - 12, y + 9, 24, 10), Qt.AlignmentFlag.AlignCenter, gate)

    def _aircraft(self, p: QPainter) -> None:
        self._hits = []
        if self.snapshot is None:
            return
        font = QFont()
        font.setPointSizeF(6.5)
        p.setFont(font)
        for flight in self.snapshot.flights:
            placed = self.position(flight)
            if placed is None:
                continue
            (x, y), heading = placed
            self._hits.append((QPointF(x, y), flight.flight_id))
            if flight.delay >= 15:
                fill = theme.WARN
            elif (flight.delay_probability or 0.0) >= 0.5:
                fill = "#f59e0b"
            else:
                fill = theme.ACCENT if flight.arrival else "#0f766e"
            p.save()
            p.translate(x, y)
            p.rotate(math.degrees(heading))
            p.setPen(QPen(theme.colour("#0f172a"), 0.6))
            p.setBrush(theme.colour(fill))
            p.drawPath(_plane())
            p.restore()
            if flight.flight_id == self.selected:
                p.setPen(QPen(theme.colour(theme.BAD), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(x, y), 11, 11)
            if flight.phase not in ("at_gate",) or flight.flight_id == self.selected:
                p.setPen(theme.colour(theme.INK))
                p.drawText(QPointF(x + 8, y - 6), flight.flight_id)

    def _overlay(self, p: QPainter) -> None:
        if self.snapshot is None:
            p.setPen(theme.colour(theme.MUTED))
            whole = QRectF(0, 0, WIDTH, HEIGHT)
            p.drawText(whole, Qt.AlignmentFlag.AlignCenter, "Building the day...")
            return
        weather = self.snapshot.weather
        if weather == "rain":
            p.fillRect(QRectF(0, 0, WIDTH, HEIGHT), theme.colour("#60a5fa", 28))
        elif weather == "storm":
            p.fillRect(QRectF(0, 0, WIDTH, HEIGHT), theme.colour("#1e293b", 70))
        font = QFont()
        font.setPointSizeF(11)
        font.setBold(True)
        p.setFont(font)
        p.setPen(theme.colour(theme.INK))
        p.setBrush(theme.colour("#ffffff", 220))
        p.drawRoundedRect(QRectF(8, 270, 150, 24), 5, 5)
        p.drawText(
            QRectF(8, 270, 150, 24),
            Qt.AlignmentFlag.AlignCenter,
            f"{theme.clock(self.snapshot.clock)}   {weather}",
        )

    # ------------------------------------------------------------------ input

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        if not self._hits:
            return
        point = event.position()
        x = (point.x() - getattr(self, "_dx", 0.0)) / getattr(self, "_scale", 1.0)
        y = (point.y() - getattr(self, "_dy", 0.0)) / getattr(self, "_scale", 1.0)
        best = min(self._hits, key=lambda h: math.dist((h[0].x(), h[0].y()), (x, y)))
        if math.dist((best[0].x(), best[0].y()), (x, y)) < 14:
            self.selected = best[1]
            self.flight_clicked.emit(best[1])
            self.update()


def _plane() -> QPainterPath:
    """A small aircraft pointing along +x. O(1)."""
    path = QPainterPath()
    path.addPolygon(
        QPolygonF(
            [
                QPointF(9, 0),
                QPointF(2, -2),
                QPointF(0, -8),
                QPointF(-2, -8),
                QPointF(-1, -2),
                QPointF(-6, -1.5),
                QPointF(-8, -4),
                QPointF(-9, -4),
                QPointF(-8, 0),
                QPointF(-9, 4),
                QPointF(-8, 4),
                QPointF(-6, 1.5),
                QPointF(-1, 2),
                QPointF(-2, 8),
                QPointF(0, 8),
                QPointF(2, 2),
            ]
        )
    )
    path.closeSubpath()
    return path
