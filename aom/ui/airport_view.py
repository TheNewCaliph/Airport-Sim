"""The airport, drawn as a tilted isometric diorama above every tab.

Runway along the front, a taxiway, three terminals with their contact gates and
a row of remote stands. Every aircraft on the field is drawn at the point its
phase (approach, landing, taxi in, at gate, pushback, taxi out, holding,
take-off) and progress put it, so the picture is a pure function of the
snapshot. Landings and take-offs both use the runway from east to west.

Positions are worked out on a flat 1000 x 300 plan, exactly as before; only the
painting projects that plan. A ``QTransform`` tilts the plan back and turns it
slightly, which gives the diorama its depth. Heights (terminal walls, jet
bridges, an aircraft's altitude) lift a projected point straight up the screen
by an amount that shrinks with distance, so far things are smaller.

Aircraft are drawn as shapes on that plan (fuselage, swept wings, tailplane,
engines) and projected, so they foreshorten and turn with the field; a tail fin
rising off the fuselage and a shadow on the ground make them read as 3D. In the
air the aircraft is lifted by its altitude while its shadow stays on the
runway, so a landing or a take-off is visible as a climb or a descent.

The static ground (about two hundred lights) is painted once into a cached
pixmap and redrawn only when the widget's size or the gates change.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QResizeEvent,
    QTransform,
)
from PySide6.QtWidgets import QToolTip, QWidget

from aom.engine.snapshot import FlightView, Snapshot
from aom.ui import theme

WIDTH, HEIGHT = 1000.0, 300.0
TAXIWAY_Y = 168.0
RUNWAY_Y = 250.0
EXIT_X = 430.0
HOLD_X = 955.0
TERMINALS = {"A": (70.0, 330.0), "B": (360.0, 620.0), "C": (650.0, 790.0)}
TERMINAL_FRONT, TERMINAL_BACK = 78.0, 20.0
REMOTE = (820.0, 975.0)
LABELS = {"A": "Terminal A  domestic", "B": "Terminal B  international", "C": "C  wide-body"}
STAND_Y = 112.0
Point = tuple[float, float]

TILT = 55.0  # degrees the plan is tilted back
YAW = -10.0  # degrees the plan is turned
LIFT = 0.9  # how tall one height unit looks, relative to one unit along the ground
TERMINAL_HEIGHT = 30.0
BRIDGE_HEIGHT = 12.0
MAX_ALTITUDE = 60.0
MARGIN = 14.0
HUD_BAND = 30.0  # space kept above and below the field for the corner pills
HIT_RADIUS = 18.0
PHASE_NAMES = {
    "approach": "FINAL APPROACH",
    "landing": "LANDING",
    "taxi_in": "TAXI IN",
    "at_gate": "AT GATE",
    "pushback": "PUSHBACK",
    "taxi_out": "TAXI OUT",
    "holding": "HOLDING SHORT",
    "take_off": "TAKE-OFF",
}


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


def altitude(flight: FlightView) -> float:
    """Height above the runway: descending on approach, climbing on take-off. O(1)."""
    if flight.phase == "approach":
        return MAX_ALTITUDE * (1.0 - flight.progress)
    if flight.phase == "take_off":
        return MAX_ALTITUDE * flight.progress**2
    return 0.0


def status_colour(flight: FlightView) -> str:
    """Green on time, amber when delayed or expected to run late. O(1).

    Cancelled flights have no phase, so they are never on the field to colour.
    """
    if flight.delay >= 15 or (flight.delay_probability or 0.0) >= 0.5:
        return theme.WARN
    return theme.GOOD


# An aircraft on the plan, nose along +x, in ground units. Each part is a polygon.
FUSELAGE = [(11.0, 0.0), (9.5, -1.6), (-9.0, -1.4), (-11.0, -0.6), (-11.0, 0.6),
            (-9.0, 1.4), (9.5, 1.6)]  # fmt: skip
WINGS = [(2.5, -1.4), (-4.5, -10.0), (-6.5, -10.0), (-3.5, -1.4), (-3.5, 1.4), (-6.5, 10.0),
         (-4.5, 10.0), (2.5, 1.4)]  # fmt: skip
TAILPLANE = [(-8.0, -0.8), (-10.5, -4.2), (-11.5, -4.2), (-10.5, 0.0), (-11.5, 4.2),
             (-10.5, 4.2), (-8.0, 0.8)]  # fmt: skip
ENGINES = ((-0.5, -5.2), (-0.5, 5.2))
FIN = ((-7.0, 0.0), (-11.0, 0.0), (-10.4, 5.5), (-8.6, 5.5))  # x, height
WIDE_BODY = 1.25  # C-gate aircraft are drawn this much larger


class AirportView(QWidget):
    """Paints the airport from the latest snapshot; click an aircraft to select it."""

    flight_clicked = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.snapshot: Snapshot | None = None
        self.gates: list[str] = []
        self.stands: dict[str, Point] = {}
        self.selected: str | None = None
        self._hits: list[tuple[QPointF, str]] = []
        self._tf = QTransform()
        self._fitted_for: tuple[int, int] = (-1, -1)
        self._ground_cache: QPixmap | None = None
        self._ground_key: tuple[object, ...] | None = None
        self.ground_builds = 0  # how many times the static ground was repainted

    # ----------------------------------------------------------------- data in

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
        self._ground_key = None
        self.update()

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Redraw for a new minute. O(1) here; painting is O(flights)."""
        self.snapshot = snapshot
        self.update()

    # ---------------------------------------------------------------- geometry

    def stand(self, flight: FlightView) -> Point:
        if flight.gate_id and flight.gate_id in self.stands:
            return self.stands[flight.gate_id]
        return (REMOTE[0] + 20, STAND_Y + 18)

    def position(self, flight: FlightView) -> tuple[Point, float] | None:
        """Where the flight is on the ground plan, and its heading. O(1).

        In the air this is the point below the aircraft; ``altitude`` gives its height.
        """
        gx, gy = self.stand(flight)
        p = flight.progress
        phase = flight.phase
        if phase == "approach":
            return along([(1060.0, RUNWAY_Y), (940.0, RUNWAY_Y)], p)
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
            return along([(HOLD_X, RUNWAY_Y), (40.0, RUNWAY_Y)], p)
        return None

    def _fit(self) -> None:
        """Choose the projection that fits the whole field in the widget. O(1)."""
        size = (self.width(), self.height())
        if size == self._fitted_for:
            return
        plane = QTransform()
        plane.translate(WIDTH / 2, HEIGHT / 2)
        plane.rotate(TILT, Qt.Axis.XAxis)
        plane.rotate(YAW)
        plane.translate(-WIDTH / 2, -HEIGHT / 2)
        self._tf = plane
        corners = [self.project(x, y, z) for x, y, z in self._content()]
        left = min(c.x() for c in corners)
        top = min(c.y() for c in corners)
        span_x = max(c.x() for c in corners) - left
        span_y = max(c.y() for c in corners) - top
        room_x = self.width() - 2 * MARGIN
        room_y = self.height() - 2 * HUD_BAND  # keep the corner pills off the field
        scale = min(room_x / max(span_x, 1.0), room_y / max(span_y, 1.0))
        fit = QTransform()
        fit.translate(
            (self.width() - span_x * scale) / 2 - left * scale,
            HUD_BAND + (room_y - span_y * scale) / 2 - top * scale,
        )
        fit.scale(scale, scale)
        self._tf = plane * fit
        self._fitted_for = size

    @staticmethod
    def _content() -> list[tuple[float, float, float]]:
        """The points that must fit in view: terminals at full height, apron, runway. O(1)."""
        points = [
            (x, y, TERMINAL_HEIGHT)
            for lo, hi in TERMINALS.values()
            for x in (lo, hi)
            for y in (TERMINAL_BACK, TERMINAL_FRONT)
        ]
        points += [(x, y, 0.0) for x in (30.0, 985.0) for y in (88.0, RUNWAY_Y + 12)]
        return points

    def project(self, x: float, y: float, z: float = 0.0) -> QPointF:
        """A point on the plan, ``z`` units up, as a point in the widget. O(1)."""
        base = self._tf.map(QPointF(x, y))
        if not z:
            return base
        step = self._tf.map(QPointF(x + 1.0, y)) - base
        return QPointF(base.x(), base.y() - z * LIFT * math.hypot(step.x(), step.y()))

    def _shape(
        self, outline: list[Point], x: float, y: float, z: float, heading: float, size: float
    ) -> QPolygonF:
        """A part of an aircraft, placed on the plan and projected. O(points)."""
        c, s = math.cos(heading), math.sin(heading)
        return QPolygonF(
            [
                self.project(x + (px * c - py * s) * size, y + (px * s + py * c) * size, z)
                for px, py in outline
            ]
        )

    # ----------------------------------------------------------------- painting

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        self._fit()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, self._ground())
        self._bridges(painter)
        self._aircraft(painter)
        self._weather(painter)
        self._hud(painter)
        painter.end()

    def _ground(self) -> QPixmap:
        """The static field, painted once per size and gate list. O(lights) when rebuilt."""
        ratio = self.devicePixelRatioF()
        key = (self.width(), self.height(), tuple(self.gates), ratio)
        if self._ground_cache is not None and key == self._ground_key:
            return self._ground_cache
        pixmap = QPixmap(
            QSize(max(1, int(self.width() * ratio)), max(1, int(self.height() * ratio)))
        )
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(theme.colour(theme.BACKGROUND))
        p = QPainter(pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_plan(p)
        self._paint_lights(p)
        self._paint_terminals(p)
        p.end()
        self._ground_cache, self._ground_key = pixmap, key
        self.ground_builds += 1
        return pixmap

    def _paint_plan(self, p: QPainter) -> None:
        """Everything flat on the ground, painted through the projection."""
        p.save()
        p.setTransform(self._tf)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.GRASS))
        p.drawRect(QRectF(-40, -20, WIDTH + 80, HEIGHT + 60))
        p.setBrush(theme.colour(theme.TARMAC))
        p.drawRoundedRect(QRectF(50, 88, 935, 99), 3, 3)
        for x in (EXIT_X, HOLD_X):
            p.drawRect(QRectF(x - 7, TAXIWAY_Y, 14, RUNWAY_Y - TAXIWAY_Y))
        p.setPen(QPen(theme.colour(theme.APRON_EDGE), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(50, 88, 935, 99), 3, 3)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.RUNWAY))
        p.drawRect(QRectF(30, RUNWAY_Y - 12, 950, 24))
        p.setPen(QPen(theme.colour(theme.MARKING, 170), 0.8))
        p.drawLine(QPointF(30, RUNWAY_Y - 11), QPointF(980, RUNWAY_Y - 11))
        p.drawLine(QPointF(30, RUNWAY_Y + 11), QPointF(980, RUNWAY_Y + 11))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.MARKING))
        for end in (34.0, 961.0):  # threshold piano keys
            for k in range(6):
                p.drawRect(QRectF(end, RUNWAY_Y - 9.5 + k * 3.4, 15, 2.0))
        pen = QPen(theme.colour(theme.MARKING), 1.4)
        pen.setDashPattern([7.0, 7.0])
        p.setPen(pen)
        p.drawLine(QPointF(90, RUNWAY_Y), QPointF(915, RUNWAY_Y))
        font = QFont()
        font.setPointSizeF(8)
        font.setBold(True)
        p.setFont(font)
        p.setPen(theme.colour(theme.MARKING))
        p.drawText(QRectF(56, RUNWAY_Y - 9, 30, 18), Qt.AlignmentFlag.AlignCenter, "07R")
        p.drawText(QRectF(925, RUNWAY_Y - 9, 30, 18), Qt.AlignmentFlag.AlignCenter, "25L")

        small = QFont()
        small.setPointSizeF(5.5)
        p.setFont(small)
        for gate, (x, y) in self.stands.items():  # stand pads
            p.setPen(QPen(theme.colour(theme.APRON_EDGE), 0.8))
            p.setBrush(theme.colour(theme.PAD))
            p.drawRoundedRect(QRectF(x - 10, y - 10, 20, 20), 2, 2)
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QRectF(x - 12, y + 10, 24, 9), Qt.AlignmentFlag.AlignCenter, gate)
        if any(g[0] not in TERMINALS for g in self.stands):
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(
                QRectF(REMOTE[0], 82, REMOTE[1] - REMOTE[0], 12),
                Qt.AlignmentFlag.AlignCenter,
                "REMOTE STANDS",
            )
        p.restore()

    def _paint_lights(self, p: QPainter) -> None:
        """Green taxiway inset lights and the red stop bar, round from any angle."""
        lights: list[tuple[float, float, str]] = [
            (float(x), TAXIWAY_Y, theme.GOOD) for x in range(56, 980, 11)
        ]
        for x in (EXIT_X, HOLD_X):
            lights += [(x, float(y), theme.GOOD) for y in range(int(TAXIWAY_Y) + 11, 240, 11)]
        lights += [(HOLD_X - 9 + k * 4.5, RUNWAY_Y - 19, theme.BAD) for k in range(5)]
        for x, y, hex_code in lights:
            centre = self.project(x, y)
            size = self._unit(x, y)
            glow = QRadialGradient(centre, 4.0 * size)
            glow.setColorAt(0.0, theme.colour(hex_code, 140))
            glow.setColorAt(1.0, theme.colour(hex_code, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(centre, 4.0 * size, 4.0 * size)
            p.setBrush(theme.colour(hex_code, 240))
            p.drawEllipse(centre, 0.9 * size, 0.9 * size)

    def _unit(self, x: float, y: float) -> float:
        """How many pixels one ground unit spans at this point. O(1)."""
        a, b = self.project(x, y), self.project(x + 1.0, y)
        return math.hypot(b.x() - a.x(), b.y() - a.y())

    def _paint_terminals(self, p: QPainter) -> None:
        """Each terminal as an extruded block: walls in shade, lit windows, a roof."""
        h = TERMINAL_HEIGHT
        y0, y1 = TERMINAL_BACK, TERMINAL_FRONT
        label = QFont()
        label.setPointSizeF(7.5)
        label.setBold(True)
        for letter, (x0, x1) in TERMINALS.items():
            faces = (  # back to front, so each face hides the ones behind it
                (((x1, y0, 0), (x0, y0, 0), (x0, y0, h), (x1, y0, h)), theme.WALL),
                (((x0, y0, 0), (x0, y1, 0), (x0, y1, h), (x0, y0, h)), theme.WALL),
                (((x1, y1, 0), (x1, y0, 0), (x1, y0, h), (x1, y1, h)), theme.WALL),
                (((x0, y1, 0), (x1, y1, 0), (x1, y1, h), (x0, y1, h)), theme.WALL),
            )
            for corners, hex_code in faces:
                p.setPen(QPen(theme.colour(theme.APRON_EDGE), 0.8))
                p.setBrush(theme.colour(hex_code))
                p.drawPolygon(QPolygonF([self.project(*c) for c in corners]))
            p.setPen(Qt.PenStyle.NoPen)  # a band of lit windows along the front wall
            p.setBrush(theme.colour(theme.WINDOW_LIT, 170))
            for k in range(int((x1 - x0) // 9)):
                wx = x0 + 6 + k * 9
                band = QPolygonF(
                    [
                        self.project(wx, y1, h * 0.35),
                        self.project(wx + 4.5, y1, h * 0.35),
                        self.project(wx + 4.5, y1, h * 0.7),
                        self.project(wx, y1, h * 0.7),
                    ]
                )
                p.drawPolygon(band)
            roof = QPolygonF([self.project(x, y, h) for x, y in
                              ((x0, y1), (x1, y1), (x1, y0), (x0, y0))])  # fmt: skip
            lit = QLinearGradient(roof.boundingRect().topLeft(), roof.boundingRect().bottomRight())
            lit.setColorAt(0.0, theme.colour(theme.APRON_EDGE))
            lit.setColorAt(1.0, theme.colour(theme.TERMINAL))
            p.setPen(QPen(theme.colour(theme.APRON_EDGE), 0.9))
            p.setBrush(QBrush(lit))
            p.drawPolygon(roof)
            p.setFont(label)
            p.setPen(theme.colour(theme.MUTED))
            centre = roof.boundingRect().center()
            p.drawText(
                QRectF(centre.x() - 110, centre.y() - 9, 220, 18),
                Qt.AlignmentFlag.AlignCenter,
                LABELS[letter],
            )

    def _occupied(self) -> set[str]:
        if self.snapshot is None:
            return set()
        return {
            f.gate_id
            for f in self.snapshot.flights
            if f.phase in ("at_gate", "taxi_in", "pushback") and f.gate_id
        }

    def _bridges(self, p: QPainter) -> None:
        """Jet bridges from the terminal wall to each contact stand, lit when in use."""
        busy = self._occupied()
        for gate, (x, y) in self.stands.items():
            if gate[0] not in TERMINALS:
                continue
            on = gate in busy
            start = self.project(x, TERMINAL_FRONT, BRIDGE_HEIGHT)
            end = self.project(x, y - 9, BRIDGE_HEIGHT * 0.6)
            p.setPen(QPen(theme.colour(theme.ACCENT if on else theme.APRON_EDGE), 2.6))
            p.drawLine(start, end)
            if on:
                pad = QPolygonF(
                    [self.project(x - 10, y - 10), self.project(x + 10, y - 10),
                     self.project(x + 10, y + 10), self.project(x - 10, y + 10)]
                )  # fmt: skip
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.colour(theme.PAD_BUSY))
                p.drawPolygon(pad)

    def _aircraft(self, p: QPainter) -> None:
        self._hits = []
        if self.snapshot is None:
            return
        placed: list[tuple[float, FlightView, Point, float, float]] = []
        for flight in self.snapshot.flights:
            spot = self.position(flight)
            if spot is None:
                continue
            (x, y), heading = spot
            z = altitude(flight)
            placed.append((self.project(x, y).y(), flight, (x, y), heading, z))
        placed.sort(key=lambda item: item[0])  # far first, so near aircraft overlap far ones
        for _, flight, (x, y), heading, z in placed:
            size = WIDE_BODY if (flight.gate_id or "").startswith("C") else 1.0
            self._shadow(p, x, y, z, heading, size)
        for _, flight, (x, y), heading, z in placed:
            size = WIDE_BODY if (flight.gate_id or "").startswith("C") else 1.0
            body = self.project(x, y, z)
            self._hits.append((body, flight.flight_id))
            self._plane(p, x, y, z, heading, size, status_colour(flight))
            if flight.phase in ("approach", "landing"):
                nose = self.project(x + math.cos(heading) * 12, y + math.sin(heading) * 12, z)
                beam = QRadialGradient(nose, 22.0)
                beam.setColorAt(0.0, theme.colour(theme.LANDING_LIGHT, 140))
                beam.setColorAt(1.0, theme.colour(theme.LANDING_LIGHT, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(beam))
                p.drawEllipse(nose, 22.0, 22.0)
        for _, flight, (x, y), _heading, z in placed:
            if flight.flight_id == self.selected:
                self._route(p, flight)
            if flight.phase != "at_gate" or flight.flight_id == self.selected:
                self._tag(p, self.project(x, y, z), flight)

    def _shadow(
        self, p: QPainter, x: float, y: float, z: float, heading: float, size: float
    ) -> None:
        """The aircraft's shadow on the ground, fainter the higher it flies."""
        fade = 1.0 - 0.65 * min(1.0, z / MAX_ALTITUDE)
        dx, dy = (1.6, 1.2) if z == 0 else (0.0, 0.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, int(120 * fade)))
        for part in (WINGS, TAILPLANE, FUSELAGE):
            p.drawPolygon(self._shape(part, x + dx, y + dy, 0.0, heading, size))

    def _plane(
        self, p: QPainter, x: float, y: float, z: float, heading: float, size: float, status: str
    ) -> None:
        """One aircraft: wings and tailplane, engines, a shaded fuselage, a status-coloured fin."""
        p.setPen(QPen(theme.colour(theme.SHADOW, 160), 0.5))
        wings = self._shape(WINGS, x, y, z, heading, size)
        sheen = QLinearGradient(wings.boundingRect().topLeft(), wings.boundingRect().bottomRight())
        sheen.setColorAt(0.0, theme.colour(theme.FUSELAGE))
        sheen.setColorAt(1.0, theme.colour(theme.FUSELAGE_SHADE))
        p.setBrush(QBrush(sheen))
        p.drawPolygon(wings)
        p.drawPolygon(self._shape(TAILPLANE, x, y, z, heading, size))
        p.setBrush(theme.colour(theme.FUSELAGE_SHADE))
        for ex, ey in ENGINES:
            pod = self._shape(
                [(ex + 2.6, ey - 0.7), (ex - 1.6, ey - 0.7), (ex - 1.6, ey + 0.7),
                 (ex + 2.6, ey + 0.7)], x, y, z, heading, size,
            )  # fmt: skip
            p.drawPolygon(pod)
        body = self._shape(FUSELAGE, x, y, z, heading, size)
        box = body.boundingRect()
        across = QLinearGradient(box.topLeft(), box.bottomLeft())
        across.setColorAt(0.0, theme.colour(theme.FUSELAGE))
        across.setColorAt(1.0, theme.colour(theme.FUSELAGE_SHADE))
        p.setBrush(QBrush(across))
        p.drawPolygon(body)
        fin = QPolygonF(
            [
                self.project(
                    x + fx * size * math.cos(heading),
                    y + fx * size * math.sin(heading),
                    z + fz * size,
                )
                for fx, fz in FIN
            ]
        )
        p.setPen(QPen(theme.colour(theme.SHADOW, 180), 0.5))
        p.setBrush(theme.colour(status))
        p.drawPolygon(fin)

    def _route(self, p: QPainter, flight: FlightView) -> None:
        """A dotted preview of where the selected aircraft goes next."""
        points: list[QPointF] = []
        for k in range(13):
            ahead = replace(
                flight, progress=min(1.0, flight.progress + (1.0 - flight.progress) * k / 12)
            )
            spot = self.position(ahead)
            if spot is not None:
                (x, y), _ = spot
                points.append(self.project(x, y, altitude(ahead)))
        if len(points) < 2:
            return
        pen = QPen(theme.colour(theme.ACCENT, 220), 1.4)
        pen.setDashPattern([2.0, 3.0])
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(QPolygonF(points))

    def _tag(self, p: QPainter, at: QPointF, flight: FlightView) -> None:
        """A dark-glass callsign tag on a leader line."""
        chosen = flight.flight_id == self.selected
        font = QFont()
        font.setPointSizeF(7)
        font.setBold(True)
        p.setFont(font)
        text = flight.flight_id
        width = 10 + p.fontMetrics().horizontalAdvance(text)
        box = QRectF(at.x() + 12, at.y() - 26, width, 15)
        p.setPen(QPen(theme.colour(theme.ACCENT if chosen else theme.LINE), 0.9))
        p.drawLine(QPointF(at.x() + 3, at.y() - 4), QPointF(box.left(), box.bottom()))
        p.setBrush(theme.colour(theme.GLASS, 220))
        p.drawRoundedRect(box, 3, 3)
        p.setPen(theme.colour(theme.ACCENT if chosen else theme.INK))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        if chosen:
            p.setPen(QPen(theme.colour(theme.ACCENT), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(at, 15.0, 15.0)

    def _weather(self, p: QPainter) -> None:
        """A wash over the sky by weather; rain streaks in rain and storms."""
        if self.snapshot is None:
            return
        weather = self.snapshot.weather
        tint = theme.WASH.get(weather, theme.WASH["clear"])
        w, h = float(self.width()), float(self.height())
        down = QLinearGradient(QPointF(0, 0), QPointF(0, h))
        down.setColorAt(0.0, theme.colour(tint, 170 if weather == "storm" else 90))
        down.setColorAt(0.7, theme.colour(tint, 0))
        p.fillRect(QRectF(0, 0, w, h), QBrush(down))
        if weather == "storm":  # haze thickening toward the right
            haze = QLinearGradient(QPointF(w * 0.35, 0), QPointF(w, 0))
            haze.setColorAt(0.0, theme.colour(tint, 0))
            haze.setColorAt(1.0, theme.colour(tint, 150))
            p.fillRect(QRectF(0, 0, w, h), QBrush(haze))
        if weather in ("rain", "storm"):
            rng = random.Random(self.snapshot.clock)  # a pure function of the minute
            p.setPen(QPen(theme.colour(theme.MUTED, 70 if weather == "rain" else 95), 1.0))
            for _ in range(70 if weather == "rain" else 120):
                x, y = rng.uniform(0, w), rng.uniform(0, h)
                p.drawLine(QPointF(x, y), QPointF(x - 5, y + 14))

    def _hud(self, p: QPainter) -> None:
        """Dark-glass pills in the corners: field, legend, selection, clock."""
        font = QFont()
        font.setPointSizeF(7)
        font.setBold(True)
        p.setFont(font)
        if self.snapshot is None:
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Building the day...")
            return
        w, h = float(self.width()), float(self.height())
        self._pill(p, QPointF(10, 10), "KHI   RWY 25L/07R   WESTBOUND", theme.MUTED)
        legend_at = QPointF(w - 10, 10)
        legend = [("ON TIME", theme.GOOD), ("DELAYED", theme.WARN)]
        width = sum(22 + p.fontMetrics().horizontalAdvance(t) for t, _ in legend) + 8
        box = QRectF(legend_at.x() - width, legend_at.y(), width, 18)
        self._glass(p, box)
        cursor = box.left() + 10
        for text, hex_code in legend:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.colour(hex_code))
            p.drawEllipse(QPointF(cursor + 3, box.center().y()), 3.2, 3.2)
            p.setPen(theme.colour(theme.INK))
            advance = p.fontMetrics().horizontalAdvance(text)
            p.drawText(
                QRectF(cursor + 10, box.top(), advance + 4, 18), Qt.AlignmentFlag.AlignVCenter, text
            )
            cursor += 22 + advance
        chosen = self._selected_flight()
        if chosen is None:
            self._pill(p, QPointF(10, h - 28), "SELECTED   none   click an aircraft", theme.MUTED)
        else:
            gate = f"   GATE {chosen.gate_id}" if chosen.gate_id else ""
            text = (
                f"SELECTED   {chosen.flight_id}   {PHASE_NAMES.get(chosen.phase or '', '')}{gate}"
            )
            self._pill(p, QPointF(10, h - 28), text, theme.ACCENT)
        clock = f"{theme.clock(self.snapshot.clock)}   {self.snapshot.weather.upper()}"
        advance = p.fontMetrics().horizontalAdvance(clock)
        self._pill(p, QPointF(w - 30 - advance, h - 28), clock, theme.INK)

    def _pill(self, p: QPainter, at: QPointF, text: str, hex_code: str) -> None:
        box = QRectF(at.x(), at.y(), 20 + p.fontMetrics().horizontalAdvance(text), 18)
        self._glass(p, box)
        p.setPen(theme.colour(hex_code))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _glass(p: QPainter, box: QRectF) -> None:
        p.setPen(QPen(theme.colour(theme.LINE), 1.0))
        p.setBrush(theme.colour(theme.GLASS, 215))
        p.drawRoundedRect(box, 4, 4)

    def _selected_flight(self) -> FlightView | None:
        if self.snapshot is None or self.selected is None:
            return None
        return next((f for f in self.snapshot.flights if f.flight_id == self.selected), None)

    # -------------------------------------------------------------------- input

    def flight_at(self, point: QPointF) -> str | None:
        """The aircraft drawn nearest a widget point, if one is close enough. O(aircraft)."""
        if not self._hits:
            return None
        best = min(
            self._hits, key=lambda hit: math.dist((hit[0].x(), hit[0].y()), (point.x(), point.y()))
        )
        close = math.dist((best[0].x(), best[0].y()), (point.x(), point.y())) <= HIT_RADIUS
        return best[1] if close else None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        flight_id = self.flight_at(event.position())
        if flight_id is not None:
            self.selected = flight_id
            self.flight_clicked.emit(flight_id)
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        flight_id = self.flight_at(event.position())
        if flight_id is None:
            self.unsetCursor()
            QToolTip.hideText()
            return
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        flight = next(
            (
                f
                for f in (self.snapshot.flights if self.snapshot else ())
                if f.flight_id == flight_id
            ),
            None,
        )
        if flight is not None:
            late = f", {flight.delay} min late" if flight.delay else ""
            gate = f", gate {flight.gate_id}" if flight.gate_id else ""
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{flight_id}  {flight.origin} to {flight.destination}\n"
                f"{PHASE_NAMES.get(flight.phase or '', '')}{gate}{late}",
                self,
            )

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt's name)
        self._fitted_for = (-1, -1)
        super().resizeEvent(event)
