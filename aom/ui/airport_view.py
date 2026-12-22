"""The airport, drawn as a tilted isometric diorama above every tab.

Runway along the front, a parallel taxiway, three terminals with jet bridges, a
control tower and a row of remote stands. Every aircraft on the field is drawn
at the point its phase (approach, landing, taxi in, at gate, pushback, taxi out,
holding, take-off) and progress put it. Landings and take-offs both use the
runway westbound; arrivals taxi in on one taxiway and departures out on the other.
``aom.ui.traffic`` times every movement so that no two aircraft ever overlap.

How it is drawn
---------------
Positions are worked out on a flat 1000 x 300 plan; only painting projects it.
A ``QTransform`` tilts the plan back and turns it slightly, which gives the
diorama its depth, and heights (walls, bridges, the tower, an aircraft's
altitude) lift a projected point straight up the screen by an amount that
shrinks with distance.

Motion
------
Routes are polylines with rounded corners, so aircraft turn instead of
snapping round. A pushback swings the tail so the nose ends up facing along
the taxiway; take-off rolls and accelerates before it rotates and climbs; a
landing decelerates to the exit. The engine sends one snapshot per simulated
minute; in between, the picture runs through that minute smoothly, at about 30
frames a second.

Light and weather
-----------------
The ground is painted in daylight colours and cached. The simulated clock sets
the time of day: a night overlay darkens the field after dusk and the cached
lights layer (runway edge, approach and taxiway lights, lit windows, apron
floodlights) comes up. Aircraft carry navigation lights, a flashing beacon when
their engines run, strobes on the runway and landing lights. Rain falls; storms
add lightning. Blinking runs on real time, so it looks the same at any speed.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QHideEvent,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QResizeEvent,
    QShowEvent,
    QTransform,
)
from PySide6.QtWidgets import QToolTip, QWidget

from aom.engine.snapshot import FlightView, Snapshot
from aom.ui import airliner, theme
from aom.ui.traffic import GroundControl

Point = tuple[float, float]

# ----------------------------------------------------------------- the plan
WIDTH, HEIGHT = 1000.0, 300.0
APRON_LANE_Y = 140.0  # where a pushback leaves the aircraft, behind the stands
TAXIWAY_Y = 167.0  # taxiway A, outbound only
INBOUND_Y = 194.0  # taxiway B, inbound only, so nobody ever meets head-on
RUNWAY_Y = 250.0
RUNWAY_HALF = 12.0
RUNWAY_WEST, RUNWAY_EAST = 30.0, 980.0
EXIT_X = 430.0  # where landings leave the runway
HOLD_X = 955.0  # where departures wait and enter the runway
HOLD_Y = RUNWAY_Y - 30.0  # nose behind the hold-short bars
TERMINALS = {"A": (60.0, 310.0), "B": (335.0, 600.0), "C": (625.0, 800.0)}
TERMINAL_FRONT, TERMINAL_BACK = 78.0, 20.0
REMOTE = (815.0, 985.0)
LABELS = {"A": "Terminal A  domestic", "B": "Terminal B  international", "C": "C  wide-body"}
STAND_Y = 112.0
REMOTE_Y = 112.0
TOWER_AT = (322.5, 48.0)
SERVICE_ROAD = (86.0, 92.0)  # two lanes between the terminals and the stands

# ---------------------------------------------------------------- the camera
TILT = 55.0  # degrees the plan is tilted back
YAW = -10.0  # degrees the plan is turned
LIFT = 0.9  # how tall one height unit looks, relative to one unit along the ground
MARGIN = 14.0
HUD_BAND = 30.0  # space kept above and below the field for the corner pills
HIT_RADIUS = 18.0
MIN_ZOOM, MAX_ZOOM = 1.0, 14.0  # 14x is close enough to read an aircraft as a shape
ZOOM_STEP = 1.0015  # per wheel unit; a notch is 120 units, so about 1.2x
FOLLOW_ZOOM = 2.8  # turning follow on pulls in at least this close
FOLLOW_EASE = 0.22  # how much of the way to the target the camera moves each frame
SPRITE_UNIT = 6.0  # pixels per unit above which an aircraft is drawn afresh every frame
SPRITES_KEPT = 700
DRAG_SLOP = 4.0  # a press that moves less than this is a click, not a pan
REBUILD_MS = 0.18  # the cached layers are redrawn for a new camera at most this often
CACHE_EDGE = 110.0  # they are painted this much wider than the widget, so a moving
# camera slides them without ever exposing an unpainted edge

# ------------------------------------------------------------------- heights
TERMINAL_HEIGHT = 17.0
TOWER_HEIGHT = 36.0
BRIDGE_LOW, BRIDGE_HIGH = 3.6, 6.2
BODY = 2.2  # fuselage depth
GEAR_H = 1.5  # how high the gear holds the belly off the ground
MAX_ALTITUDE = 60.0

# ---------------------------------------------------------------- attitude
FLARE = math.radians(9.0)  # nose-up as the wheels touch
CLIMB = math.radians(11.0)  # nose-up in the initial climb
GLIDE = math.radians(2.0)  # the deck angle on the glide down
MAX_BANK = math.radians(27.0)  # how far a turn onto final rolls the wings
BANK_PER_TURN = 2.6  # bank per radian of heading change along the path
GEAR_UP_BY = 0.12  # fraction of the climb over which the gear folds away

# ------------------------------------------------------------------- motion
TURN = 12.0  # corner radius of every taxi route
MERGE = 52.0  # how far along the apron lane a departure takes to join taxiway A
PUSH_CLEAR = 22.0  # how far a pushback swings the tail along the taxiway
ROTATE_AT = 0.5  # fraction of the take-off spent rolling before the wheels leave
SMOKE_FOR = 0.34  # how much of the landing roll still carries tyre smoke
WIDE_BODY = 1.2  # C-gate aircraft are drawn this much larger
FRAME_MS = 33  # about 30 frames a second while aircraft are moving
IDLE_MS = 80  # slower when nothing moves; lights still blink
FINAL_ALTITUDE = 0.6  # an approach is level until this share of its path is left
FINAL_RUSH = 2.6  # how much slower a far-off approach looks than one at the threshold
MISSED_MINUTES = 5  # a snapshot this much later still glides; beyond it the picture jumps
LONGEST_STEP = 1.1  # seconds; a minute is never animated for longer than this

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
NEXT_PHASE = {
    ("approach", "landing"),
    ("landing", "taxi_in"),
    ("taxi_in", "at_gate"),
    ("at_gate", "pushback"),
    ("pushback", "taxi_out"),
    ("taxi_out", "holding"),
    ("taxi_out", "take_off"),
    ("holding", "take_off"),
}
ENGINES_ON = {"approach", "landing", "taxi_in", "pushback", "taxi_out", "holding", "take_off"}
ON_RUNWAY = {"approach", "landing", "take_off"}


# ================================================================= geometry


def along(path: Sequence[Point], t: float) -> tuple[Point, float]:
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


@lru_cache(maxsize=512)
def rounded(points: tuple[Point, ...], radius: float = TURN) -> tuple[Point, ...]:
    """The polyline with each corner replaced by a smooth curve. O(points).

    Each corner becomes a quadratic curve that leaves and rejoins the straight
    legs tangentially, so the heading along the result changes gradually.
    Repeated points are dropped and straight-through corners are left alone.
    """
    clean: list[Point] = []
    for point in points:
        if not clean or math.dist(clean[-1], point) > 1e-9:
            clean.append(point)
    if len(clean) < 3:
        return tuple(clean)
    out: list[Point] = [clean[0]]
    for a, b, c in zip(clean, clean[1:], clean[2:], strict=False):
        la, lb = math.dist(a, b), math.dist(b, c)
        ux, uy = (b[0] - a[0]) / la, (b[1] - a[1]) / la
        vx, vy = (c[0] - b[0]) / lb, (c[1] - b[1]) / lb
        if abs(ux * vy - uy * vx) < 1e-6 and ux * vx + uy * vy > 0:
            continue  # no turn here
        r = min(radius, la / 2, lb / 2)
        start = (b[0] - ux * r, b[1] - uy * r)
        end = (b[0] + vx * r, b[1] + vy * r)
        for k in range(11):
            s = k / 10
            out.append(
                (
                    (1 - s) ** 2 * start[0] + 2 * (1 - s) * s * b[0] + s * s * end[0],
                    (1 - s) ** 2 * start[1] + 2 * (1 - s) * s * b[1] + s * s * end[1],
                )
            )
    out.append(clean[-1])
    joined = [out[0]]  # two curves can meet at one point; keep it once
    for point in out[1:]:
        if math.dist(joined[-1], point) > 1e-9:
            joined.append(point)
    return tuple(joined)


def smoothstep(t: float) -> float:
    """Ease in and out over 0..1. O(1)."""
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def cruise(t: float, ease: float = 0.1) -> float:
    """Distance covered at a steady speed, with a gentle start and stop. O(1)."""
    t = max(0.0, min(1.0, t))
    top = 1.0 / (1.0 - ease)
    if t < ease:
        return top * t * t / (2 * ease)
    if t > 1.0 - ease:
        return 1.0 - top * (1.0 - t) ** 2 / (2 * ease)
    return top * (t - ease / 2)


def approach_left(progress: float) -> float:
    """The share of the approach still to fly: slow far out, fast over the fence. O(1)."""
    left = 1.0 - max(0.0, min(1.0, progress))
    return (1.0 - math.exp(-FINAL_RUSH * left)) / (1.0 - math.exp(-FINAL_RUSH))


def altitude(flight: FlightView) -> float:
    """Height above the runway: a steady glide down, a climb after rotation. O(1)."""
    if flight.phase == "approach":
        return MAX_ALTITUDE * min(1.0, approach_left(flight.progress) / FINAL_ALTITUDE)
    if flight.phase == "take_off" and flight.progress > ROTATE_AT:
        return float(MAX_ALTITUDE * ((flight.progress - ROTATE_AT) / (1.0 - ROTATE_AT)) ** 1.25)
    return 0.0


def attitude(flight: FlightView) -> tuple[float, float]:
    """Nose-up angle in radians, and how far the gear is down (1 down, 0 up). O(1).

    An approach holds a small deck angle and flares just before the wheels
    touch; the nose comes down early in the landing roll; a take-off rotates at
    ``ROTATE_AT``, climbs nose-high and folds its gear away.
    """
    p = flight.progress
    if flight.phase == "approach":
        flare = smoothstep((p - 0.94) / 0.06) if p > 0.94 else 0.0
        return GLIDE + (FLARE - GLIDE) * flare, 1.0
    if flight.phase == "landing":
        return FLARE * (1.0 - smoothstep(p / 0.16)), 1.0
    if flight.phase == "take_off":
        if p <= ROTATE_AT:
            return 0.0, 1.0
        climb = (p - ROTATE_AT) / (1.0 - ROTATE_AT)
        return CLIMB * smoothstep(climb / 0.22), 1.0 - smoothstep((climb - 0.06) / GEAR_UP_BY)
    return 0.0, 1.0


def airline_colour(flight: FlightView) -> str:
    """The airline's livery colour, or a neutral grey for one we have no colour for. O(1)."""
    return theme.AIRLINES.get(flight.airline, theme.NEUTRAL)


def status_colour(flight: FlightView) -> str:
    """Green on time, amber when delayed or expected to run late. O(1).

    Cancelled flights have no phase, so they are never on the field to colour.
    """
    if flight.delay >= 15 or (flight.delay_probability or 0.0) >= 0.5:
        return theme.WARN
    return theme.GOOD


def daylight(minute: int | float) -> float:
    """1 in full daylight, 0 at night, easing through dawn (05:30-07:00) and dusk. O(1)."""
    m = minute % 1440
    if m < 330 or m >= 1170:
        return 0.0
    if m < 420:
        return smoothstep((m - 330) / 90)
    if m >= 1080:
        return 1.0 - smoothstep((m - 1080) / 90)
    return 1.0


def golden(minute: int | float) -> float:
    """How warm the light is: strongest halfway through dawn and dusk. O(1)."""
    d = daylight(minute)
    return 4 * d * (1 - d)


def sun_shift(minute: int | float) -> Point:
    """Where a shadow falls per unit of height: west in the morning, east in the evening. O(1)."""
    m = minute % 1440
    across = math.cos(math.pi * max(0.0, min(1.0, (m - 360) / 720)))  # 1 at 06:00, -1 at 18:00
    return (-1.1 * across, 0.45)


def blink(t: float, period: float, on: float, offset: float = 0.0) -> bool:
    """Whether a light with this rhythm is lit at real time ``t`` seconds. O(1)."""
    return (t + offset) % period < on


def strobe(t: float, offset: float = 0.0) -> bool:
    """The double flash of wingtip strobes, every 1.3 seconds. O(1)."""
    phase = (t + offset) % 1.3
    return phase < 0.05 or 0.16 <= phase < 0.21


def lightning(t: float) -> bool:
    """Whether a lightning flash is showing at real time ``t``: a few a minute, at random. O(1)."""
    window = int(t / 0.7)
    return zlib.crc32(f"bolt{window}".encode()) % 11 == 0 and (t % 0.7) < 0.14


def offset_of(flight_id: str) -> float:
    """A fixed fraction per flight, so lights on different aircraft do not blink together. O(1)."""
    return (zlib.crc32(flight_id.encode()) % 1000) / 1000


# An aircraft on the plan, nose along +x, port wing towards -y, in ground units.
FUSELAGE = [(12.0, 0.0), (11.4, -0.9), (10.2, -1.5), (8.0, -1.7), (-7.0, -1.7), (-9.5, -1.3),
            (-11.6, -0.45), (-12.0, 0.0), (-11.6, 0.45), (-9.5, 1.3), (-7.0, 1.7), (8.0, 1.7),
            (10.2, 1.5), (11.4, 0.9)]  # fmt: skip
WINGS = [(2.0, -1.6), (-3.4, -10.4), (-5.0, -10.4), (-4.2, -1.6), (-4.2, 1.6), (-5.0, 10.4),
         (-3.4, 10.4), (2.0, 1.6)]  # fmt: skip
TAILPLANE = [(-8.6, -0.8), (-10.4, -3.6), (-11.4, -3.6), (-10.9, 0.0), (-11.4, 3.6),
             (-10.4, 3.6), (-8.6, 0.8)]  # fmt: skip
NACELLES = (-4.6, 4.6)  # engines hang under each wing at this span
WINDSCREEN = [(10.5, -1.15), (11.35, -0.6), (11.35, 0.6), (10.5, 1.15), (9.7, 0.95),
              (9.7, -0.95)]  # fmt: skip
FIN = ((-7.6, 0.0), (-12.0, 0.0), (-11.7, 5.4), (-10.3, 5.4))  # x, height above the body
WINGTIPS = ((-4.2, -10.4), (-4.2, 10.4))  # port (red), starboard (green)

# The same parts as solid bodies: (x, y, z) in the aircraft's own frame, where z
# is height above the belly. Attitude rotates these, so the shape really tilts.
Vertex = tuple[float, float, float]


def _at(outline: Iterable[Point], z: float) -> tuple[Vertex, ...]:
    """A flat outline lifted to height ``z`` in the aircraft's frame. O(points)."""
    return tuple((x, y, z) for x, y in outline)


WING_Z = 0.75
BELLY_3D = _at(FUSELAGE, 0.0)
HULL_3D = _at(FUSELAGE, BODY)
WING_3D = _at(WINGS, WING_Z)
TAILPLANE_3D = _at(TAILPLANE, BODY * 0.8)
WINDSCREEN_3D = _at(WINDSCREEN, BODY + 0.02)
FIN_3D = tuple((fx, 0.0, BODY + fz) for fx, fz in FIN)
LIVERY_3D = _at([(-7.6, -1.68), (-11.5, -0.9), (-11.5, 0.9), (-7.6, 1.68)], BODY + 0.03)
WINGLETS_3D = tuple(
    ((-3.4, span, WING_Z), (-5.0, span, WING_Z), (-4.6, span, WING_Z + 1.15))
    for span in (-10.4, 10.4)
)
PODS_3D = tuple(
    (
        _at([(2.6, s - 0.8), (-2.2, s - 0.8), (-2.2, s + 0.8), (2.6, s + 0.8)], 0.1),
        _at([(2.6, s - 0.55), (2.1, s - 0.55), (2.1, s + 0.55), (2.6, s + 0.55)], 0.1),
    )
    for s in NACELLES
)
GEAR_LEGS = ((8.6, 0.0), (-3.0, -3.0), (-3.0, 3.0))  # nose gear, then the two mains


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
        self.hovered: str | None = None
        self.now: Callable[[], float] = time.monotonic  # real time; tests may replace it
        self.control = GroundControl(self.position, self._route_length, self._size)
        self._from = 0.0  # the simulated minute on screen when the last snapshot came
        self._sprites: dict[tuple[object, ...], tuple[QPixmap, float]] = {}
        self._frame: tuple[float, int, list[FlightView]] | None = None  # this frame's aircraft
        self._received = 0.0
        self._step = LONGEST_STEP
        self._hits: list[tuple[QPointF, str]] = []
        self._base = QTransform()  # the fit, before the camera
        self._tf = QTransform()  # what everything is drawn through
        self._base_box = QRectF()
        self._fitted_for: tuple[int, int] = (-1, -1)
        self.zoom = 1.0
        self.offset = QPointF()
        self.follow = False
        self._ground_cache: QPixmap | None = None
        self._lights_cache: QPixmap | None = None
        self._ground_key: tuple[object, ...] | None = None
        self._stand_cache: QPixmap | None = None
        self._stand_key: tuple[object, ...] | None = None
        self._stand_hits: list[tuple[QPointF, str]] = []
        self._drawn_at: tuple[float, float, float] = (1.0, 0.0, 0.0)  # the cached layers' camera
        self._built = 0.0  # when they were last painted
        self._press: QPointF | None = None
        self._panned = False
        self._buttons: list[tuple[QRectF, str]] = []
        self.ground_builds = 0  # how many times the static ground was repainted
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # so the keyboard shortcuts arrive
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)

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
            y = STAND_Y if letter in TERMINALS else REMOTE_Y
            step = (hi - lo) / (len(members) + 1)
            for k, gate in enumerate(members, start=1):
                self.stands[gate] = (lo + step * k, y)
        self._ground_key = None
        self.control.clear()  # every route has moved
        self.update()

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Take a new minute. O(flights).

        When it follows on from the minute on screen, aircraft glide to their
        new places over the time the minute took to arrive (at most
        ``LONGEST_STEP`` seconds), even if a few minutes were skipped;
        otherwise the picture jumps and traffic is cleared from scratch.
        """
        now = self.now()
        previous = self.snapshot
        if previous is not None and 0 < snapshot.clock - previous.clock <= MISSED_MINUTES:
            self._from = self.minute()
            self._step = max(0.03, min(LONGEST_STEP, now - self._received))
        elif previous is None or snapshot.clock != previous.clock:
            self._from = float(snapshot.clock)
            self.control.clear()
        slots = snapshot.modules.get("slots")
        holds = slots.get("holds") if isinstance(slots, Mapping) else None
        self.control.update(
            snapshot.flights, snapshot.clock, holds if isinstance(holds, Mapping) else None
        )
        self._received = now
        self.snapshot = snapshot
        self._frame = None
        self.update()

    # ---------------------------------------------------------------- geometry

    def stand(self, flight: FlightView) -> Point:
        if flight.gate_id and flight.gate_id in self.stands:
            return self.stands[flight.gate_id]
        return (REMOTE[0] + 20, REMOTE_Y)

    @staticmethod
    def push_end(gx: float) -> float:
        """Where on the taxiway a pushback from a stand at ``gx`` stops. O(1)."""
        return min(gx - PUSH_CLEAR, HOLD_X - MERGE - TURN)

    @staticmethod
    def _size(flight: FlightView) -> float:
        """How large this aircraft is drawn: wide-bodies use the C gates. O(1)."""
        return WIDE_BODY if (flight.gate_id or "").startswith("C") else 1.0

    def _route_length(self, flight: FlightView) -> float:
        """How long this phase's route is on the plan. O(route)."""
        path = self.route(flight) or ()
        return sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))

    def route(self, flight: FlightView) -> tuple[Point, ...] | None:
        """The path this phase follows on the plan, or None if the aircraft stands still. O(1)."""
        gx, gy = self.stand(flight)
        phase = flight.phase
        if phase == "approach":  # a base leg, then a banked turn onto final
            return rounded(((1660.0, 90.0), (1440.0, RUNWAY_Y), (940.0, RUNWAY_Y)), 110.0)
        if phase == "landing":
            return ((940.0, RUNWAY_Y), (EXIT_X + 2 * TURN, RUNWAY_Y))
        if phase == "taxi_in":
            return rounded(
                ((EXIT_X + 2 * TURN, RUNWAY_Y), (EXIT_X, RUNWAY_Y), (EXIT_X, INBOUND_Y),
                 (gx, INBOUND_Y), (gx, gy))
            )  # fmt: skip
        if phase == "pushback":
            return rounded(((gx, gy), (gx, APRON_LANE_Y), (self.push_end(gx), APRON_LANE_Y)))
        if phase == "taxi_out":
            start = self.push_end(gx)
            return rounded(
                ((start, APRON_LANE_Y), (start + MERGE / 2, APRON_LANE_Y),
                 (start + MERGE, TAXIWAY_Y), (HOLD_X, TAXIWAY_Y), (HOLD_X, HOLD_Y))
            )  # fmt: skip
        if phase == "take_off":
            return rounded(((HOLD_X, HOLD_Y), (HOLD_X, RUNWAY_Y), (-700.0, RUNWAY_Y)))
        return None

    def position(self, flight: FlightView) -> tuple[Point, float] | None:
        """Where the flight is on the ground plan, and its heading. O(route).

        In the air this is the point below the aircraft; ``altitude`` gives its height.
        """
        p = flight.progress
        phase = flight.phase
        if phase == "at_gate":
            return self.stand(flight), -math.pi / 2
        if phase == "holding":
            return (HOLD_X, HOLD_Y), math.pi / 2
        path = self.route(flight)
        if path is None:
            return None
        if phase == "approach":
            return along(path, 1.0 - approach_left(p))
        if phase == "landing":
            return along(path, 1 - (1 - p) ** 1.5)  # braking
        if phase == "take_off":
            return along(path, p * p)  # accelerating; the climb-out runs off the field
        if phase == "pushback":
            point, travel = along(path, smoothstep(p))
            return point, travel + math.pi  # pushed tail first
        return along(path, cruise(p))

    def _fit(self) -> None:
        """Choose the projection that fits the whole field in the widget. O(1).

        This is the camera-free view; the camera (zoom and pan) is applied on
        top of it, so zooming never re-fits and the field cannot drift.
        """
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
        self._base = plane * fit
        self._tf = self._base
        roam = [self.project(x, y, z) for x, y, z in self._roam()]
        self._base_box = QRectF(
            min(c.x() for c in roam),
            min(c.y() for c in roam),
            max(c.x() for c in roam) - min(c.x() for c in roam),
            max(c.y() for c in roam) - min(c.y() for c in roam),
        )
        self._fitted_for = size
        self._apply_camera()

    # ------------------------------------------------------------------ camera

    @staticmethod
    def _camera(zoom: float, offset: QPointF) -> QTransform:
        """The zoom and pan, as a transform applied after the fit. O(1)."""
        camera = QTransform()
        camera.translate(offset.x(), offset.y())
        camera.scale(zoom, zoom)
        return camera

    def _apply_camera(self) -> None:
        """Hold the camera over the field, and rebuild the transform. O(1).

        The rule is that the middle of the view must stay somewhere over the
        airport (the field itself, plus the approach and the climb-out), so the
        view can be pushed around freely but never off into empty grass. At
        rest the offset is zero, which is exactly the fit.
        """
        self.zoom = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom))
        box, z = self._base_box, self.zoom

        def fix(lo: float, hi: float, middle: float, off: float) -> float:
            return max(middle - hi * z, min(middle - lo * z, off))

        self.offset = QPointF(
            fix(box.left(), box.right(), self.width() / 2, self.offset.x()),
            fix(box.top(), box.bottom(), self.height() / 2, self.offset.y()),
        )
        self._tf = self._base * self._camera(self.zoom, self.offset)

    def zoom_about(self, at: QPointF, factor: float) -> None:
        """Zoom by ``factor``, keeping whatever is under ``at`` where it is. O(1)."""
        before = self.zoom
        self.zoom = max(MIN_ZOOM, min(MAX_ZOOM, before * factor))
        k = self.zoom / before
        self.offset = QPointF(
            at.x() - (at.x() - self.offset.x()) * k, at.y() - (at.y() - self.offset.y()) * k
        )
        self._apply_camera()
        self.update()

    def pan_by(self, dx: float, dy: float) -> None:
        """Slide the view. O(1)."""
        self.offset = QPointF(self.offset.x() + dx, self.offset.y() + dy)
        self._apply_camera()
        self.update()

    def reset_view(self) -> None:
        """Back to the whole field, and stop following. O(1)."""
        self.follow = False
        self.zoom = MIN_ZOOM
        self.offset = QPointF()
        self._apply_camera()
        self.update()

    def set_follow(self, on: bool) -> None:
        """Follow the selected aircraft, pulling in close enough to see it. O(1)."""
        self.follow = on and self.selected is not None
        if self.follow:
            self.zoom = max(self.zoom, FOLLOW_ZOOM)
            self._apply_camera()
        self.update()

    def _tracked(self) -> QPointF | None:
        """Where the followed aircraft is in the fitted view, before the camera. O(flights)."""
        if not self.follow or self.selected is None or self.snapshot is None:
            return None
        flight = next((f for f in self.on_field() if f.flight_id == self.selected), None)
        if flight is None:
            return None
        spot = self.position(flight)
        if spot is None:
            return None
        (x, y), _ = spot
        live, self._tf = self._tf, self._base
        try:
            return self.project(x, y, altitude(flight))
        finally:
            self._tf = live

    def _advance_camera(self) -> None:
        """Ease the camera towards the followed aircraft; release if it has gone. O(flights)."""
        if not self.follow:
            return
        target = self._tracked()
        if target is None:
            self.follow = False
            return
        want_x = self.width() / 2 - target.x() * self.zoom
        want_y = self.height() / 2 - target.y() * self.zoom
        self.offset = QPointF(
            self.offset.x() + (want_x - self.offset.x()) * FOLLOW_EASE,
            self.offset.y() + (want_y - self.offset.y()) * FOLLOW_EASE,
        )
        self._apply_camera()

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
        points.append((*TOWER_AT, TOWER_HEIGHT + 5))
        return points

    @staticmethod
    def _roam() -> list[tuple[float, float, float]]:
        """How far the camera may wander: the field, plus the approach and the climb-out. O(1)."""
        return AirportView._content() + [
            (1160.0, RUNWAY_Y, MAX_ALTITUDE * 0.6),
            (1160.0, RUNWAY_Y, 0.0),
            (-60.0, RUNWAY_Y, MAX_ALTITUDE),
            (-60.0, RUNWAY_Y, 0.0),
        ]

    def project(self, x: float, y: float, z: float = 0.0) -> QPointF:
        """A point on the plan, ``z`` units up, as a point in the widget. O(1)."""
        base = self._tf.map(QPointF(x, y))
        if not z:
            return base
        step = self._tf.map(QPointF(x + 1.0, y)) - base
        return QPointF(base.x(), base.y() - z * LIFT * math.hypot(step.x(), step.y()))

    def _unit(self, x: float, y: float) -> float:
        """How many pixels one ground unit spans at this point. O(1)."""
        a, b = self.project(x, y), self.project(x + 1.0, y)
        return math.hypot(b.x() - a.x(), b.y() - a.y())

    def _flat(self, points: Iterable[Point], z: float = 0.0, unit: float = 0.0) -> QPolygonF:
        """A polygon on the plan at height ``z``; ``unit`` is the local scale. O(points)."""
        polygon = self._tf.map(QPolygonF([QPointF(x, y) for x, y in points]))
        if z:
            polygon.translate(0.0, -z * LIFT * unit)
        return polygon

    @staticmethod
    def _place(
        outline: Iterable[Point], x: float, y: float, heading: float, size: float
    ) -> list[Point]:
        """A shape in aircraft coordinates, turned to ``heading`` and moved to (x, y). O(points)."""
        c, s = math.cos(heading), math.sin(heading)
        return [(x + (px * c - py * s) * size, y + (px * s + py * c) * size) for px, py in outline]

    # ------------------------------------------------------- what is on the field

    def frame_fraction(self) -> float:
        """How far through the current minute's animation this frame is, 0..1. O(1)."""
        if self.snapshot is None or self._from >= self.snapshot.clock:
            return 1.0
        return max(0.0, min(1.0, (self.now() - self._received) / self._step))

    def minute(self) -> float:
        """The simulated time on screen right now, between two snapshots. O(1)."""
        if self.snapshot is None:
            return 0.0
        return self._from + (self.snapshot.clock - self._from) * self.frame_fraction()

    def _occupants(self, flights: Sequence[FlightView], clock: int) -> set[str]:
        """The one parked flight to draw on each stand. O(flights).

        The engine reports every leg waiting for its stand as at the gate, so
        several can share one. The stand shows the departure boarding within
        the hour, else the aircraft that arrived last, else the next departure;
        and nobody while an aircraft is pushing back from it or pulling in. A
        departure cleared but waiting for its gap comes before all of them.
        """
        waiting = {f.flight_id for f in flights if self.control.held(f.flight_id, self.minute())}
        busy = {
            f.gate_id
            for f in flights
            if f.gate_id
            and (
                (f.phase == "pushback" and f.progress < 0.6)
                or (f.phase == "taxi_in" and f.progress > 0.7)
            )
        }
        by_gate: dict[str, list[FlightView]] = {}
        for f in flights:
            if f.phase == "at_gate":
                by_gate.setdefault(f.gate_id or "", []).append(f)
        chosen: set[str] = set()
        for gate, parked in by_gate.items():
            if gate in busy:
                continue
            held = [f for f in parked if f.flight_id in waiting]
            boarding = [f for f in parked if not f.arrival and 0 <= f.estimated - clock <= 60]
            arrived = [f for f in parked if f.arrival]
            if held:
                pick = min(held, key=lambda f: (f.estimated, f.flight_id))
            elif boarding:
                pick = min(boarding, key=lambda f: (f.estimated, f.flight_id))
            elif arrived:
                pick = max(arrived, key=lambda f: (f.estimated, f.flight_id))
            else:
                pick = min(parked, key=lambda f: (f.estimated, f.flight_id))
            chosen.add(pick.flight_id)
        return chosen

    def on_field(self) -> list[FlightView]:
        """Every aircraft to draw this frame, moved to where it is right now. O(flights)."""
        if self.snapshot is None:
            return []
        minute = self.minute()
        if self._frame is not None and self._frame[:2] == (minute, id(self.snapshot)):
            return self._frame[2]
        flights = self.control.shown(self.snapshot.flights, minute)
        parked = self._occupants(flights, self.snapshot.clock)
        shown = [f for f in flights if f.phase != "at_gate" or f.flight_id in parked]
        self._frame = (minute, id(self.snapshot), shown)
        return shown

    # ----------------------------------------------------------------- painting

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        self._fit()
        self._advance_camera()
        self._age_caches()
        clock = self.snapshot.clock if self.snapshot else 720
        day = daylight(clock)
        t = self.now()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._sky(painter, clock)
        ground, lights = self._ground()
        self._cached(painter, ground)
        self._daylight(painter, clock, 120)  # night falls on the ground first...
        painter.setOpacity(0.06 + 0.94 * (1 - day) ** 1.4)  # all but out in daylight
        self._cached(painter, lights)
        painter.setOpacity(1.0)
        flights = self.on_field()
        self._road_traffic(painter, t)
        self._aircraft(painter, flights, clock)
        self._daylight(painter, clock, 70)  # ...then lightly on what stands on it
        self._live_lights(painter, flights, t, day)
        self._weather(painter, t)
        self._labels(painter, flights)
        self._hud(painter)
        painter.end()

    # ------------------------------------------------------- the cached layers

    def _camera_now(self) -> tuple[float, float, float]:
        """The camera as a comparable value. O(1)."""
        return (round(self.zoom, 4), round(self.offset.x(), 1), round(self.offset.y(), 1))

    def _age_caches(self) -> None:
        """Let the cached layers catch up with the camera, but not more than so often. O(1).

        Repainting the ground is the expensive part of a frame, so while the
        camera is moving the cached layers are stretched to fit instead (see
        ``_cached``) and only redrawn sharp every ``REBUILD_MS``. A gesture
        therefore costs no more than a still view. A camera that has run
        further than the layers' spare edge is redrawn at once, whatever the
        clock says, because beyond that there would be nothing left to stretch.
        """
        if self._drawn_at == self._camera_now():
            return
        if self.now() - self._built >= REBUILD_MS or self._stretch() > CACHE_EDGE:
            self._drawn_at = self._camera_now()
            self._built = self.now()

    def _stretch(self) -> float:
        """How far the cached layers have had to move to keep up, in pixels. O(1)."""
        shift = self._shift()
        if shift is None:
            return 0.0
        box = self.rect()
        corners = (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight())
        return max(
            math.dist((c.x(), c.y()), (shift.map(QPointF(c)).x(), shift.map(QPointF(c)).y()))
            for c in corners
        )

    def _shift(self) -> QTransform | None:
        """What moves a cached layer from the camera it was built at to the one now. O(1)."""
        zoom, ox, oy = self._drawn_at
        if (zoom, ox, oy) == self._camera_now():
            return None
        k = self.zoom / zoom
        shift = QTransform()
        shift.translate(self.offset.x() - ox * k, self.offset.y() - oy * k)
        shift.scale(k, k)
        return shift

    def _cached(self, p: QPainter, layer: QPixmap) -> None:
        """Draw a layer built for an older camera, stretched to where it belongs now. O(1)."""
        shift = self._shift()
        if shift is None:
            p.drawPixmap(QPointF(-CACHE_EDGE, -CACHE_EDGE), layer)
            return
        p.save()
        p.setTransform(shift, True)
        p.drawPixmap(QPointF(-CACHE_EDGE, -CACHE_EDGE), layer)
        p.restore()

    def _frozen(self) -> QTransform:
        """The transform the cached layers are painted with: the camera they were built for.

        It carries the spare edge, so a point at the top-left of the widget
        lands ``CACHE_EDGE`` into the layer rather than on its corner.
        """
        zoom, ox, oy = self._drawn_at
        edge = QTransform()
        edge.translate(CACHE_EDGE, CACHE_EDGE)
        return self._base * self._camera(zoom, QPointF(ox, oy)) * edge

    def _sky(self, p: QPainter, clock: int) -> None:
        """Sky above the far edge of the field, blue by day and near black at night."""
        day = daylight(clock)
        top = _mix(theme.SKY["night_top"], theme.SKY["day_top"], day)
        low = _mix(theme.SKY["night_low"], theme.SKY["day_low"], day)
        horizon = self.project(500.0, -160.0).y()
        sky = QLinearGradient(QPointF(0, 0), QPointF(0, max(1.0, horizon)))
        sky.setColorAt(0.0, top)
        sky.setColorAt(1.0, low)
        p.fillRect(self.rect(), QBrush(sky))
        warm = golden(clock)
        if warm > 0.01:
            glow = QLinearGradient(QPointF(0, 0), QPointF(0, max(1.0, horizon)))
            glow.setColorAt(0.0, theme.colour(theme.DUSK, 0))
            glow.setColorAt(1.0, theme.colour(theme.DUSK, int(120 * warm)))
            p.fillRect(self.rect(), QBrush(glow))

    def _daylight(self, p: QPainter, clock: int, depth: int) -> None:
        """Darken the field at night by ``depth`` (of 255) and warm it at sunrise and sunset.

        Painted twice: deep over the bare ground, then lightly over the aircraft
        and buildings standing on it, so at night they stand out under the
        floodlights instead of sinking into the dark.
        """
        night = 1 - daylight(clock)
        if night > 0.01:
            p.fillRect(self.rect(), theme.colour(theme.NIGHT, int(depth * night)))
        warm = golden(clock)
        if warm > 0.01:
            p.fillRect(self.rect(), theme.colour(theme.DUSK, int(depth * 0.16 * warm)))

    # ------------------------------------------------------------ the static ground

    def _layer(self) -> QPixmap:
        """An empty layer, the widget plus a spare edge on every side. O(1)."""
        ratio = self.devicePixelRatioF()
        side = 2 * CACHE_EDGE
        pixmap = QPixmap(
            QSize(
                max(1, int((self.width() + side) * ratio)),
                max(1, int((self.height() + side) * ratio)),
            )
        )
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        return pixmap

    def _ground(self) -> tuple[QPixmap, QPixmap]:
        """The static field and its lights, painted once per size, gates and camera. O(lights)."""
        key = (
            self.width(),
            self.height(),
            tuple(self.gates),
            self.devicePixelRatioF(),
            self._drawn_at,
        )
        if (
            self._ground_cache is not None
            and self._lights_cache is not None
            and key == self._ground_key
        ):
            return self._ground_cache, self._lights_cache
        ground, lights = self._layer(), self._layer()
        live, self._tf = self._tf, self._frozen()  # build for the camera they will be drawn at
        try:
            p = QPainter(ground)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_grass(p)
            self._paint_paving(p)
            self._paint_runway(p)
            self._paint_taxi_lines(p)
            self._paint_stands(p)
            self._paint_trees(p, behind=True)
            self._paint_terminals(p)
            self._paint_tower(p)
            self._paint_signs(p)
            self._paint_trees(p, behind=False)
            p.end()
            p = QPainter(lights)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_lights(p)
            p.end()
        finally:
            self._tf = live
        self._ground_cache, self._lights_cache, self._ground_key = ground, lights, key
        self.ground_builds += 1
        return ground, lights

    def _paint_grass(self, p: QPainter) -> None:
        """Grass to the horizon, with mowing stripes and darker patches."""
        p.save()
        p.setTransform(self._tf)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.GRASS))
        p.drawRect(QRectF(-900, -160, WIDTH + 1800, HEIGHT + 560))
        p.setBrush(theme.colour(theme.GRASS_LIGHT, 70))
        for stripe in range(-900, int(WIDTH) + 900, 36):
            p.drawRect(QRectF(stripe, -160, 18, HEIGHT + 560))
        rng = random.Random(25)
        for _ in range(110):  # broad, soft changes of tone, never an edge
            x, y = rng.uniform(-300, WIDTH + 300), rng.uniform(-140, HEIGHT + 200)
            span = rng.uniform(30, 90)
            tone = theme.GRASS_DARK if rng.random() < 0.6 else theme.GRASS_LIGHT
            patch = QRadialGradient(QPointF(x, y), span)
            patch.setColorAt(0.0, theme.colour(tone, rng.randint(40, 95)))
            patch.setColorAt(1.0, theme.colour(tone, 0))
            p.setBrush(QBrush(patch))
            p.drawEllipse(QPointF(x, y), span, span)
        self._grain(p, QRectF(-900, -160, WIDTH + 1800, HEIGHT + 560), 0.5, 0.42)
        p.restore()

    def _grain(self, p: QPainter, area: QRectF, scale: float, strength: float) -> None:
        """Fine texture over a painted surface: ``scale`` plan units to a texel. O(area)."""
        brush = QBrush(_noise())
        brush.setTransform(QTransform.fromScale(scale, scale))
        p.setOpacity(strength)
        p.fillRect(area, brush)
        p.setOpacity(1.0)

    def _paint_paving(self, p: QPainter) -> None:
        """The apron in concrete with slab joints, and the taxiways in asphalt."""
        p.save()
        p.setTransform(self._tf)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.APRON))
        p.drawRoundedRect(QRectF(50, 80, 935, 76), 4, 4)
        rng = random.Random(12)
        p.setPen(Qt.PenStyle.NoPen)
        for column in range(66):  # slabs poured on different days weather differently
            for line in range(5):
                tone = theme.APRON_JOINT if rng.random() < 0.5 else theme.ROOF_EDGE
                p.setBrush(theme.colour(tone, rng.randint(0, 34)))
                p.drawRect(QRectF(56 + column * 14, 86 + line * 14, 14, 14))
        p.setPen(QPen(theme.colour(theme.APRON_JOINT), 0.4))
        for joint in range(56, 985, 14):
            p.drawLine(QPointF(joint, 80), QPointF(joint, 156))
        for joint in range(86, 156, 14):
            p.drawLine(QPointF(50, joint), QPointF(985, joint))
        asphalt = QPen(theme.colour(theme.TARMAC), 17.0)
        asphalt.setCapStyle(Qt.PenCapStyle.RoundCap)
        asphalt.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(asphalt)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for path in self._taxi_paths():
            p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in path]))
        p.setPen(Qt.PenStyle.NoPen)  # the two parallel taxiways are one sheet of asphalt
        p.setBrush(theme.colour(theme.TARMAC))
        p.drawRoundedRect(QRectF(44, 155, 948, INBOUND_Y + 9 - 155), 8, 8)
        for gate, (x, y) in self.stands.items():  # oil and rubber where aircraft always stop
            size = WIDE_BODY if gate.startswith("C") else 1.0
            for ahead, across, span in ((8.6, 0, 2.2), (-3, -3.4, 3.4), (-3, 3.4, 3.4)):
                spot = QRadialGradient(QPointF(x + across * size, y - ahead * size), span)
                spot.setColorAt(0.0, theme.colour(theme.RUBBER, 95))
                spot.setColorAt(1.0, theme.colour(theme.RUBBER, 0))
                p.setBrush(QBrush(spot))
                p.drawEllipse(QPointF(x + across * size, y - ahead * size), span, span)
        self._grain(p, QRectF(44, 80, 948, INBOUND_Y + 9 - 80), 0.28, 0.6)
        p.restore()

    @staticmethod
    def _taxi_paths() -> list[tuple[Point, ...]]:
        """The taxiway centrelines: outbound, inbound, the runway links and their fillets."""
        paths: list[tuple[Point, ...]] = [
            ((52.0, TAXIWAY_Y), (983.0, TAXIWAY_Y)),
            ((52.0, INBOUND_Y), (983.0, INBOUND_Y)),
        ]
        for side in (-1.0, 1.0):
            paths.append(
                rounded(
                    ((EXIT_X + 2 * TURN, RUNWAY_Y), (EXIT_X, RUNWAY_Y), (EXIT_X, INBOUND_Y),
                     (EXIT_X + side * 2 * TURN, INBOUND_Y))
                )
            )  # fmt: skip
        paths.append(
            rounded(
                ((HOLD_X - 2 * TURN, TAXIWAY_Y), (HOLD_X, TAXIWAY_Y),
                 (HOLD_X, RUNWAY_Y), (HOLD_X - 2 * TURN, RUNWAY_Y))
            )
        )  # fmt: skip
        return paths

    def _paint_runway(self, p: QPainter) -> None:
        """Runway 25L/07R with shoulders, blast pads and its painted markings."""
        p.save()
        p.setTransform(self._tf)
        p.setPen(Qt.PenStyle.NoPen)
        w0, w1, y, half = RUNWAY_WEST, RUNWAY_EAST, RUNWAY_Y, RUNWAY_HALF
        p.setBrush(theme.colour(theme.SHOULDER))
        p.drawRect(QRectF(w0 - 14, y - half - 3, w1 - w0 + 28, 2 * half + 6))
        p.setBrush(theme.colour(theme.RUNWAY))
        p.drawRect(QRectF(w0, y - half, w1 - w0, 2 * half))
        self._grain(p, QRectF(w0, y - half, w1 - w0, 2 * half), 0.22, 0.8)
        rng = random.Random(41)  # tyre marks where wheels touch down: long streaks, fading out
        for end, toward, count in ((w1, -1.0, 90), (w0, 1.0, 30)):
            for _ in range(count):
                x = end + toward * (30 + 190 * rng.betavariate(1.6, 2.6))
                lane = y + rng.choice((-3.0, 3.0)) + rng.gauss(0, 0.9)
                p.setPen(QPen(theme.colour(theme.RUBBER, rng.randint(25, 80)), rng.uniform(0.4, 1)))
                p.drawLine(QPointF(x, lane), QPointF(x + toward * rng.uniform(12, 46), lane))
        p.setPen(Qt.PenStyle.NoPen)
        pad = QPen(theme.colour(theme.TAXI_LINE, 200), 0.9)  # blast-pad chevrons
        p.setPen(pad)
        for end, out in ((w0, -1.0), (w1, 1.0)):
            for k in range(3):
                tip = end + out * (4 + k * 3.5)
                p.drawPolyline(
                    QPolygonF(
                        [QPointF(tip - out * 4, y - half + 2), QPointF(tip, y),
                         QPointF(tip - out * 4, y + half - 2)]
                    )
                )  # fmt: skip
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.MARKING))
        p.drawRect(QRectF(w0, y - half + 0.4, w1 - w0, 0.7))  # side stripes
        p.drawRect(QRectF(w0, y + half - 1.1, w1 - w0, 0.7))
        for end, inward in ((w0, 1.0), (w1, -1.0)):
            for k in range(8):  # threshold: eight stripes, a gap on the centreline
                lane = -half + 2.2 + k * 2.6 + (1.6 if k >= 4 else 0.0)
                start = end + inward * 2 if inward > 0 else end - 2 - 15
                p.drawRect(QRectF(start, y + lane, 15, 1.4))
            aim = end + inward * 70  # aiming point: two broad bars
            for side in (-1.0, 1.0):
                p.drawRect(QRectF(min(aim, aim + inward * 18), y + side * 5.2 - 1.3, 18, 2.6))
            for k, bars in enumerate((3, 2, 2, 1)):  # touchdown-zone bars
                at = end + inward * (40 + k * 24 + (36 if k else 0))
                if k == 1:
                    continue  # the aiming point sits here
                for side in (-1.0, 1.0):
                    for b in range(bars):
                        p.drawRect(QRectF(at, y + side * (3.2 + b * 1.5) - 0.5, 9, 0.9))
        dash = QPen(theme.colour(theme.MARKING), 0.9)
        dash.setDashPattern([9.0, 6.0])
        p.setPen(dash)
        p.drawLine(QPointF(w0 + 52, y), QPointF(w1 - 52, y))
        font = QFont()
        font.setPointSizeF(6.5)
        font.setBold(True)
        p.setFont(font)
        p.setPen(theme.colour(theme.MARKING))
        for label, x, angle in (("25L", w1 - 27, -90.0), ("07R", w0 + 27, 90.0)):
            p.save()  # numbers read from the approach end
            p.translate(x, y)
            p.rotate(angle)
            p.drawText(QRectF(-12, -6, 24, 12), Qt.AlignmentFlag.AlignCenter, label)
            p.restore()
        p.restore()

    def _paint_taxi_lines(self, p: QPainter) -> None:
        """Yellow centrelines and the hold-short bars before the runway."""
        p.save()
        p.setTransform(self._tf)
        line = QPen(theme.colour(theme.TAXI_LINE, 220), 0.7)
        p.setPen(line)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for path in self._taxi_paths():
            p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in path]))
        for x in (EXIT_X, HOLD_X):  # two solid and two dashed lines, solid side facing in
            top = RUNWAY_Y - 17
            p.setPen(QPen(theme.colour(theme.TAXI_LINE), 0.7))
            for k in range(2):
                p.drawLine(QPointF(x - 8, top + k * 1.3), QPointF(x + 8, top + k * 1.3))
            dashed = QPen(theme.colour(theme.TAXI_LINE), 0.7)
            dashed.setDashPattern([2.0, 2.0])
            p.setPen(dashed)
            for k in range(2):
                p.drawLine(QPointF(x - 8, top + 3 + k * 1.3), QPointF(x + 8, top + 3 + k * 1.3))
        p.restore()

    def _paint_stands(self, p: QPainter) -> None:
        """Each stand: lead-in lines from the taxiway, a stop bar, its number."""
        p.save()
        p.setTransform(self._tf)
        p.setBrush(Qt.BrushStyle.NoBrush)
        font = QFont()
        font.setPointSizeF(5.5)
        font.setBold(True)
        for gate, (x, y) in self.stands.items():
            size = WIDE_BODY if gate.startswith("C") else 1.0
            p.setPen(QPen(theme.colour(theme.TAXI_LINE, 210), 0.6))
            for side in (-1.0, 1.0):
                lead = rounded(((x + side * 18, INBOUND_Y), (x, INBOUND_Y), (x, y - 4)))
                p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in lead]))
            nose = y - 12.0 * size
            p.setPen(QPen(theme.colour(theme.MARKING, 220), 0.9))
            p.drawLine(QPointF(x - 2.5, nose), QPointF(x + 2.5, nose))
            box = QPen(theme.colour(theme.BAD, 120), 0.4)
            box.setDashPattern([3.0, 2.0])
            p.setPen(box)
            p.drawRect(QRectF(x - 12.5 * size, nose - 2, 25 * size, 26 * size))
            p.setFont(font)
            p.setPen(theme.colour(theme.TAXI_LINE))
            p.drawText(
                QRectF(x + 1.5, y + 17, 22, 9),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                gate,
            )
        if any(g[0] not in TERMINALS for g in self.stands):
            p.setPen(theme.colour(theme.MARKING, 200))
            p.drawText(
                QRectF(REMOTE[0], 82, REMOTE[1] - REMOTE[0], 10),
                Qt.AlignmentFlag.AlignCenter,
                "REMOTE STANDS",
            )
        p.restore()

    def _paint_trees(self, p: QPainter, behind: bool) -> None:
        """Clumps of trees around the field: behind the terminals, or in front of the runway."""
        rng = random.Random(7 if behind else 8)
        trees: list[tuple[float, float]] = []
        if behind:
            for _ in range(70):
                trees.append((rng.uniform(-80, WIDTH + 80), rng.uniform(-40, 8)))
            for _ in range(18):
                trees.append((rng.uniform(-60, 25), rng.uniform(40, 220)))
                trees.append((rng.uniform(995, 1060), rng.uniform(30, 150)))
        else:
            for _ in range(36):
                trees.append((rng.uniform(-60, WIDTH + 60), rng.uniform(278, 330)))
        for x, y in sorted(trees, key=lambda tree: tree[1]):
            unit = self._unit(x, y)
            crown = rng.uniform(3.0, 5.5)
            base = self.project(x, y)
            top = self.project(x, y, crown * 1.4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.colour(theme.SHADOW, 60))
            p.drawEllipse(
                QPointF(base.x() + crown * unit * 0.6, base.y()), crown * unit, crown * unit * 0.45
            )
            shade = QRadialGradient(
                QPointF(top.x() - crown * unit * 0.4, top.y() - crown * unit * 0.4),
                crown * unit * 1.4,
            )
            shade.setColorAt(0.0, theme.colour(theme.TREE_LIT))
            shade.setColorAt(1.0, theme.colour(theme.TREE))
            p.setBrush(QBrush(shade))
            p.drawEllipse(top, crown * unit, crown * unit * 0.85)

    def _paint_terminals(self, p: QPainter) -> None:
        """Each terminal as a building: walls, a glass front with two floors, a roof with plant."""
        h = TERMINAL_HEIGHT
        y0, y1 = TERMINAL_BACK, TERMINAL_FRONT
        label = QFont()
        label.setPointSizeF(7.5)
        label.setBold(True)
        rng = random.Random(3)
        for letter, (x0, x1) in TERMINALS.items():
            faces = (  # back to front, so each face hides the ones behind it
                ((x1, y0, 0), (x0, y0, 0), (x0, y0, h), (x1, y0, h)),
                ((x0, y0, 0), (x0, y1, 0), (x0, y1, h), (x0, y0, h)),
                ((x1, y1, 0), (x1, y0, 0), (x1, y0, h), (x1, y1, h)),
            )
            for corners in faces:
                p.setPen(QPen(theme.colour(theme.SHADOW, 90), 0.6))
                p.setBrush(theme.colour(theme.WALL))
                p.drawPolygon(QPolygonF([self.project(*c) for c in corners]))
            front = QPolygonF(
                [self.project(x0, y1, 0), self.project(x1, y1, 0), self.project(x1, y1, h),
                 self.project(x0, y1, h)]
            )  # fmt: skip
            box = front.boundingRect()
            glass = QLinearGradient(box.topLeft(), box.bottomLeft())
            glass.setColorAt(0.0, theme.colour(theme.GLASS_SHINE))
            glass.setColorAt(0.45, theme.colour(theme.CURTAIN))
            glass.setColorAt(1.0, theme.colour(theme.WALL))
            p.setPen(QPen(theme.colour(theme.SHADOW, 90), 0.6))
            p.setBrush(QBrush(glass))
            p.drawPolygon(front)
            p.setPen(QPen(theme.colour(theme.WALL), 0.8))  # floor slabs and mullions
            for level in (0.12, 0.5, 0.88):
                p.drawLine(self.project(x0, y1, h * level), self.project(x1, y1, h * level))
            p.setPen(QPen(theme.colour(theme.WALL, 160), 0.5))
            x = x0 + 6
            while x < x1:
                p.drawLine(self.project(x, y1, h * 0.12), self.project(x, y1, h * 0.88))
                x += 6
            roof = QPolygonF([self.project(x, y, h) for x, y in
                              ((x0, y1), (x1, y1), (x1, y0), (x0, y0))])  # fmt: skip
            lit = QLinearGradient(roof.boundingRect().topLeft(), roof.boundingRect().bottomRight())
            lit.setColorAt(0.0, theme.colour(theme.ROOF_EDGE))
            lit.setColorAt(1.0, theme.colour(theme.TERMINAL))
            p.setPen(QPen(theme.colour(theme.ROOF_EDGE), 1.0))
            p.setBrush(QBrush(lit))
            p.drawPolygon(roof)
            p.setPen(QPen(theme.colour(theme.ROOF_EDGE, 160), 0.6))  # skylights
            for k in range(1, 4):
                yy = y0 + (y1 - y0) * k / 4
                p.drawLine(self.project(x0 + 8, yy, h), self.project(x1 - 8, yy, h))
            for _ in range(int((x1 - x0) / 40)):  # air-handling plant on the roof
                bx, by = rng.uniform(x0 + 10, x1 - 22), rng.uniform(y0 + 6, y1 - 20)
                self._box(p, [(bx, by), (bx + 12, by), (bx + 12, by + 8), (bx, by + 8)], h,
                          h + 3.5, theme.HVAC)  # fmt: skip
            p.setFont(label)
            p.setPen(theme.colour(theme.INK))
            centre = roof.boundingRect().center()
            p.drawText(
                QRectF(centre.x() - 110, centre.y() - 9, 220, 18),
                Qt.AlignmentFlag.AlignCenter,
                LABELS[letter],
            )

    def _paint_tower(self, p: QPainter) -> None:
        """The control tower between terminals A and B: a shaft, a glass cab, a roof."""
        x, y = TOWER_AT
        shaft = [(x - 3.5, y - 3.5), (x + 3.5, y - 3.5), (x + 3.5, y + 3.5), (x - 3.5, y + 3.5)]
        self._box(p, shaft, 0.0, TOWER_HEIGHT - 9, theme.TOWER, theme.TOWER_SHADE)
        cab = [(x - 6.5, y - 6.5), (x + 6.5, y - 6.5), (x + 6.5, y + 6.5), (x - 6.5, y + 6.5)]
        self._box(p, cab, TOWER_HEIGHT - 9, TOWER_HEIGHT - 8, theme.TOWER, theme.TOWER_SHADE)
        self._box(p, cab, TOWER_HEIGHT - 8, TOWER_HEIGHT - 2, theme.TOWER_GLASS, theme.TOWER_GLASS)
        roof = [(x - 7.5, y - 7.5), (x + 7.5, y - 7.5), (x + 7.5, y + 7.5), (x - 7.5, y + 7.5)]
        self._box(p, roof, TOWER_HEIGHT - 2, TOWER_HEIGHT, theme.TOWER, theme.TOWER_SHADE)
        p.setPen(QPen(theme.colour(theme.TOWER_SHADE), 1.0))
        p.drawLine(self.project(x, y, TOWER_HEIGHT), self.project(x, y, TOWER_HEIGHT + 7))

    def _paint_signs(self, p: QPainter) -> None:
        """A red mandatory sign at the holding point and a yellow-on-black one at the exit."""
        font = QFont()
        font.setPointSizeF(4.5)
        font.setBold(True)
        p.setFont(font)
        for x, y, text, back, ink in (
            (HOLD_X - 14, RUNWAY_Y - 26, "25L-07R", theme.SIGN_RED, theme.ON_FILL),
            (EXIT_X - 13, RUNWAY_Y - 26, "A", theme.SIGN_BLACK, theme.SIGN_YELLOW),
        ):
            for leg in (-2.5, 2.5):
                p.setPen(QPen(theme.colour(theme.SIGN_BLACK), 0.8))
                p.drawLine(self.project(x + leg, y), self.project(x + leg, y, 2.0))
            face = QPolygonF(
                [self.project(x - 5, y, 2.0), self.project(x + 5, y, 2.0),
                 self.project(x + 5, y, 5.0), self.project(x - 5, y, 5.0)]
            )  # fmt: skip
            p.setPen(QPen(theme.colour(theme.SIGN_BLACK), 0.4))
            p.setBrush(theme.colour(back))
            p.drawPolygon(face)
            p.setPen(theme.colour(ink))
            if face.boundingRect().width() > p.fontMetrics().horizontalAdvance(text) + 2:
                p.drawText(face.boundingRect(), Qt.AlignmentFlag.AlignCenter, text)

    def _paint_lights(self, p: QPainter) -> None:
        """Every fixed light, round from any angle: they show by night and dim by day."""
        x: float
        y: float
        lights: list[tuple[float, float, str, float]] = []
        for x in range(int(RUNWAY_WEST) + 4, int(RUNWAY_EAST), 24):  # runway edges
            lights += [(float(x), RUNWAY_Y - RUNWAY_HALF - 0.8, theme.EDGE_LIGHT, 1.0),
                       (float(x), RUNWAY_Y + RUNWAY_HALF + 0.8, theme.EDGE_LIGHT, 1.0)]  # fmt: skip
        for k in range(9):  # green threshold at the landing end, red at the far end
            lane = RUNWAY_Y - RUNWAY_HALF + 1.5 + k * (2 * RUNWAY_HALF - 3) / 8
            lights += [(RUNWAY_EAST + 0.8, lane, theme.NAV_GREEN, 1.0),
                       (RUNWAY_WEST - 0.8, lane, theme.BAD, 1.0)]  # fmt: skip
        for x in range(988, 1056, 7):  # approach lighting, with a crossbar
            lights.append((float(x), RUNWAY_Y, theme.EDGE_LIGHT, 1.1))
        lights += [(1012.0, RUNWAY_Y + d, theme.EDGE_LIGHT, 1.0) for d in (-9, -6, -3, 3, 6, 9)]
        for k, hue in enumerate((theme.EDGE_LIGHT, theme.EDGE_LIGHT, theme.BAD, theme.BAD)):
            lights.append(
                (RUNWAY_EAST - 66, RUNWAY_Y + RUNWAY_HALF + 4 + k * 2.4, hue, 1.0)
            )  # PAPI
        for path in self._taxi_paths():  # green centreline lights every 14 units
            total = sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))
            for k in range(int(total // 14) + 1):
                (x, y), _ = along(path, k * 14 / max(total, 1.0))
                lights.append((x, y, theme.GOOD, 0.8))
        for x in range(60, 980, 22):  # blue edge lights, clear of the junctions
            if min(abs(x - EXIT_X), abs(x - HOLD_X)) > 16:
                lights.append((float(x), INBOUND_Y + 9.5, theme.TAXI_EDGE, 0.8))
        for x in (EXIT_X, HOLD_X):  # stop bars
            lights += [(x - 6 + k * 3, RUNWAY_Y - 18, theme.BAD, 0.9) for k in range(5)]
        p.setPen(Qt.PenStyle.NoPen)
        p.save()  # floodlight pools on the apron
        p.setTransform(self._tf)
        for x in range(90, 980, 75):
            pool = QRadialGradient(QPointF(x, 118), 42)
            pool.setColorAt(0.0, theme.colour(theme.FLOOD, 70))
            pool.setColorAt(1.0, theme.colour(theme.FLOOD, 0))
            p.setBrush(QBrush(pool))
            p.drawEllipse(QPointF(x, 118), 42, 34)
        p.restore()
        for x, y, hex_code, size in lights:
            self._glow(p, self.project(x, y), self._unit(x, y) * size, hex_code)
        rng = random.Random(5)  # lit windows on both floors; a few offices are dark
        for x0, x1 in TERMINALS.values():
            x = x0 + 2.0
            while x + 4 < x1:
                for low, high in ((0.16, 0.46), (0.54, 0.84)):
                    lit = rng.random()
                    if lit < 0.25:
                        continue
                    p.setBrush(theme.colour(theme.WINDOW_LIT, int(70 + 80 * lit)))
                    p.drawPolygon(
                        QPolygonF(
                            [self.project(x, TERMINAL_FRONT, TERMINAL_HEIGHT * low),
                             self.project(x + 4, TERMINAL_FRONT, TERMINAL_HEIGHT * low),
                             self.project(x + 4, TERMINAL_FRONT, TERMINAL_HEIGHT * high),
                             self.project(x, TERMINAL_FRONT, TERMINAL_HEIGHT * high)]
                        )
                    )  # fmt: skip
                x += 6.0
        x, y = TOWER_AT
        cab = QPolygonF(
            [self.project(x - 6.5, y + 6.5, TOWER_HEIGHT - 7.5),
             self.project(x + 6.5, y + 6.5, TOWER_HEIGHT - 7.5),
             self.project(x + 6.5, y + 6.5, TOWER_HEIGHT - 2.5),
             self.project(x - 6.5, y + 6.5, TOWER_HEIGHT - 2.5)]
        )  # fmt: skip
        p.setBrush(theme.colour(theme.ACCENT, 110))
        p.drawPolygon(cab)

    def _glow(
        self,
        p: QPainter,
        centre: QPointF,
        unit: float,
        hex_code: str,
        alpha: int = 255,
        spread: float = 3.2,
    ) -> None:
        """One light: a soft halo and a bright core, scaled to the local unit."""
        halo = QRadialGradient(centre, spread * unit)
        halo.setColorAt(0.0, theme.colour(hex_code, int(150 * alpha / 255)))
        halo.setColorAt(1.0, theme.colour(hex_code, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(centre, spread * unit, spread * unit)
        p.setBrush(theme.colour(hex_code, alpha))
        p.drawEllipse(centre, 0.75 * unit, 0.75 * unit)

    def _box(
        self,
        p: QPainter,
        footprint: Sequence[Point],
        bottom: float,
        top: float,
        hex_code: str,
        side_hex: str | None = None,
    ) -> None:
        """A block standing on a footprint: far sides first, then near sides, then the top."""
        cx = sum(x for x, _ in footprint) / len(footprint)
        cy = sum(y for _, y in footprint) / len(footprint)
        unit = self._unit(cx, cy)
        low = self._flat(footprint, bottom, unit)
        high = self._flat(footprint, top, unit)
        sides = []
        n = len(footprint)
        for k in range(n):
            a, b = k, (k + 1) % n
            quad = QPolygonF([low.at(a), low.at(b), high.at(b), high.at(a)])
            sides.append(((low.at(a).y() + low.at(b).y()) / 2, quad))
        p.setPen(QPen(theme.colour(theme.SHADOW, 70), 0.4))
        p.setBrush(theme.colour(side_hex or theme.VEHICLE_SHADE))
        for _, quad in sorted(sides, key=lambda side: side[0]):
            p.drawPolygon(quad)
        p.setBrush(theme.colour(hex_code))
        p.drawPolygon(high)

    # --------------------------------------------------------------- moving parts

    def _bridges(self, p: QPainter, docked: set[str]) -> None:
        """Jet bridges: run out to the front door of a parked aircraft, drawn back otherwise."""
        for gate, (x, y) in self.stands.items():
            if gate[0] not in TERMINALS:
                continue
            size = WIDE_BODY if gate.startswith("C") else 1.0
            root = (x - 9.0 * size, TERMINAL_FRONT)
            door = (x - 4.0 * size, y - 7.6 * size) if gate in docked else (x - 9.0 * size, 92.0)
            dx, dy = door[0] - root[0], door[1] - root[1]
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length * 1.2, dx / length * 1.2
            tube = [(root[0] + nx, root[1] + ny), (door[0] + nx, door[1] + ny),
                    (door[0] - nx, door[1] - ny), (root[0] - nx, root[1] - ny)]  # fmt: skip
            p.setPen(QPen(theme.colour(theme.BRIDGE_SHADE), 0.9))
            p.drawLine(self.project(door[0], door[1]), self.project(door[0], door[1], BRIDGE_LOW))
            self._box(p, tube, BRIDGE_LOW, BRIDGE_HIGH, theme.BRIDGE, theme.BRIDGE_SHADE)
            cab = [(door[0] - 1.8, door[1] - 1.8), (door[0] + 1.8, door[1] - 1.8),
                   (door[0] + 1.8, door[1] + 1.8), (door[0] - 1.8, door[1] + 1.8)]  # fmt: skip
            self._box(p, cab, BRIDGE_LOW - 0.5, BRIDGE_HIGH + 0.5, theme.BRIDGE, theme.BRIDGE_SHADE)

    def _service(self, p: QPainter, flight: FlightView, x: float, y: float, size: float) -> None:
        """Vehicles round a parked aircraft: tractor and carts, and a fuel or catering truck."""
        seed = zlib.crc32(flight.flight_id.encode())
        heading = -math.pi / 2
        units: list[tuple[list[Point], float, str]] = []
        tractor = self._place(
            [(-4.0, 6.2), (-6.2, 6.2), (-6.2, 7.8), (-4.0, 7.8)], x, y, heading, size
        )
        units.append((tractor, 1.6, theme.TUG))
        for k in range(1 + seed % 3):
            at = -7.0 - k * 2.7
            cart = self._place(
                [(at, 6.3), (at - 2.2, 6.3), (at - 2.2, 7.7), (at, 7.7)], x, y, heading, size
            )
            units.append((cart, 1.3, theme.VEHICLE_SHADE))
        if seed % 2:
            truck = [(1.5, 6.0), (-3.0, 6.0), (-3.0, 8.4), (1.5, 8.4)]  # fuel truck under the wing
        else:
            truck = [(9.0, 2.6), (5.0, 2.6), (5.0, 4.8), (9.0, 4.8)]  # catering at the front door
        units.append((self._place(truck, x, y, heading, size), 2.4, theme.VEHICLE))
        for footprint, height, hex_code in units:
            self._box(p, footprint, 0.0, height, hex_code)

    def _road_traffic(self, p: QPainter, t: float) -> None:
        """Service vehicles driving along the airside road in front of the terminals."""
        for k in range(4):
            lane = SERVICE_ROAD[k % 2]
            heading = 0.0 if k % 2 == 0 else math.pi
            run = (t * 11.0 + k * 230.0) % 760.0
            x = 60 + run if k % 2 == 0 else 820 - run
            hex_code = theme.TUG if k % 3 == 0 else theme.VEHICLE
            body = self._place(
                [(2.4, -1.1), (-2.4, -1.1), (-2.4, 1.1), (2.4, 1.1)], x, lane, heading, 1.0
            )
            self._box(p, body, 0.0, 1.6, hex_code)

    def _placed(
        self, flights: Iterable[FlightView]
    ) -> list[tuple[float, FlightView, float, float, float, float, float]]:
        """Each aircraft's place, height, heading and size, farthest first. O(f log f)."""
        placed: list[tuple[float, FlightView, float, float, float, float, float]] = []
        for flight in flights:
            spot = self.position(flight)
            if spot is None:
                continue
            (x, y), heading = spot
            z = altitude(flight)
            size = self._size(flight)
            placed.append((self.project(x, y).y(), flight, x, y, z, heading, size))
        placed.sort(key=lambda item: (item[0], item[1].flight_id))
        return placed

    def _stand_layer(self, parked: list[FlightView], clock: int) -> QPixmap:
        """Parked aircraft with their shadows, vehicles and jet bridges. O(stands).

        Nothing on a stand moves, so this is painted when an aircraft arrives or
        leaves (or the shadows have moved on) and reused for every frame in between.
        """
        key = (
            self._ground_key,
            clock // 10,  # the shadows creep round with the sun
            tuple((f.flight_id, f.gate_id) for f in parked),
        )
        if self._stand_cache is not None and key == self._stand_key:
            return self._stand_cache
        pixmap = self._layer()
        live, self._tf = self._tf, self._frozen()
        hits: list[tuple[QPointF, str]] = []
        try:
            p = QPainter(pixmap)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            placed = self._placed(parked)
            sx, sy = sun_shift(clock)
            strength = 0.3 + 0.7 * daylight(clock)
            for _, _flight, x, y, z, heading, size in placed:
                self._shadow(p, x + sx * BODY, y + sy * BODY, z, heading, size, strength)
            for _, flight, x, y, _z, _heading, size in placed:
                self._service(p, flight, x, y, size)
            for _, flight, x, y, z, heading, size in placed:
                self._plane(p, flight, x, y, z, heading, size)
                hits.append(self._hits.pop())
            self._bridges(p, {f.gate_id or "" for f in parked})
            p.end()
        finally:
            self._tf = live
        self._stand_cache, self._stand_key, self._stand_hits = pixmap, key, hits
        return pixmap

    def _aircraft(self, p: QPainter, flights: list[FlightView], clock: int) -> None:
        """Everything on the stands (cached per minute), then the aircraft that move."""
        self._hits = []
        parked = [f for f in flights if f.phase == "at_gate"]
        self._cached(p, self._stand_layer(parked, clock))
        shift = self._shift()  # the stands were drawn into a layer with a spare edge
        self._hits = []
        for at, fid in self._stand_hits:
            here = QPointF(at.x() - CACHE_EDGE, at.y() - CACHE_EDGE)
            self._hits.append((shift.map(here) if shift is not None else here, fid))
        moving = self._placed(f for f in flights if f.phase != "at_gate")
        sx, sy = sun_shift(clock)
        strength = 0.3 + 0.7 * daylight(clock)
        for _, _flight, x, y, z, heading, size in moving:
            self._shadow(p, x + sx * (z + BODY), y + sy * (z + BODY), z, heading, size, strength)
        for _, flight, x, y, z, heading, size in moving:
            if flight.phase == "pushback":  # the tug pushing it, under the nose
                c, s = math.cos(heading), math.sin(heading)
                tx, ty = x + c * 14.5 * size, y + s * 14.5 * size
                tug = self._place(
                    [(2.2, -1.3), (-2.2, -1.3), (-2.2, 1.3), (2.2, 1.3)], tx, ty, heading, 1.0
                )
                p.setPen(QPen(theme.colour(theme.SHADOW, 160), 0.8))
                p.drawLine(
                    self.project(tx, ty, 0.8),
                    self.project(x + c * 12 * size, y + s * 12 * size, 0.8),
                )
                self._box(p, tug, 0.0, 1.6, theme.TUG)
            self._exhaust(p, flight, x, y, heading, size)
            self._smoke(p, flight, x, y, heading, size)
            self._plane(p, flight, x, y, z, heading, size)

    def bank(self, flight: FlightView) -> float:
        """How far the wings are rolled, from how fast the route is turning. O(route).

        Only in the air: an aircraft on its wheels never banks. Rolling into
        the turn is what makes a curved final approach read as flight rather
        than a shape sliding along a line.
        """
        if flight.phase not in ("approach", "take_off") or altitude(flight) <= 0.5:
            return 0.0
        step = 0.04
        p = min(flight.progress, 1.0 - step)
        here, there = (
            self.position(replace(flight, progress=p)),
            self.position(replace(flight, progress=p + step)),
        )
        if here is None or there is None:
            return 0.0
        turn = (there[1] - here[1] + math.pi) % (2 * math.pi) - math.pi
        return max(-MAX_BANK, min(MAX_BANK, -turn / step * BANK_PER_TURN))

    def _smoke(
        self, p: QPainter, flight: FlightView, x: float, y: float, heading: float, size: float
    ) -> None:
        """Tyre smoke at the main gear, from touchdown until it has blown away.

        The puff hangs over the first third of the landing roll rather than the
        first instant: at 60x a tenth of a phase goes by in a few hundredths of
        a second, which nobody can see.
        """
        if flight.phase != "landing" or flight.progress >= SMOKE_FOR:
            return
        puff = flight.progress / SMOKE_FOR
        unit = self._unit(x, y)
        p.setPen(Qt.PenStyle.NoPen)
        for wheel in GEAR_LEGS[1:]:
            for ring in range(5):  # each puff is left behind on the runway and spreads there
                grown = puff * (1.0 - ring * 0.12)
                back = -(4.0 + puff * 34.0 + ring * 5.0)
                ((px, py),) = self._place([(wheel[0] + back, wheel[1])], x, y, heading, size)
                at = self.project(px, py, 0.6 + 3.0 * grown)
                radius = unit * (1.6 + 6.5 * grown) * size
                cloud = QRadialGradient(at, radius)
                cloud.setColorAt(0.0, theme.colour(theme.SMOKE, int(105 * (1.0 - puff) ** 1.2)))
                cloud.setColorAt(1.0, theme.colour(theme.SMOKE, 0))
                p.setBrush(QBrush(cloud))
                p.drawEllipse(at, radius, radius * 0.55)

    def _exhaust(
        self, p: QPainter, flight: FlightView, x: float, y: float, heading: float, size: float
    ) -> None:
        """Jet blast behind the engines on the take-off roll."""
        if flight.phase == "take_off" and flight.progress < ROTATE_AT:
            push = 1.0 - flight.progress / ROTATE_AT
            for span in NACELLES:
                tail = self._place(
                    [(-2.0, span - 0.8), (-16.0, span - 3.2), (-16.0, span + 3.2),
                     (-2.0, span + 0.8)], x, y, heading, size,
                )  # fmt: skip
                blast = self._flat(tail, 0.4, self._unit(x, y))
                box = blast.boundingRect()
                fade = QLinearGradient(box.topRight(), box.bottomLeft())
                fade.setColorAt(0.0, theme.colour(theme.BLAST, int(70 * push)))
                fade.setColorAt(1.0, theme.colour(theme.BLAST, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(fade))
                p.drawPolygon(blast)

    def _shadow(
        self,
        p: QPainter,
        x: float,
        y: float,
        z: float,
        heading: float,
        size: float,
        strength: float,
    ) -> None:
        """The aircraft's shadow on the ground, cast by the sun and fainter the higher it flies."""
        fade = 1.0 - 0.86 * min(1.0, z / MAX_ALTITUDE)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, int(110 * fade * strength)))
        shape = QPainterPath()  # one outline, so overlapping parts are not twice as dark
        shape.setFillRule(Qt.FillRule.WindingFill)
        for part in (WINGS, TAILPLANE, FUSELAGE):
            shape.addPolygon(self._flat(self._place(part, x, y, heading, size)))
            shape.closeSubpath()
        p.drawPath(shape.simplified())

    def _solid(
        self,
        part: Iterable[Vertex],
        x: float,
        y: float,
        z: float,
        trig: tuple[float, float, float, float, float, float],
        size: float,
        unit: float,
    ) -> QPolygonF:
        """A part of an aircraft, pitched and rolled about its own axes, then projected. O(points).

        The part is given in the aircraft's frame (nose along +x, port wing
        towards -y, z up from the belly). Pitch turns it about the lateral
        axis and roll about the longitudinal one, exactly as a real body
        moves, so a flare or a banked turn is a rotation rather than a trick
        of the drawing.
        """
        cp, sp, cr, sr, ch, sh = trig
        out = QPolygonF()
        for px, py, pz in part:
            fx = px * cp - pz * sp  # pitch
            fz = px * sp + pz * cp
            fy = py * cr - fz * sr  # roll
            fz = py * sr + fz * cr
            at = self._tf.map(
                QPointF(x + (fx * ch - fy * sh) * size, y + (fx * sh + fy * ch) * size)
            )
            out.append(QPointF(at.x(), at.y() - (z + fz * size) * LIFT * unit))
        return out

    def _plane(
        self,
        p: QPainter,
        flight: FlightView,
        x: float,
        y: float,
        z: float,
        heading: float,
        size: float,
    ) -> None:
        """One aircraft as a solid body: gear, engines, wings, fuselage, tail and fin."""
        unit = self._unit(x, y)
        pitch, gear = attitude(flight)
        roll = self.bank(flight)
        trig = (
            math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll),
            math.cos(heading), math.sin(heading),
        )  # fmt: skip
        base = z + GEAR_H * gear * size  # the belly rides on the gear until it folds away
        self._hits.append((self.project(x, y, base + BODY * size), flight.flight_id))

        def body(part: Iterable[Vertex]) -> QPolygonF:
            return self._solid(part, x, y, base, trig, size, unit)

        if gear > 0.05:  # legs and wheels, dropping from the belly to the ground
            for lx, ly in GEAR_LEGS:
                leg = body(((lx, ly, 0.4),)).at(0)
                foot = QPointF(leg.x(), leg.y() + (GEAR_H * gear + 0.1) * size * LIFT * unit)
                p.setPen(QPen(theme.colour(theme.GEAR), max(0.8, unit * 0.34)))
                p.drawLine(leg, foot)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.colour(theme.TYRE))
                p.drawEllipse(foot, unit * 0.62 * size, unit * 0.55 * size)
        livery = airline_colour(flight)
        at = self.project(x, y, base)
        reach = 16.0 * unit * size
        room = QRectF(self.rect()).adjusted(0, 0, 2 * CACHE_EDGE, 2 * CACHE_EDGE)
        if not room.adjusted(-CACHE_EDGE - reach, -CACHE_EDGE - reach, reach, reach).contains(at):
            return  # nowhere near the view, on screen or in the wider cached layer
        if unit * size >= SPRITE_UNIT:
            airliner.draw(
                p, at, self._local(x, y), LIFT * unit, (pitch, roll, heading), size, livery, True
            )
            return
        sprite, middle = self._sprite(x, y, (pitch, roll, heading), size, livery)
        p.drawPixmap(QPointF(at.x() - middle, at.y() - middle), sprite)

    def _local(self, x: float, y: float) -> tuple[float, float, float, float]:
        """How plan offsets near a point become pixels: (dx/dx, dx/dy, dy/dx, dy/dy). O(1)."""
        here = self._tf.map(QPointF(x, y))
        east, south = self._tf.map(QPointF(x + 1, y)), self._tf.map(QPointF(x, y + 1))
        return (
            east.x() - here.x(), south.x() - here.x(), east.y() - here.y(), south.y() - here.y()
        )  # fmt: skip

    def _sprite(
        self, x: float, y: float, attitude_: tuple[float, float, float], size: float, livery: str
    ) -> tuple[QPixmap, float]:
        """A small aircraft drawn once and reused, and the offset of its belly. O(1) when cached.

        From afar an aircraft is a few dozen pixels, so one picture serves every
        frame until it has turned a couple of degrees or moved to another part
        of the field. That keeps a busy hour as cheap as a quiet one.
        """
        pitch, roll, heading = attitude_
        turn = round(math.degrees(heading) / 2) % 180
        nose, bank = round(math.degrees(pitch)), round(math.degrees(roll) / 2)
        column, row = round(x / 80), round(y / 40)
        ratio = self.devicePixelRatioF()
        zoom = round(self.zoom, 2)
        key = (
            livery, size, turn, nose, bank, column, row, zoom, self._fitted_for, ratio
        )  # fmt: skip
        found = self._sprites.get(key)
        if found is not None:
            return found
        ground = self._local(column * 80.0, row * 40.0)
        unit = math.hypot(ground[0], ground[2])
        middle = math.ceil(15.0 * unit * size) + 3.0
        pixmap = QPixmap(QSize(int(2 * middle * ratio), int(2 * middle * ratio)))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        p = QPainter(pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        still = (math.radians(nose), math.radians(bank * 2), math.radians(turn * 2))
        airliner.draw(
            p, QPointF(middle, middle), ground, LIFT * unit, still, size, livery, unit > 2.2
        )
        p.end()
        if len(self._sprites) >= SPRITES_KEPT:
            self._sprites.clear()
        self._sprites[key] = (pixmap, middle)
        return pixmap, middle

    def _live_lights(self, p: QPainter, flights: list[FlightView], t: float, day: float) -> None:
        """Lights that change every frame: on aircraft, the approach rabbit, the tower beacon."""
        x: float
        y: float
        night = 1.0 - day
        for x in range(1053, 987, -7):  # sequenced flashers racing towards the threshold
            if int((t % 0.5) / 0.5 * 10) == (1053 - x) // 7:
                self._glow(
                    p, self.project(x, RUNWAY_Y), self._unit(x, RUNWAY_Y) * 2.0, theme.LANDING_LIGHT
                )
        tx, ty = TOWER_AT
        if blink(t, 2.0, 0.15) or blink(t, 2.0, 0.15, 1.0):
            hue = theme.LANDING_LIGHT if blink(t, 2.0, 0.15) else theme.NAV_GREEN
            self._glow(p, self.project(tx, ty, TOWER_HEIGHT + 7), self._unit(tx, ty) * 2.2, hue)
        for flight in flights:
            if flight.phase not in ENGINES_ON:
                continue
            spot = self.position(flight)
            if spot is None:
                continue
            (x, y), heading = spot
            z = altitude(flight)
            size = self._size(flight)
            unit = self._unit(x, y)
            off = offset_of(flight.flight_id)
            c, s = math.cos(heading), math.sin(heading)
            if flight.phase in ON_RUNWAY or flight.phase in ("taxi_in", "taxi_out"):
                reach = 46.0 if flight.phase in ON_RUNWAY else 16.0
                self._beam(p, x, y, z, heading, size, reach, night)
            _pitch, gear = attitude(flight)
            base = z + GEAR_H * gear * size
            port, starboard = self._place(WINGTIPS, x, y, heading, size)
            for (wx, wy), hue in ((port, theme.NAV_RED), (starboard, theme.NAV_GREEN)):
                tip = self.project(wx, wy, base + 0.75 * size)
                self._glow(p, tip, unit * 0.7, hue, int(120 + 135 * night))
                if flight.phase in ON_RUNWAY and strobe(t, off):
                    self._glow(p, tip, unit * 1.4, theme.ON_FILL)
            if blink(t, 1.0, 0.12, off):  # anti-collision beacon on the spine
                spine = self.project(
                    x + c * 2.5 * size, y + s * 2.5 * size, base + BODY * size + 0.4
                )  # ahead of the wing, well clear of the status fin behind it
                self._glow(p, spine, unit * 0.7, theme.NAV_RED, spread=1.8)

    def _beam(
        self,
        p: QPainter,
        x: float,
        y: float,
        z: float,
        heading: float,
        size: float,
        reach: float,
        night: float,
    ) -> None:
        """Landing or taxi lights: a cone of light on the ground ahead of the nose."""
        if z > 25:
            nose = self.project(
                x + math.cos(heading) * 12 * size, y + math.sin(heading) * 12 * size, z
            )
            beam = QRadialGradient(nose, 20.0)
            beam.setColorAt(0.0, theme.colour(theme.LANDING_LIGHT, int(60 + 120 * night)))
            beam.setColorAt(1.0, theme.colour(theme.LANDING_LIGHT, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(beam))
            p.drawEllipse(nose, 20.0, 20.0)
            return
        cone = self._place(
            [(12.0, -0.3), (12 + reach, -reach * 0.2), (12 + reach, reach * 0.2), (12.0, 0.3)],
            x, y, heading, size,
        )  # fmt: skip
        polygon = self._flat(cone)
        start, end = polygon.at(0), (polygon.at(1) + polygon.at(2)) / 2
        light = QLinearGradient(start, end)
        light.setColorAt(
            0.0,
            theme.colour(
                theme.LANDING_LIGHT, int((10 + 90 * night) * (1.0 if reach > 20 else 0.6))
            ),
        )
        light.setColorAt(1.0, theme.colour(theme.LANDING_LIGHT, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(light))
        p.drawPolygon(polygon)

    # ------------------------------------------------------------ labels and HUD

    def _labels(self, p: QPainter, flights: list[FlightView]) -> None:
        """Callsign tags on everything that moves, the selection ring and its route ahead.

        Tags are placed rather than simply drawn: each one goes beside its
        aircraft, never on top of it, in the first of four corners that is
        free, kept inside the view, and dropped altogether when the traffic is
        too thick for it to fit anywhere. Otherwise busy hours, which are the
        ones worth showing, turn into a pile of half-overdrawn callsigns.
        """
        room = QRectF(self.rect())
        font = QFont()
        font.setPointSizeF(7)
        font.setBold(True)
        p.setFont(font)
        moving = sum(f.phase != "at_gate" for f in flights)
        wanted: list[tuple[int, QPointF, FlightView]] = []
        seen: list[tuple[QPointF, QPointF, FlightView]] = []
        for flight in flights:
            spot = self.position(flight)
            if spot is None:
                continue
            (x, y), _ = spot
            size = self._size(flight)
            at = self.project(x, y, altitude(flight) + (GEAR_H + BODY) * size)
            if not room.adjusted(-40, -40, 40, 40).contains(at):
                continue  # zoomed in: nothing to say about what is off screen
            (x, y), heading = spot
            tail = self.project(
                x - math.cos(heading) * 15.5 * size, y - math.sin(heading) * 15.5 * size,
                altitude(flight),
            )  # fmt: skip
            seen.append((at, tail, flight))
            chosen = flight.flight_id == self.selected
            if chosen:
                self._route(p, flight)
            if flight.flight_id == self.hovered and not chosen:
                p.setPen(QPen(theme.colour(theme.INK, 160), 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(at, 14.0, 14.0)
            if chosen:
                rank = 0
            elif flight.flight_id == self.hovered:
                rank = 1
            elif flight.phase in ON_RUNWAY:
                rank = 2
            elif flight.phase == "at_gate":
                continue  # a parked aircraft is named by its stand already
            else:
                rank = 3
            if rank == 3 and self.zoom < 1.6 and moving > 16:
                continue  # too far out and too busy for every taxiing callsign
            wanted.append((rank, at, flight))
        taken: list[QRectF] = []
        tagged: set[str] = set()
        reach = 9.0 * self._unit(WIDTH / 2, TAXIWAY_Y)  # half an aircraft, in pixels
        bodies = [QRectF(at.x() - reach, at.y() - reach * 0.6, 2 * reach, 1.2 * reach)
                  for at, _, _ in seen]  # fmt: skip
        for _rank, at, flight in sorted(wanted, key=lambda item: (item[0], item[2].flight_id)):
            box = self._place_tag(p, at, flight.flight_id, [*taken, *bodies], room, reach)
            if box is None:  # no clear ground anywhere near: over an aircraft, then
                box = self._place_tag(p, at, flight.flight_id, taken, room, reach)
            if box is None:
                continue
            tagged.add(flight.flight_id)
            taken.append(box.adjusted(-2, -2, 2, 2))
            self._tag(p, at, box, flight)
        for _, tail, flight in seen:  # everyone else still shows whether it is late
            if flight.flight_id not in tagged:
                p.setPen(QPen(theme.colour(theme.GLASS, 220), 1.0))
                p.setBrush(theme.colour(status_colour(flight)))
                p.drawEllipse(tail, 2.8, 2.8)

    @staticmethod
    def _place_tag(
        p: QPainter,
        at: QPointF,
        text: str,
        taken: list[QRectF],
        bounds: QRectF,
        reach: float = 12.0,
    ) -> QRectF | None:
        """Where this callsign fits beside its aircraft, or None if nowhere does. O(taken)."""
        width = 20.0 + p.fontMetrics().horizontalAdvance(text)  # the callsign and its status dot
        near, up, down = (
            max(12.0, reach * 0.5),
            -max(26.0, reach * 0.7 + 16),
            max(12.0, reach * 0.7),
        )
        far = -near - width
        for dx, dy in ((near, up), (far, up), (near, down), (far, down), (near, up - 18)):
            box = QRectF(at.x() + dx, at.y() + dy, width, 15)
            if box.left() < bounds.left() + 2 or box.right() > bounds.right() - 2:
                continue
            if box.top() < bounds.top() + 2 or box.bottom() > bounds.bottom() - 2:
                continue
            if any(box.intersects(other) for other in taken):
                continue
            return box
        return None

    def _route(self, p: QPainter, flight: FlightView) -> None:
        """A dotted preview of where the selected aircraft goes next."""
        points: list[QPointF] = []
        for k in range(25):
            ahead = replace(
                flight, progress=min(1.0, flight.progress + (1.0 - flight.progress) * k / 24)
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

    def _tag(self, p: QPainter, at: QPointF, box: QRectF, flight: FlightView) -> None:
        """A dark-glass callsign tag in its placed box, on a leader line to the aircraft."""
        chosen = flight.flight_id == self.selected
        corner = QPointF(
            box.left() if box.center().x() > at.x() else box.right(),
            box.bottom() if box.center().y() < at.y() else box.top(),
        )
        p.setPen(QPen(theme.colour(theme.ACCENT if chosen else theme.LINE), 0.9))
        p.drawLine(at + (corner - at) * 0.4, corner)
        p.setBrush(theme.colour(theme.GLASS, 225))
        p.drawRoundedRect(box, 3, 3)
        p.setPen(theme.colour(theme.ACCENT if chosen else theme.INK))
        p.drawText(box.adjusted(11, 0, 0, 0), Qt.AlignmentFlag.AlignCenter, flight.flight_id)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(status_colour(flight)))
        p.drawEllipse(QPointF(box.left() + 8, box.center().y()), 2.8, 2.8)
        if chosen:
            p.setPen(QPen(theme.colour(theme.ACCENT), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(at, 15.0, 15.0)

    def _weather(self, p: QPainter, t: float) -> None:
        """A wash over the sky by weather; falling rain; lightning in a storm."""
        if self.snapshot is None:
            return
        weather = self.snapshot.weather
        tint = theme.WASH.get(weather, theme.WASH["clear"])
        w, h = float(self.width()), float(self.height())
        down = QLinearGradient(QPointF(0, 0), QPointF(0, h))
        down.setColorAt(0.0, theme.colour(tint, 170 if weather == "storm" else 70))
        down.setColorAt(0.7, theme.colour(tint, 0))
        p.fillRect(QRectF(0, 0, w, h), QBrush(down))
        if weather == "storm":  # haze thickening toward the right
            haze = QLinearGradient(QPointF(w * 0.35, 0), QPointF(w, 0))
            haze.setColorAt(0.0, theme.colour(tint, 0))
            haze.setColorAt(1.0, theme.colour(tint, 150))
            p.fillRect(QRectF(0, 0, w, h), QBrush(haze))
        if weather not in ("rain", "storm"):
            return
        rng = random.Random(11)  # each drop keeps its own lane; time moves it down
        heavy = weather == "storm"
        p.setPen(QPen(theme.colour(theme.MUTED, 95 if heavy else 70), 1.0))
        fall, drift = (900.0, 260.0) if heavy else (700.0, 160.0)
        for _ in range(150 if heavy else 90):
            x0, y0, speed = rng.uniform(0, w + 200), rng.uniform(0, h), rng.uniform(0.8, 1.2)
            y = (y0 + t * fall * speed) % (h + 20) - 20
            x = (x0 - t * drift * speed) % (w + 200) - 100
            p.drawLine(QPointF(x, y), QPointF(x - 5, y + 15))
        if heavy and lightning(t):
            p.fillRect(QRectF(0, 0, w, h), theme.colour(theme.LIGHTNING, 70))
            bolt = random.Random(int(t / 0.7))
            x = bolt.uniform(w * 0.2, w * 0.9)
            y = 0.0
            points = [QPointF(x, y)]
            floor = self.project(500.0, -40.0).y()
            while y < floor:
                x += bolt.uniform(-14, 14)
                y += bolt.uniform(8, 18)
                points.append(QPointF(x, min(y, floor)))
            p.setPen(QPen(theme.colour(theme.LIGHTNING, 230), 1.6))
            p.drawPolyline(QPolygonF(points))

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
        cursor = 10.0
        if w > 980:
            cursor = self._pill(p, QPointF(cursor, 10), "KHI   RWY 25L/07R", theme.MUTED) + 6
        self._buttons = []
        for label, text, on in (
            ("out", "–", False),
            ("zoom", f"{self.zoom:.1f}x", False),
            ("in", "+", False),
            ("follow", "FOLLOW", self.follow),
            ("reset", "RESET", False),
        ):
            colour = theme.BACKGROUND if on else theme.INK
            right = self._pill(p, QPointF(cursor, 10), text, colour, fill=on)
            if label != "zoom":
                self._buttons.append((QRectF(cursor, 10, right - cursor, 18), label))
            cursor = right + 4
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
            hint = "CLICK AN AIRCRAFT   drag to pan   scroll to zoom"
            self._pill(p, QPointF(10, h - 28), hint, theme.MUTED)
        else:
            drawn = next((f for f in self.on_field() if f.flight_id == chosen.flight_id), chosen)
            phase = PHASE_NAMES.get(drawn.phase or "", "")
            if self.control.held(chosen.flight_id, self.minute()):
                phase = "WAITING FOR A GAP"
            stand = f"   {chosen.gate_id}" if chosen.gate_id else ""
            if phase == "AT GATE" and chosen.gate_id:
                phase, stand = "AT GATE", f" {chosen.gate_id}"
            tail = "   FOLLOWING" if self.follow else "   F TO FOLLOW"
            text = f"SELECTED   {chosen.flight_id}   {phase or 'MOVING'}{stand}{tail}"
            self._pill(p, QPointF(10, h - 28), text, theme.ACCENT)
        light = daylight(self.snapshot.clock)
        period = "DAY" if light >= 1 else "NIGHT" if light <= 0 else "TWILIGHT"
        clock = f"{theme.clock(self.snapshot.clock)}   {period}   {self.snapshot.weather.upper()}"
        advance = p.fontMetrics().horizontalAdvance(clock)
        self._pill(p, QPointF(w - 30 - advance, h - 28), clock, theme.INK)

    def _pill(
        self, p: QPainter, at: QPointF, text: str, hex_code: str, fill: bool = False
    ) -> float:
        """A dark-glass pill with text in it; returns the x it ends at. O(1)."""
        box = QRectF(at.x(), at.y(), 20 + p.fontMetrics().horizontalAdvance(text), 18)
        self._glass(p, box, fill)
        p.setPen(theme.colour(hex_code))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        return box.right()

    @staticmethod
    def _glass(p: QPainter, box: QRectF, fill: bool = False) -> None:
        p.setPen(QPen(theme.colour(theme.ACCENT if fill else theme.LINE), 1.0))
        p.setBrush(theme.colour(theme.ACCENT if fill else theme.GLASS, 255 if fill else 215))
        p.drawRoundedRect(box, 4, 4)

    def _selected_flight(self) -> FlightView | None:
        if self.snapshot is None or self.selected is None:
            return None
        return next((f for f in self.snapshot.flights if f.flight_id == self.selected), None)

    # ---------------------------------------------------------------- animation

    def _animate(self) -> None:
        """Repaint for the next frame; faster while aircraft are gliding between minutes."""
        self.timer.setInterval(FRAME_MS if self.frame_fraction() < 1.0 else IDLE_MS)
        self.update()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt's name)
        self.timer.start(FRAME_MS)
        super().showEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802 (Qt's name)
        self.timer.stop()
        super().hideEvent(event)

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

    def button_at(self, point: QPointF) -> str | None:
        """The HUD button under a widget point, if any. O(buttons)."""
        return next((name for box, name in self._buttons if box.contains(point)), None)

    def press_button(self, name: str) -> None:
        """Do what a HUD button says. O(1)."""
        centre = QPointF(self.width() / 2, self.height() / 2)
        if name == "in":
            self.zoom_about(centre, 1.4)
        elif name == "out":
            self.zoom_about(centre, 1 / 1.4)
        elif name == "follow":
            self.set_follow(not self.follow)
        elif name == "reset":
            self.reset_view()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        button = self.button_at(event.position())
        if button is not None:
            self.press_button(button)
            return
        self._press, self._panned = event.position(), False
        flight_id = self.flight_at(event.position())
        if flight_id is not None:
            self.selected = flight_id
            self.flight_clicked.emit(flight_id)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        self._press, self._panned = None, False

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        if self.button_at(event.position()) is None:
            self.reset_view()

    def wheelEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        steps = event.angleDelta().y()  # type: ignore[attr-defined]
        if steps:
            self.follow = False  # the user is taking the camera back
            self.zoom_about(event.position(), ZOOM_STEP**steps)  # type: ignore[attr-defined]

    def keyPressEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        key = event.key()  # type: ignore[attr-defined]
        centre = QPointF(self.width() / 2, self.height() / 2)
        step = 60.0
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_about(centre, 1.4)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.zoom_about(centre, 1 / 1.4)
        elif key == Qt.Key.Key_F:
            self.set_follow(not self.follow)
        elif key in (Qt.Key.Key_R, Qt.Key.Key_Home):
            self.reset_view()
        elif key == Qt.Key.Key_Left:
            self.pan_by(step, 0)
        elif key == Qt.Key.Key_Right:
            self.pan_by(-step, 0)
        elif key == Qt.Key.Key_Up:
            self.pan_by(0, step)
        elif key == Qt.Key.Key_Down:
            self.pan_by(0, -step)
        else:
            super().keyPressEvent(event)  # type: ignore[arg-type]

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        if self._press is not None and event.buttons() != Qt.MouseButton.NoButton:
            move = event.position() - self._press
            if self._panned or math.hypot(move.x(), move.y()) > DRAG_SLOP:
                self._press, self._panned, self.follow = event.position(), True, False
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                QToolTip.hideText()
                self.pan_by(move.x(), move.y())
                return
        flight_id = self.flight_at(event.position())
        self.hovered = flight_id
        if self.button_at(event.position()) is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            QToolTip.hideText()
            return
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
            shown = next((f for f in self.on_field() if f.flight_id == flight_id), flight)
            late = f", {flight.delay} min late" if flight.delay else ""
            gate = f", gate {flight.gate_id}" if flight.gate_id else ""
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{flight_id}  {flight.origin} to {flight.destination}\n"
                f"{PHASE_NAMES.get(shown.phase or '', '')}{gate}{late}",
                self,
            )

    def leaveEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        self.hovered = None
        self.unsetCursor()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt's name)
        self._fitted_for = (-1, -1)
        super().resizeEvent(event)


@lru_cache(maxsize=1)
def _noise() -> QPixmap:
    """A tile of fine grain, darker and lighter specks, that repeats without a seam. O(1)."""
    side = 256
    rng = np.random.default_rng(9)
    grain = np.zeros((side, side))
    for blur, weight in ((1, 0.45), (4, 0.30), (16, 0.25)):  # specks, clumps, and drifts
        layer = rng.standard_normal((side, side))
        for axis in (0, 1):
            layer = np.mean([np.roll(layer, k, axis=axis) for k in range(blur)], axis=0)
        grain += weight * layer / layer.std()
    alpha = np.clip(np.abs(grain) * 22, 0, 80).astype(np.uint8)
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 3] = alpha
    pixels[..., :3] = np.where(grain > 0, alpha, 0)[..., None]  # premultiplied white, or black
    data = pixels.tobytes()
    picture = QImage(data, side, side, 4 * side, QImage.Format.Format_ARGB32_Premultiplied)
    return QPixmap.fromImage(picture.copy())


def _mix(a: str, b: str, f: float) -> QColor:
    """The colour a fraction ``f`` of the way from ``a`` to ``b``. O(1)."""
    ca, cb = QColor(a), QColor(b)
    return QColor(
        round(ca.red() + (cb.red() - ca.red()) * f),
        round(ca.green() + (cb.green() - ca.green()) * f),
        round(ca.blue() + (cb.blue() - ca.blue()) * f),
    )
