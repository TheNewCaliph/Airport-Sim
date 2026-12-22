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
minute; in between, the picture runs through that minute smoothly, at up to
60 frames a second.

Light and weather
-----------------
Everything that stands still, and the light on it, is in ``aom.ui.scenery``. The
simulated clock sets the time of day, and whatever moves is lit by where it is:
bright under a floodlight, blue in the moonlight beside the runway. Aircraft
carry navigation lights, a beacon that reddens the ground when their engines run,
strobes on the runway, and landing lights that reach down through the air. Rain
falls and splashes, wet paving shines, and storms fork lightning over the town.
Blinking runs on real time, so it looks the same at any speed.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache, partial

from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QHideEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QRegion,
    QResizeEvent,
    QShowEvent,
    QTransform,
)
from PySide6.QtWidgets import QToolTip, QWidget

from aom.engine.snapshot import FlightView, Snapshot
from aom.ui import airliner, theme
from aom.ui.plan import (
    APRON_LANE_Y,
    BRIDGE_HIGH,
    BRIDGE_LOW,
    CACHE_EDGE,
    EXIT_X,
    HEIGHT,
    HOLD_X,
    HOLD_Y,
    INBOUND_Y,
    LIFT,
    REMOTE,
    REMOTE_Y,
    RUNWAY_HALF,
    RUNWAY_Y,
    SERVICE_ROAD,
    STAND_Y,
    TAXIWAY_Y,
    TERMINAL_BACK,
    TERMINAL_FRONT,
    TERMINAL_HEIGHT,
    TERMINALS,
    TOWER_AT,
    TOWER_HEIGHT,
    TURN,
    WIDE_BODY,
    WIDTH,
    Point,
    along,
    rounded,
)
from aom.ui.scenery import AVENUE_Y, BOULEVARD_Y, PERIMETER_Y, Scenery, flood, pool_picture
from aom.ui.traffic import GroundControl

# ---------------------------------------------------------------- the camera
TILT = 55.0  # degrees the plan is tilted back
YAW = -10.0  # degrees the plan is turned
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
ZOOM_EASE = 0.25  # how much of a zoom still to come is done each frame

# ------------------------------------------------------------------- heights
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
MERGE = 52.0  # how far along the apron lane a departure takes to join taxiway A
PUSH_CLEAR = 22.0  # how far a pushback swings the tail along the taxiway
ROTATE_AT = 0.5  # fraction of the take-off spent rolling before the wheels leave
SMOKE_FOR = 0.34  # how much of the landing roll still carries tyre smoke
FRAME_MS = 16  # sixty frames a second where the computer can keep up
SLOW_FRAME_MS = 33  # thirty where it cannot
IDLE_MS = 40  # when no aircraft moves; road traffic, lights and rain still do
BUSY_MS = 9.0  # a frame that takes longer than this to paint is too slow for sixty
STAND_MS = 5.0  # how much of a frame goes into redrawing the stands for a new camera
BRIDGE_MINUTES = 0.9  # how long a jet bridge takes to run out or draw back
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
CITIES = {
    "KHI": "Karachi", "LHE": "Lahore", "ISB": "Islamabad", "PEW": "Peshawar", "MUX": "Multan",
    "SKT": "Sialkot", "UET": "Quetta", "LYP": "Faisalabad", "DXB": "Dubai", "AUH": "Abu Dhabi",
    "SHJ": "Sharjah", "DOH": "Doha", "MCT": "Muscat", "RUH": "Riyadh", "JED": "Jeddah",
    "IST": "Istanbul", "LHR": "London",
}  # fmt: skip
NEWS_ORDER = ("take_off", "landing", "approach", "pushback", "holding", "taxi_in", "taxi_out")
NEWS_FOR = 2.5  # seconds a line of news stays up, at least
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


def wing_state(flight: FlightView) -> int:
    """Clean at the stand, flaps for flying slowly, spoilers up after touchdown. O(1)."""
    if flight.phase == "landing":
        return airliner.SPOILERS
    if flight.phase in ("approach", "taxi_out", "holding", "take_off"):
        return airliner.FLAPS
    if flight.phase == "taxi_in" and flight.progress < 0.25:
        return airliner.FLAPS
    return airliner.CLEAN


def in_words(flight: FlightView) -> str:
    """What an aircraft is doing, the way somebody at the window would say it. O(1)."""
    name = flight.flight_id
    here, there = CITIES.get(flight.origin, flight.origin), flight.destination
    there = CITIES.get(there, there)
    gate = flight.gate_id or "its stand"
    said = {
        "take_off": f"{name} is taking off for {there}",
        "landing": f"{name} from {here} is landing",
        "approach": f"{name} from {here} is on final approach",
        "pushback": f"{name} is pushing back from {gate}, bound for {there}",
        "holding": f"{name} to {there} is waiting for the runway",
        "taxi_in": f"{name} from {here} is taxiing to {gate}",
        "taxi_out": f"{name} to {there} is taxiing out",
    }.get(flight.phase or "", f"{name} is parked at {gate}")
    return f"{said}, {flight.delay} min late" if flight.delay >= 5 else said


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


@lru_cache(maxsize=1)
def _cloud() -> QPixmap:
    """The shadow of a cloud: a few soft blots run together. O(1) when cached."""
    picture = QPixmap(256, 128)
    picture.fill(Qt.GlobalColor.transparent)
    p = QPainter(picture)
    p.setPen(Qt.PenStyle.NoPen)
    rng = random.Random(8)
    for _ in range(16):
        r = rng.uniform(26, 48)
        at = QPointF(rng.uniform(r, 256 - r), 64 + rng.uniform(-14, 14))
        blot = QRadialGradient(at, r)
        blot.setColorAt(0.0, theme.colour(theme.SHADOW, 34))
        blot.setColorAt(1.0, theme.colour(theme.SHADOW, 0))
        p.setBrush(QBrush(blot))
        p.drawEllipse(at, r, r)
    p.end()
    return picture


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


class AirportView(QWidget, Scenery):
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
        self._start_scenery()
        self._stand_cache: QPixmap | None = None
        self._stand_key: tuple[object, ...] | None = None
        self._stand_camera: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._stand_box = QRectF()  # the part of the layer that has anything in it
        self._news: tuple[str, str, float] = ("", "", -math.inf)  # flight, text, since when
        self._reach: dict[str, float] = {}  # how far out each jet bridge is
        self._reach_at = math.inf  # and the minute that was true
        self._stand_work: Iterator[None] | None = None
        self._stand_hits: list[tuple[QPointF, str]] = []
        self._glide: tuple[QPointF, float] | None = None  # a zoom still under way
        self._homing = False  # gliding back to the whole field
        self._tag_at: dict[str, tuple[QPointF, QPointF]] = {}  # each tag's wish, and where it is
        self._veils: dict[tuple[object, ...], QPixmap] = {}
        self._cost = SLOW_FRAME_MS / 4.0  # how long a frame has been taking, in milliseconds
        self._interval = SLOW_FRAME_MS
        self._press: QPointF | None = None
        self._panned = False
        self._buttons: list[tuple[QRectF, str]] = []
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
        """Back to the whole field at once, and stop following. O(1)."""
        self.follow = self._homing = False
        self._glide = None
        self.zoom = MIN_ZOOM
        self.offset = QPointF()
        self._apply_camera()
        self.update()

    def glide_zoom(self, at: QPointF, factor: float) -> None:
        """Zoom by ``factor`` over the next few frames, starting right away. O(1)."""
        self._homing = False
        left = self._glide[1] if self._glide is not None else 0.0
        self._glide = (QPointF(at), left + math.log(factor))
        self._glide_on(0.35)

    def glide_home(self) -> None:
        """Back to the whole field, smoothly. O(1)."""
        self.follow, self._glide, self._homing = False, None, True
        self.update()

    def _aim(self) -> tuple[float, float, float]:
        """Where the camera will be once it stops: what is worth painting next. O(1)."""
        if self._homing:
            return (MIN_ZOOM, 0.0, 0.0)
        if self._glide is None:
            return self._camera_now()
        kept = self.zoom, self.offset, self._tf
        self.zoom_about(self._glide[0], math.exp(self._glide[1]))
        aim = self._camera_now()
        self.zoom, self.offset, self._tf = kept
        return aim

    def settle(self) -> None:
        """Finish any camera movement now. O(1)."""
        if self._homing:
            self.reset_view()
        elif self._glide is not None:
            self._glide_on(1.0)

    def _glide_on(self, share: float) -> None:
        """Do this share of the zoom that is still to come. O(1)."""
        if self._glide is None:
            return
        at, left = self._glide
        before = self.zoom
        self.zoom_about(at, math.exp(left * share))
        left *= 1.0 - share
        stuck = self.zoom == before and self.zoom in (MIN_ZOOM, MAX_ZOOM)
        self._glide = None if abs(left) < 0.004 or stuck else (at, left)

    def set_follow(self, on: bool) -> None:
        """Follow the selected aircraft, pulling in close enough to see it. O(1)."""
        self.follow = on and self.selected is not None
        if self.follow:
            self._homing = False
            if self.zoom < FOLLOW_ZOOM:
                centre = QPointF(self.width() / 2, self.height() / 2)
                self._glide = (centre, math.log(FOLLOW_ZOOM / self.zoom))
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
        """Carry on with a zoom, a return, or following an aircraft. O(flights)."""
        frames = self._interval / SLOW_FRAME_MS  # the same speed at sixty frames as at thirty
        self._glide_on(1.0 - (1.0 - ZOOM_EASE) ** frames)
        if self._homing:
            keep = (1.0 - ZOOM_EASE) ** frames
            self.zoom = MIN_ZOOM + (self.zoom - MIN_ZOOM) * keep
            self.offset = self.offset * keep
            self._apply_camera()
            if self.zoom - MIN_ZOOM < 0.01 and self.offset.manhattanLength() < 1.0:
                self.reset_view()
        if not self.follow:
            return
        target = self._tracked()
        if target is None:
            self.follow = False
            return
        ease = 1.0 - (1.0 - FOLLOW_EASE) ** frames
        want_x = self.width() / 2 - target.x() * self.zoom
        want_y = self.height() / 2 - target.y() * self.zoom
        self.offset = QPointF(
            self.offset.x() + (want_x - self.offset.x()) * ease,
            self.offset.y() + (want_y - self.offset.y()) * ease,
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
        started = time.perf_counter()
        self._fit()
        self._advance_camera()
        clock = self.snapshot.clock if self.snapshot else 720
        minute = self.minute() if self.snapshot else 720.0
        weather = self.snapshot.weather if self.snapshot else "clear"
        day = daylight(minute)
        t = self.now()
        self._relight(1.0 - day, golden(minute), weather)
        field = self._keep_field()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if self._wide is not None and not self._covers(field.camera):
                shift = self._shift_from(field.camera)
                layer = QRectF(self.rect()).adjusted(
                    -CACHE_EDGE, -CACHE_EDGE, CACHE_EDGE, CACHE_EDGE
                )
                hole = (
                    (shift.mapRect(layer) if shift else layer)
                    .toAlignedRect()
                    .adjusted(2, 2, -2, -2)
                )
                painter.setClipRegion(QRegion(self.rect()).subtracted(QRegion(hole)))
                self._slide(painter, self._baked(self._wide), self._wide.camera)
                painter.setClipping(False)
            self._slide(painter, self._baked(field), field.camera)
            self._live = True  # from here on everything is lit where it stands
            flights = self.on_field()
            if weather == "clear" and day > 0.3:
                self._cloud_shadows(painter, t, day)
            self._town_traffic(painter, t, 1.0 - day)
            self._road_traffic(painter, t, 1.0 - day)
            self._aircraft(painter, flights, clock)
            self._crew(painter, flights, t)
            self._live_lights(painter, flights, t, day)
            self._weather(painter, t)
            self._labels(painter, flights)
            self._hud(painter)
        finally:
            painter.end()  # an open painter would take the whole program down with it
        self._cost += ((time.perf_counter() - started) * 1000 - self._cost) * 0.1

    def _slide(
        self,
        p: QPainter,
        layer: QPixmap,
        camera: tuple[float, float, float],
        part: QRectF | None = None,
    ) -> None:
        """Draw a layer painted for an older camera where it belongs now. O(pixels).

        ``part`` is the only area of the layer with anything in it, if that is known.
        """
        ratio = layer.devicePixelRatio()
        whole = QRectF(0, 0, layer.width() / ratio, layer.height() / ratio)
        box = whole if part is None else QRectF(part.intersected(whole).toAlignedRect())
        if box.isEmpty():
            return
        source = QRectF(box.x() * ratio, box.y() * ratio, box.width() * ratio, box.height() * ratio)
        target = box.translated(-CACHE_EDGE, -CACHE_EDGE)
        shift = self._shift_from(camera)
        if shift is None:
            p.drawPixmap(target, layer, source)
            return
        p.save()
        if camera[0] == self._camera_now()[0]:  # only panned: whole pixels keep it sharp
            p.translate(round(shift.dx()), round(shift.dy()))
        else:
            p.setTransform(shift, True)
        p.drawPixmap(target, layer, source)
        p.restore()

    def _shift(self) -> QTransform | None:
        """What moves the ground being shown from its own camera to the one now. O(1)."""
        return None if self._field is None else self._shift_from(self._field.camera)

    def _stretch(self) -> float:
        """How far the ground being shown has had to move to keep up, in pixels. O(1)."""
        shift = self._shift()
        if shift is None:
            return 0.0
        box = QRectF(self.rect())
        corners = (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight())
        return max(math.dist((c.x(), c.y()), (shift.map(c).x(), shift.map(c).y())) for c in corners)

    def _layer(self) -> QPixmap:
        """An empty layer, the widget plus a spare edge on every side. O(pixels)."""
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

    # --------------------------------------------------------------- moving parts

    def _bridge(self, p: QPainter, gate: str, reach: float) -> None:
        """One jet bridge: from the terminal wall to the front door of the aircraft."""
        x, y = self.stands[gate]
        size = WIDE_BODY if gate.startswith("C") else 1.0
        root = (x - 9.0 * size, TERMINAL_FRONT)
        home, out = (x - 9.5 * size, 91.0), (x - 3.2 * size, y - 7.6 * size)
        door = (home[0] + (out[0] - home[0]) * reach, home[1] + (out[1] - home[1]) * reach)
        dx, dy = door[0] - root[0], door[1] - root[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length * 1.2, dx / length * 1.2
        tube = [(root[0] + nx, root[1] + ny), (door[0] + nx, door[1] + ny),
                (door[0] - nx, door[1] - ny), (root[0] - nx, root[1] - ny)]  # fmt: skip
        unit = self._unit(x, y)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, 60))
        p.drawPolygon(self._flat([(a + 1.6, b + 1.2) for a, b in tube]))
        p.setPen(QPen(self._tone(theme.BRIDGE_SHADE, x, y), max(0.8, 0.8 * unit)))
        leg = (root[0] + dx * 0.82, root[1] + dy * 0.82)
        p.drawLine(self.project(*leg), self.project(*leg, BRIDGE_LOW))
        self._box(p, tube, BRIDGE_LOW, BRIDGE_HIGH, theme.BRIDGE, theme.BRIDGE_SHADE)
        night = self._lighting[0]
        middle = (BRIDGE_LOW + BRIDGE_HIGH) / 2 + 0.2
        side = tube[2:] if tube[2][0] < tube[1][0] else tube[:2]
        glass = QPen(
            theme.colour(theme.WARM_ROOM if night > 0.3 else theme.CURTAIN), max(0.7, 0.7 * unit)
        )
        p.setPen(glass)  # a strip of window along the side that shows
        p.drawLine(self.project(*side[0], middle), self.project(*side[1], middle))
        cab = [(door[0] - 1.9, door[1] - 1.9), (door[0] + 1.9, door[1] - 1.9),
               (door[0] + 1.9, door[1] + 1.9), (door[0] - 1.9, door[1] + 1.9)]  # fmt: skip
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

    def _road_traffic(self, p: QPainter, t: float, night: float) -> None:
        """Baggage trains, a bus and a fuel truck on the airside road, lights on after dark."""
        for k in range(6):
            eastbound = k % 2 == 0
            lane = SERVICE_ROAD[k % 2]
            heading = 0.0 if eastbound else math.pi
            run = (t * (9.0 + k % 3 * 2.0) + k * 151.0) % 960.0
            x = 40 + run if eastbound else 1000 - run
            forward = 1.0 if eastbound else -1.0
            shapes: list[tuple[float, float, float, float, str]]
            if k % 3 == 0:  # a tractor and its carts: offset, length, width, height, colour
                shapes = [(0.0, 3.2, 2.0, 1.7, theme.TUG)]
                shapes += [(-3.9 - c * 3.4, 2.8, 1.8, 1.3, theme.CARS[c % 2]) for c in range(3)]
            elif k % 3 == 1:
                shapes = [(0.0, 9.0, 2.6, 2.9, theme.VEHICLE), (0.3, 7.6, 2.0, 3.1, theme.CURTAIN)]
            else:
                shapes = [(2.6, 2.4, 2.3, 2.5, theme.BAD), (-1.6, 6.2, 2.3, 2.3, theme.VEHICLE)]
            for back, length, width, height, hex_code in shapes:
                body = self._place(
                    [(length / 2, -width / 2), (-length / 2, -width / 2), (-length / 2, width / 2),
                     (length / 2, width / 2)], x + forward * back, lane, heading, 1.0,
                )  # fmt: skip
                self._box(p, body, 0.3, height, hex_code)
            if night > 0.25:
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                self._lamp_beam(p, x + forward * 2.5, lane, heading, 15.0, night * 0.5)
                unit = self._unit(x, lane)
                self._stamp(p, self.project(x + forward * 2.2, lane, 1.0), unit * 0.6,
                            theme.HEADLIGHT, int(255 * night))  # fmt: skip
                if blink(t, 1.2, 0.35, k * 0.31):
                    self._stamp(p, self.project(x, lane, 2.8), unit * 0.6, theme.WARN)
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _town_traffic(self, p: QPainter, t: float, night: float) -> None:
        """Cars on the roads outside the fence: colours by day, two rivers of light by night."""
        view = QRectF(self.rect()).adjusted(-20, -20, 20, 20)
        roads = ((AVENUE_Y, (2.4, 5.6), 34.0, 44), (BOULEVARD_Y, (1.4, 3.9), 19.0, 34),
                 (PERIMETER_Y, (1.6, 1.6), 24.0, 6))  # fmt: skip
        by_colour: dict[str, list[QLineF]] = {}
        heads: list[QPointF] = []
        tails: list[QPointF] = []
        unit = self._unit(500.0, BOULEVARD_Y)
        for y, lanes, speed, count in roads:
            for k in range(count):
                east = k % 2 == 0  # traffic keeps left, as it does in Karachi
                lane = lanes[k // 2 % 2] * (-1.0 if east else 1.0)
                pace = speed * (0.82 + 0.36 * ((k * 37) % 17) / 17)
                run = (t * pace + k * 2300.0 / count * 1.37) % 2300.0
                x = run - 650 if east else 1650 - run
                at = self.project(x, y + lane, 0.8)
                if not view.contains(at):
                    continue
                front = self.project(x + (2.1 if east else -2.1), y + lane, 0.8)
                back = at + (at - front)
                if night < 0.85:
                    by_colour.setdefault(theme.CARS[k * 7 % 6], []).append(QLineF(back, front))
                heads.append(front)
                tails.append(back)
        for hex_code, cars in by_colour.items():
            pen = QPen(self._tone(hex_code, 500.0, BOULEVARD_Y), max(1.0, 1.9 * unit))
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(pen)
            p.drawLines(cars)
        if night > 0.15:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            for at in heads:
                self._stamp(p, at, unit * 0.62, theme.HEADLIGHT, int(255 * night))
            for at in tails:
                self._stamp(p, at, unit * 0.5, theme.TAIL_LIGHT, int(230 * night))
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _cloud_shadows(self, p: QPainter, t: float, day: float) -> None:
        """Three slow cloud shadows drifting over the field on a clear day. O(1)."""
        if self.zoom > 5.0:
            return
        blob = _cloud()
        p.setOpacity(0.55 * day)
        for k, (y, wide, tall) in enumerate(
            ((40.0, 420, 130), (185.0, 520, 150), (330.0, 380, 120))
        ):
            x = (t * 6.0 + k * 830.0) % 2500.0 - 750.0
            unit = self._unit(500.0, y)
            at = self.project(x, y)
            p.drawPixmap(
                QRectF(at.x() - wide * unit / 2, at.y() - tall * unit * 0.3, wide * unit,
                       tall * unit * 0.6),
                blob, QRectF(blob.rect()),
            )  # fmt: skip
        p.setOpacity(1.0)

    def _crew(self, p: QPainter, flights: list[FlightView], t: float) -> None:
        """The marshaller waving an aircraft in, and a wing walker at each pushback."""
        for flight in flights:
            arriving = flight.phase == "taxi_in" and flight.progress > 0.62
            if not arriving and flight.phase != "pushback":
                continue
            gx, gy = self.stand(flight)
            unit = self._unit(gx, gy)
            if unit < 2.0:
                continue
            size = self._size(flight)
            if arriving:
                people = [(gx + 1.0, gy - 16.0 * size)]
            else:
                spot = self.position(flight)
                assert spot is not None
                (x, y), heading = spot
                people = self._place([(3.0, -14.5), (3.0, 14.5)], x, y, heading, size)
            wave = math.sin(t * 6.0)
            for x, y in people:
                foot, chest, head = (self.project(x, y, z) for z in (0.0, 1.5, 2.1))
                p.setPen(QPen(theme.colour(theme.SHADOW, 90), 0.5 * unit))
                p.drawLine(foot, QPointF(foot.x() + 1.2 * unit, foot.y() + 0.3 * unit))
                p.setPen(QPen(self._tone(theme.CURTAIN, x, y), 0.42 * unit))
                p.drawLine(foot, (foot + chest) / 2)
                p.setPen(QPen(theme.colour(theme.VEST), 0.6 * unit))
                p.drawLine((foot + chest) / 2, chest)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self._tone(theme.TANK, x, y))
                p.drawEllipse(head, 0.26 * unit, 0.26 * unit)
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                for side in (-1.0, 1.0):  # lit wands
                    lift = 1.0 + 0.7 * (wave if arriving else wave * side)
                    hand = QPointF(chest.x() + side * 0.7 * unit, chest.y() - 0.2 * unit)
                    tip = QPointF(hand.x() + side * 0.35 * unit, hand.y() - lift * unit)
                    p.setPen(QPen(theme.colour(theme.VEST), max(0.8, 0.22 * unit)))
                    p.drawLine(hand, tip)
                    self._stamp(p, tip, 0.3 * unit, theme.VEST)
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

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

    def _reaches(self, parked: set[str]) -> dict[str, float]:
        """How far every jet bridge is run out, 0..1. O(stands + moving).

        A bridge heads for the door of whoever is parked and draws back shortly
        before a pushback, at its own speed; after a jump in time it is simply
        where it belongs.
        """
        minute = self.minute()
        leaving = {
            m.gate_id
            for m in self.control.movements.values()
            if not m.arrival and m.start - BRIDGE_MINUTES - 0.1 <= minute < m.end
        }
        passed = minute - self._reach_at
        jumped = not 0.0 <= passed <= MISSED_MINUTES
        step = 0.0 if jumped else passed / BRIDGE_MINUTES
        for gate in self.stands:
            if gate[0] not in TERMINALS:
                continue
            aim = float(gate in parked and gate not in leaving)
            now = self._reach.get(gate, aim)
            if jumped:
                now = aim
            self._reach[gate] = min(aim, now + step) if aim > now else max(aim, now - step)
        self._reach_at = minute
        return {gate: smoothstep(out) for gate, out in self._reach.items() if gate in self.stands}

    def _stand_layer(
        self, parked: list[FlightView], reach: dict[str, float], clock: int
    ) -> QPixmap:
        """Parked aircraft with their shadows, vehicles and resting jet bridges. O(stands).

        Nothing in it moves, so it is painted when an aircraft arrives or
        leaves, when the light has changed or when the camera has gone far
        enough, and reused for every frame in between. While a zoom is under
        way the old picture is stretched instead; it is made sharp at the end.
        """
        night, warm = self._lighting
        resting = tuple((g, r) for g, r in reach.items() if r in (0.0, 1.0))
        key = (
            self._fitted_for,
            self.devicePixelRatioF(),
            clock // 10,  # the shadows creep round with the sun
            round(night * 12),
            round(warm * 6),
            tuple((f.flight_id, f.gate_id) for f in parked),
            resting,
        )
        aim, old = self._aim(), self._stand_camera
        moved = max(abs(aim[1] - old[1]), abs(aim[2] - old[2]))
        sharp = aim[0] == old[0] and moved <= CACHE_EDGE * 0.5
        if self._stand_cache is not None and key == self._stand_key and sharp:
            self._stand_work = None
            return self._stand_cache
        kept = self._stand_key
        if (
            self._stand_cache is None
            or kept is None
            or (key[:2], key[-2:]) != (kept[:2], kept[-2:])
        ):
            # somebody has come or gone: it has to show now
            deque(self._stand_steps(parked, resting, clock, key, self._camera_now()), maxlen=0)
            self._stand_work = None
        else:
            if self._stand_work is None:
                self._stand_work = self._stand_steps(parked, resting, clock, key, aim)
            started = time.perf_counter()
            for _ in self._stand_work:
                if (time.perf_counter() - started) * 1000 > STAND_MS:
                    break
            else:
                self._stand_work = None
        assert self._stand_cache is not None
        return self._stand_cache

    def _stand_steps(
        self,
        parked: list[FlightView],
        resting: tuple[tuple[str, float], ...],
        clock: int,
        key: tuple[object, ...],
        camera: tuple[float, float, float],
    ) -> Iterator[None]:
        """Paint a new stand layer a little at a time, and put it in place at the end."""
        pixmap = self._layer()
        frozen = self._frozen(camera)
        hits: list[tuple[QPointF, str]] = []
        todo: list[Callable[[QPainter], None]] = []
        everyone = self._placed(parked)
        placed = self._in_view(everyone, [(i[2], i[3], 24.0, 8.0) for i in everyone], frozen)
        todo.append(lambda p: self._shadows(p, placed, clock, resting=True))
        for _, flight, x, y, _z, _heading, size in placed:
            todo.append(partial(self._service, flight=flight, x=x, y=y, size=size))
        for _, flight, x, y, z, heading, size in placed:
            todo.append(
                partial(self._plane, flight=flight, x=x, y=y, z=z, heading=heading, size=size)
            )
        near = self._in_view(resting, [(*self.stands[g], 30.0, 8.0) for g, _ in resting], frozen)
        for gate, out in near:
            todo.append(partial(self._bridge, gate=gate, reach=out))
        for paint in todo:
            live, self._tf, kept = self._tf, frozen, self._hits
            self._hits = []
            p = QPainter(pixmap)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            try:
                paint(p)
            finally:
                p.end()
                hits += self._hits
                self._tf, self._hits = live, kept
            yield
        while not self._covers(camera) and self._aim() == camera:
            yield  # ready early: a zoom in has not brought the camera this close yet
        if not self._covers(camera):
            return  # and now it is going somewhere else
        self._stand_cache, self._stand_key, self._stand_hits = pixmap, key, hits
        self._stand_camera = camera
        live, self._tf = self._tf, frozen
        corners = [
            self.project(x, y, z) for x in (40.0, 990.0) for y, z in ((70.0, 14.0), (138, 0))
        ]
        self._tf = live
        self._stand_box = QPolygonF(corners).boundingRect().adjusted(-4, -4, 4, 4)

    def _shadows(
        self,
        p: QPainter,
        placed: list[tuple[float, FlightView, float, float, float, float, float]],
        clock: int,
        resting: bool = False,
    ) -> None:
        """The sun's shadow by day; at night a short one, away from the floodlights. O(aircraft)."""
        day = 1.0 - self._lighting[0]
        sx, sy = sun_shift(clock)
        for _, _flight, x, y, z, heading, size in placed:
            up = BODY + (0.0 if resting else z)
            lamp = flood(x, y) * (1.0 - day)
            strength = 0.35 * (1 - day) + day * (1.0 if day > 0 else 0.0) + 0.45 * lamp
            dx, dy = sx * up * day, sy * up * day + 0.7 * up * lamp
            self._shadow(p, x + dx, y + dy, z, heading, size, min(1.0, strength))

    def _aircraft(self, p: QPainter, flights: list[FlightView], clock: int) -> None:
        """Everything on the stands (cached per minute), then the aircraft that move."""
        self._hits = []
        parked = [f for f in flights if f.phase == "at_gate"]
        reach = self._reaches({f.gate_id or "" for f in parked})
        layer = self._stand_layer(parked, reach, clock)
        self._slide(p, layer, self._stand_camera, self._stand_box)
        for gate, out in reach.items():
            if 0.0 < out < 1.0:  # on its way out to the door, or back
                self._bridge(p, gate, out)
        shift = self._shift_from(self._stand_camera)  # the layer has a spare edge
        self._hits = []
        for at, fid in self._stand_hits:
            here = QPointF(at.x() - CACHE_EDGE, at.y() - CACHE_EDGE)
            self._hits.append((shift.map(here) if shift is not None else here, fid))
        moving = self._placed(f for f in flights if f.phase != "at_gate")
        self._shadows(p, moving, clock)
        for flight in flights:  # rings lie on the ground, so they go under whatever moves
            if flight.flight_id in (self.selected, self.hovered):
                spot = self.position(flight)
                if spot is not None:
                    hue = theme.ACCENT if flight.flight_id == self.selected else theme.INK
                    self._ring(p, *spot[0], self._size(flight), hue, flight.phase != "at_gate")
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
                p, at, self._local(x, y), LIFT * unit, (pitch, roll, heading), size, livery, True,
                wing_state(flight), self._light_at(x, y, z),
            )  # fmt: skip
            return
        sprite, middle = self._sprite(
            x, y, (pitch, roll, heading), size, livery, wing_state(flight), self._light_at(x, y, z)
        )
        p.drawPixmap(QPointF(at.x() - middle, at.y() - middle), sprite)

    def _light_at(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """The light an aircraft stands in: night, warmth, and floodlight reaching it. O(1)."""
        night, warm = self._lighting
        if night <= 0:
            return (0.0, round(warm, 2), 0.0)
        lamps = flood(x, y)
        if abs(y - RUNWAY_Y) < 2 * RUNWAY_HALF:  # the runway's own lights shine up at it
            lamps = max(lamps, 0.34)
        lamps *= max(0.0, 1.0 - z / 14.0)
        return (round(night * 12) / 12, round(warm * 6) / 6, round(lamps * 6) / 6)

    def _local(self, x: float, y: float) -> tuple[float, float, float, float]:
        """How plan offsets near a point become pixels: (dx/dx, dx/dy, dy/dx, dy/dy). O(1)."""
        here = self._tf.map(QPointF(x, y))
        east, south = self._tf.map(QPointF(x + 1, y)), self._tf.map(QPointF(x, y + 1))
        return (
            east.x() - here.x(), south.x() - here.x(), east.y() - here.y(), south.y() - here.y()
        )  # fmt: skip

    def _sprite(
        self,
        x: float,
        y: float,
        attitude_: tuple[float, float, float],
        size: float,
        livery: str,
        state: int = airliner.CLEAN,
        light: tuple[float, float, float] = (0.0, 0.0, 0.0),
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
            livery, size, turn, nose, bank, column, row, zoom, self._fitted_for, ratio, state, light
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
            p, QPointF(middle, middle), ground, LIFT * unit, still, size, livery, unit > 2.2,
            state, light,
        )  # fmt: skip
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
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        run = (t % 0.5) / 0.5 * 11
        for k in range(10):  # sequenced flashers racing towards the threshold
            if 0 <= run - k < 1.6:
                x = 1158.0 - k * 17
                self._stamp(p, self.project(x, RUNWAY_Y, 0.8), self._unit(x, RUNWAY_Y) * 2.2,
                            theme.LANDING_LIGHT)  # fmt: skip
        self._beacon(p, t, night)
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
            if flight.phase in ON_RUNWAY or flight.phase in ("taxi_in", "taxi_out", "holding"):
                self._lights_ahead(p, flight, x, y, z, heading, size, night)
            _pitch, gear = attitude(flight)
            base = z + GEAR_H * gear * size
            port, starboard = self._place(WINGTIPS, x, y, heading, size)
            for (wx, wy), hue in ((port, theme.NAV_RED), (starboard, theme.NAV_GREEN)):
                tip = self.project(wx, wy, base + 0.75 * size)
                self._stamp(p, tip, unit * (0.34 + 0.26 * night), hue, int(150 + 105 * night))
                if flight.phase in ON_RUNWAY and strobe(t, off):
                    self._stamp(p, tip, unit * 1.5, theme.ON_FILL, spread=6.5)
            if blink(t, 1.0, 0.12, off):  # anti-collision beacon on the spine
                spine = self.project(
                    x + c * 2.5 * size, y + s * 2.5 * size, base + BODY * size + 0.4
                )  # ahead of the wing, well clear of the status fin behind it
                self._stamp(p, spine, unit * 0.7, theme.NAV_RED)
                if night > 0.2 and z < 6:  # and it reddens the ground it stands on
                    self._pool(p, x, y, 15.0 * size, theme.NAV_RED, 0.20 * night)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _pool(
        self, p: QPainter, x: float, y: float, reach: float, hex_code: str, power: float
    ) -> None:
        """A soft pool of light on the ground, ``reach`` plan units in radius. O(1)."""
        unit = self._unit(x, y)
        at = self.project(x, y)
        glow = pool_picture(hex_code)
        p.setOpacity(max(0.0, min(1.0, power)))
        wide, tall = 2 * reach * unit, 2 * reach * unit * 0.6
        box = QRectF(at.x() - wide / 2, at.y() - tall / 2, wide, tall)
        p.drawPixmap(box, glow, QRectF(glow.rect()))
        p.setOpacity(1.0)

    def _beacon(self, p: QPainter, t: float, night: float) -> None:
        """The tower's rotating beacon: white, then green, with its beams sweeping at night."""
        x, y = TOWER_AT
        top = TOWER_HEIGHT + 8.0
        at, unit = self.project(x, y, top), self._unit(x, y)
        spin = t * 1.1
        for turn, hue in ((0.0, theme.LANDING_LIGHT), (math.pi, theme.NAV_GREEN)):
            angle = spin + turn
            facing = max(0.0, math.sin(angle))  # +y is towards the camera
            if facing > 0.93:
                self._stamp(p, at, unit * 2.6, hue, spread=6.0)
            elif facing > 0:
                self._stamp(p, at, unit * (0.6 + facing), hue, 160)
            if night > 0.2:
                reach = 190.0
                ends = [
                    self.project(x + reach * math.cos(angle + d), y + reach * math.sin(angle + d),
                                 top + 6)
                    for d in (-0.035, 0.035)
                ]  # fmt: skip
                far = (ends[0] + ends[1]) / 2
                ray = QLinearGradient(at, far)
                ray.setColorAt(0.0, theme.colour(hue, int(64 * night)))
                ray.setColorAt(1.0, theme.colour(hue, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(ray))
                p.drawPolygon(QPolygonF([at, *ends]))
        if blink(t, 1.6, 0.8):  # the obstruction light under it
            self._stamp(p, self.project(x, y, TOWER_HEIGHT + 2), unit * 0.8, theme.BAD)

    def _lights_ahead(
        self,
        p: QPainter,
        flight: FlightView,
        x: float,
        y: float,
        z: float,
        heading: float,
        size: float,
        night: float,
    ) -> None:
        """Landing and taxi lights: the lamps themselves, their beams, and the lit ground."""
        c, s = math.cos(heading), math.sin(heading)
        unit = self._unit(x, y)
        _pitch, gear = attitude(flight)
        base = z + GEAR_H * gear * size
        fast = flight.phase in ON_RUNWAY
        nose = (x + c * 11.0 * size, y + s * 11.0 * size)
        lamps = [(*nose, base + 0.4)]
        if fast:
            roots = self._place([(1.6, -2.2), (1.6, 2.2)], x, y, heading, size)
            lamps += [(rx, ry, base + 0.8 * size) for rx, ry in roots]
        if fast and z > 0.5 and night > 0.1:  # beams reaching down through the air
            slope = math.tan(math.radians(9.0))
            reach = min(95.0, z / slope)
            for lx, ly, lz in lamps[1:]:
                start = self.project(lx, ly, lz)
                ends = [
                    self.project(lx + reach * math.cos(heading + d),
                                 ly + reach * math.sin(heading + d),
                                 max(0.0, lz - reach * slope))
                    for d in (-0.07, 0.07)
                ]  # fmt: skip
                ray = QLinearGradient(start, (ends[0] + ends[1]) / 2)
                ray.setColorAt(0.0, theme.colour(theme.LANDING_LIGHT, int(92 * night)))
                ray.setColorAt(0.4, theme.colour(theme.LANDING_LIGHT, int(30 * night)))
                ray.setColorAt(1.0, theme.colour(theme.LANDING_LIGHT, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(ray))
                p.drawPolygon(QPolygonF([start, *ends]))
        if z < 9.0:
            low = 1.0 - z / 9.0
            reach = 52.0 if fast else 20.0
            self._lamp_beam(p, nose[0], nose[1], heading, reach, low * (0.10 + 0.80 * night)
                            * (1.0 if fast else 0.7))  # fmt: skip
        towards = max(0.0, s) * 0.5 + 0.5  # brighter when it points at the camera
        for lx, ly, lz in lamps:
            strength = int((90 + 165 * night) * (0.55 + 0.45 * towards))
            self._stamp(p, self.project(lx, ly, lz), unit * (1.0 if fast else 0.7)
                        * towards * (0.5 + 0.5 * night),
                        theme.LANDING_LIGHT, strength, spread=5.5)  # fmt: skip

    def _lamp_beam(
        self, p: QPainter, x: float, y: float, heading: float, reach: float, power: float
    ) -> None:
        """A beam lying on the ground: bright at the lamp, wide and faint at its end. O(1)."""
        if power < 0.02:
            return
        start = self.project(x, y)
        for spread, share in ((0.30, 0.45), (0.17, 0.75)):  # a soft edge round a brighter middle
            rim = [start]
            for k in range(7):
                turn = heading + spread * (k / 3.0 - 1.0)
                rim.append(self.project(x + reach * math.cos(turn), y + reach * math.sin(turn)))
            ray = QLinearGradient(start, rim[4])
            ray.setColorAt(0.0, theme.colour(theme.HEADLIGHT, int(150 * min(1.0, power * share))))
            ray.setColorAt(0.45, theme.colour(theme.HEADLIGHT, int(62 * min(1.0, power * share))))
            ray.setColorAt(1.0, theme.colour(theme.HEADLIGHT, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(ray))
            p.drawPolygon(QPolygonF(rim))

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
            box = self._eased(flight.flight_id, at, box)
            self._tag(p, at, box, flight)
        self._tag_at = {fid: place for fid, place in self._tag_at.items() if fid in tagged}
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

    def _eased(self, flight_id: str, at: QPointF, box: QRectF) -> QRectF:
        """Let a tag drift to a new side of its aircraft rather than jump there. O(1)."""
        want = box.topLeft() - at
        _, now = self._tag_at.get(flight_id, (want, want))
        now = now + (want - now) * min(1.0, 0.28 * self._interval / FRAME_MS / 2)
        if (want - now).manhattanLength() < 0.6:
            now = want
        self._tag_at[flight_id] = (want, now)
        return QRectF(at + now, box.size())

    def _ring(
        self, p: QPainter, x: float, y: float, size: float, hex_code: str, filled: bool
    ) -> None:
        """A turning ring on the ground round an aircraft, seen at the field's own tilt. O(1)."""
        t = self.now()
        chosen = hex_code == theme.ACCENT
        radius = (17.0 + (0.8 * math.sin(t * 3.0) if chosen else 0.0)) * size
        radius = max(radius, 13.0 / self._unit(x, y))
        ring = self._flat(
            [(x + radius * math.cos(k * math.pi / 24), y + radius * math.sin(k * math.pi / 24))
             for k in range(49)]
        )  # fmt: skip
        p.setBrush(theme.colour(hex_code, (30 if chosen else 16) if filled else 0))
        p.setPen(QPen(theme.colour(theme.SHADOW, 120), 3.0))
        p.drawPolygon(ring)
        p.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(theme.colour(hex_code, 235 if chosen else 150), 1.7 if chosen else 1.1)
        if chosen:
            pen.setDashPattern([7.0, 4.0])
            pen.setDashOffset(-t * 9.0)
        p.setPen(pen)
        p.drawPolyline(ring)

    def _route(self, p: QPainter, flight: FlightView) -> None:
        """A dotted preview of where the selected aircraft goes next."""
        points: list[QPointF] = []
        here = self.position(flight)
        start = here[0] if here is not None else None
        for k in range(25):
            ahead = replace(
                flight, progress=min(1.0, flight.progress + (1.0 - flight.progress) * k / 24)
            )
            spot = self.position(ahead)
            if spot is not None:
                (x, y), _ = spot
                if not start or math.dist(start, (x, y)) > 14.0 * self._size(flight):
                    points.append(self.project(x, y, altitude(ahead)))  # from the nose on
        if len(points) < 2:
            return
        p.setPen(QPen(theme.colour(theme.ACCENT, 46), 5.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(QPolygonF(points))
        pen = QPen(theme.colour(theme.ACCENT, 230), 1.6)
        pen.setDashPattern([2.0, 3.0])
        pen.setDashOffset(-self.now() * 8.0)  # the dots run the way it will go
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

    def _weather(self, p: QPainter, t: float) -> None:
        """Falling rain in two depths with splashes, gusts in a storm, and lightning."""
        if self.snapshot is None:
            return
        weather = self.snapshot.weather
        w, h = float(self.width()), float(self.height())
        if weather == "storm":  # the air itself is thick
            veil = QLinearGradient(QPointF(0, 0), QPointF(0, h))
            tint = theme.HAZE["storm"]
            thick = 1.0 - 0.75 * self._lighting[0]  # by night it is dark enough already
            veil.setColorAt(0.0, theme.colour(tint, int(105 * thick)))
            veil.setColorAt(1.0, theme.colour(tint, int(20 * thick)))
            p.fillRect(QRectF(0, 0, w, h), QBrush(veil))
        if weather not in ("rain", "storm"):
            return
        heavy = weather == "storm"
        area = min(2.4, w * h / (1536.0 * 430.0))
        gust = 0.5 + 0.5 * math.sin(t * 0.5) if heavy else 0.4
        rng = random.Random(11)  # each drop keeps its own lane; time moves it down
        for near in (False, True):
            count = int((130 if heavy else 80) * area * (0.55 if near else 1.0))
            fall = (1150.0 if near else 760.0) * (1.2 if heavy else 1.0)
            lean = 0.12 + 0.30 * gust * (1.0 if heavy else 0.5)
            long = (26.0 if near else 13.0) * (1.25 if heavy else 1.0)
            drops = []
            for _ in range(count):
                x0, y0, speed = rng.uniform(0, w + 240), rng.uniform(0, h), rng.uniform(0.85, 1.15)
                y = (y0 + t * fall * speed) % (h + 40) - 40
                x = (x0 - t * fall * 0.27 * speed) % (w + 240) - 120
                drops.append(QLineF(x, y, x - lean * long, y + long))
            p.setPen(QPen(theme.colour(theme.RAIN, 105 if near else 62), 1.3 if near else 0.9))
            p.drawLines(drops)
        self._splashes(p, t, int((46 if heavy else 28) * area))
        if heavy:
            self._lightning(p, t, w, h)

    def _splashes(self, p: QPainter, t: float, count: int) -> None:
        """Rings where drops land on the paving, each one new every beat. O(count)."""
        p.setBrush(Qt.BrushStyle.NoBrush)
        room = QRectF(self.rect())
        for k in range(count):
            beat = t * 2.6 + k * 0.618
            age = beat % 1.0
            rng = random.Random(int(beat) * 977 + k)
            x, y = rng.uniform(0, room.width()), rng.uniform(room.height() * 0.3, room.height())
            size = 1.0 + 4.5 * age
            p.setPen(QPen(theme.colour(theme.RAIN, int(80 * (1.0 - age))), 0.9))
            p.drawEllipse(QPointF(x, y), size, size * 0.5)

    def _lightning(self, p: QPainter, t: float, w: float, h: float) -> None:
        """A flash that lights the field, and a forked bolt over the town. O(bolt)."""
        if not lightning(t):
            return
        age = (t % 0.7) / 0.14
        flash = 1.0 - age if age < 0.4 or age > 0.6 else 0.15  # it flickers
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.fillRect(QRectF(0, 0, w, h), theme.colour(theme.LIGHTNING, int(62 * flash)))
        rng = random.Random(int(t / 0.7))
        floor = min(h * 0.8, max(40.0, self.project(500.0, -60.0).y()))

        def fork(x: float, y: float, end: float, wide: float) -> None:
            points = [QPointF(x, y)]
            while y < end:
                x += rng.uniform(-15, 15)
                y += rng.uniform(6, 15)
                points.append(QPointF(x, min(y, end)))
                if wide > 1.0 and rng.random() < 0.22:
                    fork(x, y, min(end, y + rng.uniform(20, 70)), wide * 0.45)
            line = QPolygonF(points)
            for width, alpha in ((wide * 7, 26), (wide * 3, 70), (wide, 240)):
                pen = QPen(theme.colour(theme.LIGHTNING, int(alpha * max(0.3, flash))), width)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(line)

        fork(rng.uniform(w * 0.15, w * 0.9), -4.0, floor, 1.7)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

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
        cursor_left = cursor
        legend_at = QPointF(w - 10, 10)
        legend = [("ON TIME", theme.GOOD), ("DELAYED", theme.WARN)]
        width = sum(22 + p.fontMetrics().horizontalAdvance(t) for t, _ in legend) + 8
        box = QRectF(legend_at.x() - width, legend_at.y(), width, 18)
        self._glass(p, box)
        legend_left = box.left()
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
        self._caption(p, cursor_left, legend_left)
        chosen = self._selected_flight()
        if chosen is None:
            hint = "Click an aircraft   ·   drag to pan   ·   scroll to zoom"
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

    def news(self) -> str:
        """The most interesting thing happening on the field, in a sentence. O(flights).

        A line stays up for a couple of seconds even if something else starts,
        so there is time to read it.
        """
        about, text, since = self._news
        flights = {f.flight_id: f for f in self.on_field() if f.phase in NEWS_ORDER}
        t = self.now()
        if about in flights and t - since < NEWS_FOR:
            return text
        if flights:
            pick = min(
                flights.values(),
                key=lambda f: (NEWS_ORDER.index(f.phase or ""), f.flight_id != about, f.flight_id),
            )
            new = (pick.flight_id, in_words(pick))
        else:
            weather = self.snapshot.weather if self.snapshot else "clear"
            quiet = {"storm": "Storm overhead, nobody is moving", "rain": "Rain on an empty runway"}
            new = ("", quiet.get(weather, "All quiet on the runway"))
        if new[1] != text:
            self._news = (*new, t)
        return self._news[1]

    def _caption(self, p: QPainter, left: float, right: float) -> None:
        """The news, centred along the top where there is room for it; it fades in. O(flights)."""
        text = self.news()
        width = 26.0 + p.fontMetrics().horizontalAdvance(text)
        middle = min(max(self.width() / 2, left + 12 + width / 2), right - 12 - width / 2)
        if middle - width / 2 < left + 11:
            return
        fade = smoothstep((self.now() - self._news[2]) / 0.35)
        p.setOpacity(0.25 + 0.75 * fade)
        self._pill(p, QPointF(middle - width / 2, 10), text, theme.INK)
        p.setOpacity(1.0)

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
        moving = self.frame_fraction() < 1.0 or self._glide is not None or self._homing
        fast = FRAME_MS if self._cost < BUSY_MS else SLOW_FRAME_MS
        self._interval = fast if moving or self.follow else IDLE_MS
        self.timer.setInterval(self._interval)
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
            self.glide_zoom(centre, 1.4)
        elif name == "out":
            self.glide_zoom(centre, 1 / 1.4)
        elif name == "follow":
            self.set_follow(not self.follow)
        elif name == "reset":
            self.glide_home()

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
            self.glide_home()

    def wheelEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        steps = event.angleDelta().y()  # type: ignore[attr-defined]
        if steps:
            self.follow = False  # the user is taking the camera back
            self.glide_zoom(event.position(), ZOOM_STEP**steps)  # type: ignore[attr-defined]

    def keyPressEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        key = event.key()  # type: ignore[attr-defined]
        centre = QPointF(self.width() / 2, self.height() / 2)
        step = 60.0
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.glide_zoom(centre, 1.4)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.glide_zoom(centre, 1 / 1.4)
        elif key == Qt.Key.Key_F:
            self.set_follow(not self.follow)
        elif key in (Qt.Key.Key_R, Qt.Key.Key_Home):
            self.glide_home()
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


def _mix(a: str, b: str, f: float) -> QColor:
    """The colour a fraction ``f`` of the way from ``a`` to ``b``. O(1)."""
    ca, cb = QColor(a), QColor(b)
    return QColor(
        round(ca.red() + (cb.red() - ca.red()) * f),
        round(ca.green() + (cb.green() - ca.green()) * f),
        round(ca.blue() + (cb.blue() - ca.blue()) * f),
    )
