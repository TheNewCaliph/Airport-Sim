"""The ground controller: no two aircraft on the airfield are ever drawn on top of each other."""

import math
import os
import random
from dataclasses import replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QPointF
from PySide6.QtGui import QPainterPath, QPolygonF
from PySide6.QtWidgets import QApplication

from aom.engine.snapshot import FlightView
from aom.ui import theme
from aom.ui.airport_view import FUSELAGE, TAILPLANE, WINGS, AirportView
from tests.ui.test_airport_view import FakeClock, flight, snapshot

GATES = [f"A{k}" for k in range(1, 9)] + [f"B{k}" for k in range(1, 9)]
GATES += [f"C{k}" for k in range(1, 7)] + [f"R{k}" for k in range(1, 7)]


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def engine_says(fid: str, arrival: bool, gate: str, when: int, now: int) -> FlightView:
    """What the engine reports for a flight landing, or pushing back, at ``when``."""
    steps = (
        [("approach", -15, -2), ("landing", -2, 1), ("taxi_in", 1, 9)]
        if arrival
        else [("pushback", 0, 4), ("taxi_out", 4, 14), ("take_off", 14, 16)]
    )
    phase, progress = None, 0.0
    for name, start, end in steps:
        if when + start <= now < when + end:
            phase, progress = name, (now - when - start) / (end - start)
    if arrival and now >= when + 9:
        phase = "at_gate"
    if not arrival and now < when:
        phase = "at_gate"
    return replace(flight(fid, phase, progress, gate), arrival=arrival, estimated=when)


def outline(view: AirportView, seen: FlightView) -> QPainterPath:
    (x, y), heading = view.position(seen)
    path = QPainterPath()
    for part in (FUSELAGE, WINGS, TAILPLANE):
        placed = view._place(part, x, y, heading, view._size(seen))
        path.addPolygon(QPolygonF([QPointF(a, b) for a, b in placed]))
    return path


def play(plan: list[tuple[str, bool, str, int]], start: int, end: int):
    """Run minutes through the view; yields (minute, aircraft drawn) four times a minute."""
    view, clock = AirportView(), FakeClock()
    view.set_gates(GATES)
    view.now = clock
    for minute in range(start, end):
        view.show_snapshot(
            snapshot([engine_says(*entry, minute) for entry in plan], clock=minute)
        )  # fmt: skip
        for _ in range(4):
            clock.t += 0.25
            yield view, minute, view.on_field()


def overlaps(plan: list[tuple[str, bool, str, int]], start: int, end: int) -> list[tuple]:
    found = []
    for view, minute, drawn in play(plan, start, end):
        shapes = [(f, view.position(f)[0], outline(view, f)) for f in drawn]
        for k, (f, at, shape) in enumerate(shapes):
            for g, other_at, other in shapes[k + 1 :]:
                if f.phase == g.phase == "at_gate" or math.dist(at, other_at) > 32:
                    continue
                if shape.intersects(other):
                    found.append((minute, f.flight_id, f.phase, g.flight_id, g.phase))
    return found


def test_two_arrivals_in_the_same_minute_land_one_after_the_other(app: QApplication) -> None:
    """The bug this module exists for: they used to be drawn as one aircraft."""
    plan = [("PK1", True, "A3", 100), ("EK2", True, "B5", 100)]
    assert overlaps(plan, 80, 125) == []


def test_departures_pushed_together_from_neighbouring_stands_keep_apart(app: QApplication) -> None:
    plan = [(f"PK{k}", False, f"A{k}", 100) for k in range(1, 7)]
    assert overlaps(plan, 95, 160) == []


def test_arrivals_and_departures_never_meet_head_on(app: QApplication) -> None:
    plan = [("PK1", True, "A1", 100), ("PK2", False, "A2", 97), ("EK3", False, "A7", 101),
            ("EK4", True, "R6", 102), ("PA5", False, "R5", 96)]  # fmt: skip
    assert overlaps(plan, 85, 150) == []


def test_an_arrival_waits_for_its_stand_to_be_empty(app: QApplication) -> None:
    plan = [("OUT", False, "B4", 105), ("INB", True, "B4", 100)]
    assert overlaps(plan, 85, 150) == []


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_rush_hour_has_no_overlaps(app: QApplication, seed: int) -> None:
    """Twenty movements in an hour, at random, on the exact outline of every aircraft."""
    rng = random.Random(seed)
    gates = rng.sample(GATES, 20)
    plan = [(f"PK{k}", k % 2 == 0, gate, rng.randrange(100, 160)) for k, gate in enumerate(gates)]
    assert overlaps(plan, 85, 215) == []


def test_a_flight_on_its_own_is_not_delayed(app: QApplication) -> None:
    for arrival, wanted in ((True, 100), (False, 114)):
        view = AirportView()
        view.set_gates(GATES)
        now = 90 if arrival else 100
        view.show_snapshot(snapshot([engine_says("PK1", arrival, "A5", 100, now)], clock=now))
        assert view.control.movements["PK1"].wanted == pytest.approx(wanted)
        leg = "landing" if arrival else "take_off"
        starts = next(x.start for x in view.control.movements["PK1"].legs if x.phase == leg)
        assert starts == pytest.approx(wanted - 2 if arrival else wanted)


def test_a_held_departure_is_drawn_on_its_stand(app: QApplication) -> None:
    plan = [(f"PK{k}", False, f"B{k}", 100) for k in range(1, 6)]
    view, _, drawn = next(play(plan, 100, 101))
    waiting = [f for f in drawn if view.control.held(f.flight_id, view.minute())]
    assert waiting and all(f.phase == "at_gate" for f in waiting)
    assert len(drawn) == 5, "nobody disappears while waiting"


def test_no_aircraft_ever_jumps(app: QApplication) -> None:
    plan = [("PK1", True, "A3", 100), ("EK2", True, "B5", 100), ("PA3", False, "C2", 99)]
    last: dict[str, tuple[float, float]] = {}
    for view, minute, drawn in play(plan, 80, 130):
        for f in drawn:
            at = view.position(f)[0]
            if f.flight_id in last:
                limit = 215 if f.phase in ("approach", "landing", "take_off") else 40
                assert math.dist(last[f.flight_id], at) < limit, (minute, f.flight_id, f.phase)
            last[f.flight_id] = at
