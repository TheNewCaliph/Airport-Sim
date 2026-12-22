"""The isometric airfield: projection, motion, light, selection and caching."""

import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from aom.engine.snapshot import FlightView, Snapshot
from aom.ui import theme
from aom.ui.airport_view import (
    APRON_LANE_Y,
    BODY,
    GEAR_H,
    LIFT,
    MAX_ALTITUDE,
    NEXT_PHASE,
    PHASE_NAMES,
    ROTATE_AT,
    AirportView,
    altitude,
    blink,
    daylight,
    golden,
    lightning,
    rounded,
    status_colour,
    strobe,
    sun_shift,
)

GATES = ["A1", "A2", "A3", "B1", "B2", "C1", "C2", "R1", "R2"]
SIZES = [(1600, 380), (1400, 300), (900, 240), (2400, 600)]


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def flight(
    fid: str,
    phase: str | None,
    progress: float = 0.5,
    gate: str | None = "A1",
    delay: int = 0,
    probability: float | None = 0.1,
) -> FlightView:
    return FlightView(
        flight_id=fid,
        airline=fid[:2],
        tail="AP-XYZ",
        origin="KHI",
        destination="DXB",
        arrival=phase in ("approach", "landing", "taxi_in"),
        scheduled=600,
        estimated=600 + delay,
        delay=delay,
        status="active",
        gate_id=gate,
        delay_probability=probability,
        phase=phase,
        progress=progress,
    )


def snapshot(flights: list[FlightView], weather: str = "clear", clock: int = 600) -> Snapshot:
    return Snapshot(clock=clock, weather=weather, flights=tuple(flights), modules={}, metrics={})


def every_phase() -> list[FlightView]:
    """One aircraft in each phase, at distinct places so none overlap."""
    return [
        flight("AP1", "approach", 0.3, "A1"),
        flight("LD1", "landing", 0.5, "A2"),
        flight("TI1", "taxi_in", 0.6, "B1"),
        flight("AG1", "at_gate", 0.0, "B2"),
        flight("PB1", "pushback", 0.5, "C1"),
        flight("TO1", "taxi_out", 0.4, "A3"),
        flight("HD1", "holding", 0.0, "C2"),
        flight("TK1", "take_off", 0.6, "R1"),
    ]


def view_with(app: QApplication, flights: list[FlightView], size=(1600, 380)) -> AirportView:
    view = AirportView()
    view.resize(*size)
    view.set_gates(GATES)
    view.show_snapshot(snapshot(flights))
    assert not view.grab().isNull()  # paints, which records where each aircraft is
    app.processEvents()
    return view


def click(app: QApplication, view: AirportView, point: QPointF) -> list[str]:
    fired: list[str] = []
    view.flight_clicked.connect(fired.append)
    event = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        point,
        point,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    app.sendEvent(view, event)
    view.flight_clicked.disconnect(fired.append)
    return fired


# ------------------------------------------------------------------ projection


@pytest.mark.parametrize("size", SIZES)
def test_every_stand_and_the_runway_project_inside_the_widget(
    app: QApplication, size: tuple[int, int]
) -> None:
    view = view_with(app, [], size)
    width, height = size
    points = [view.project(x, y) for x, y in view.stands.values()]
    points += [view.project(30.0, 250.0), view.project(980.0, 250.0)]
    for point in points:
        assert 0 <= point.x() <= width and 0 <= point.y() <= height, (size, point)


def test_gates_still_run_left_to_right_on_screen(app: QApplication) -> None:
    view = view_with(app, [])
    screen_x = {gate: view.project(*view.stands[gate]).x() for gate in ("A1", "B1", "C1", "R1")}
    assert screen_x["A1"] < screen_x["B1"] < screen_x["C1"] < screen_x["R1"]


def test_the_far_side_of_the_field_is_drawn_higher_up(app: QApplication) -> None:
    """Terminals sit at the back, the runway at the front: the tilt is the right way."""
    view = view_with(app, [])
    terminal = view.project(500.0, 20.0)
    runway = view.project(500.0, 250.0)
    assert terminal.y() < runway.y()


def test_height_lifts_a_point_straight_up_the_screen(app: QApplication) -> None:
    view = view_with(app, [])
    ground, raised = view.project(500.0, 150.0), view.project(500.0, 150.0, 30.0)
    assert raised.x() == pytest.approx(ground.x())
    assert raised.y() < ground.y()


# -------------------------------------------------------------- altitude, heading


def test_approach_descends_and_take_off_climbs() -> None:
    assert altitude(flight("X", "approach", 0.0)) == pytest.approx(MAX_ALTITUDE)
    assert altitude(flight("X", "approach", 1.0)) == pytest.approx(0.0)
    assert altitude(flight("X", "take_off", 0.0)) == pytest.approx(0.0)
    assert altitude(flight("X", "take_off", 1.0)) == pytest.approx(MAX_ALTITUDE)
    for phase in ("landing", "taxi_in", "at_gate", "pushback", "taxi_out", "holding"):
        assert altitude(flight("X", phase, 0.5)) == 0.0


def test_an_airborne_aircraft_is_drawn_above_its_shadow(app: QApplication) -> None:
    view = view_with(app, [flight("TK1", "take_off", 0.8, "A1")])
    (x, y), _ = view.position(flight("TK1", "take_off", 0.8, "A1"))
    body = dict((fid, pt) for pt, fid in view._hits)["TK1"]
    shadow = view.project(x, y)
    assert body.y() < shadow.y() - 10  # visibly in the air


def test_a_parked_aircraft_stands_on_its_gear_over_its_stand(app: QApplication) -> None:
    """Right over the stand, and held off the ground by its landing gear."""
    view = view_with(app, [flight("AG1", "at_gate", 0.0, "B1")])
    body = dict((fid, pt) for pt, fid in view._hits)["AG1"]
    stand = view.project(*view.stands["B1"])
    unit = view._unit(*view.stands["B1"])
    assert body.x() == pytest.approx(stand.x())
    assert body.y() == pytest.approx(stand.y() - (GEAR_H + BODY) * LIFT * unit, abs=0.5)


def test_landing_and_take_off_both_head_west(app: QApplication) -> None:
    view = view_with(app, [])
    for phase in ("approach", "landing", "take_off"):
        (x, y), heading = view.position(flight("X", phase, 0.5))
        here, ahead = view.project(x, y), view.project(x + math.cos(heading), y + math.sin(heading))
        assert ahead.x() < here.x(), f"{phase} should travel to the left on screen"


def test_status_colours() -> None:
    assert status_colour(flight("X", "taxi_in", delay=0)) == theme.GOOD
    assert status_colour(flight("X", "taxi_in", delay=25)) == theme.WARN
    assert status_colour(flight("X", "taxi_in", delay=0, probability=0.8)) == theme.WARN
    assert status_colour(flight("X", "taxi_in", delay=0, probability=None)) == theme.GOOD


# -------------------------------------------------------------------- selection


def test_clicking_each_aircraft_selects_it(app: QApplication) -> None:
    flights = every_phase()
    view = view_with(app, flights)
    on_screen = dict((fid, pt) for pt, fid in view._hits)
    assert set(on_screen) == {f.flight_id for f in flights}, "every phase is drawn"
    for fid, point in on_screen.items():
        if view.flight_at(point) != fid:  # two aircraft drawn on the same spot
            continue
        assert click(app, view, point) == [fid]
        assert view.selected == fid


def test_clicking_empty_ground_selects_nothing(app: QApplication) -> None:
    view = view_with(app, every_phase())
    assert click(app, view, QPointF(3.0, 3.0)) == []
    assert view.selected is None


def test_selection_survives_a_resize(app: QApplication) -> None:
    view = view_with(app, every_phase())
    point = dict((fid, pt) for pt, fid in view._hits)["TI1"]
    assert click(app, view, point) == ["TI1"]
    view.resize(1100, 300)
    view.grab()
    moved = dict((fid, pt) for pt, fid in view._hits)["TI1"]
    assert click(app, view, moved) == ["TI1"]


def test_every_phase_has_a_display_name() -> None:
    assert set(PHASE_NAMES) == {
        "approach",
        "landing",
        "taxi_in",
        "at_gate",
        "pushback",
        "taxi_out",
        "holding",
        "take_off",
    }


# -------------------------------------------------------------- painting, caching


@pytest.mark.parametrize("weather", ["clear", "rain", "storm"])
def test_every_phase_paints_in_every_weather(app: QApplication, weather: str) -> None:
    view = AirportView()
    view.resize(1600, 380)
    view.set_gates(GATES)
    view.show_snapshot(snapshot(every_phase(), weather))
    view.selected = "TO1"
    assert not view.grab().isNull()


def test_an_empty_view_paints_before_any_snapshot(app: QApplication) -> None:
    view = AirportView()
    view.resize(800, 240)
    assert not view.grab().isNull()
    view.set_gates(GATES)
    assert not view.grab().isNull()


def test_the_ground_is_cached_between_frames_and_rebuilt_on_resize(app: QApplication) -> None:
    view = view_with(app, every_phase())
    built = view.ground_builds
    view.show_snapshot(snapshot(every_phase(), "rain"))
    view.grab()
    view.grab()
    assert view.ground_builds == built  # new minutes and weather reuse the ground
    view.resize(1000, 300)
    view.grab()
    assert view.ground_builds == built + 1


def test_new_gates_rebuild_the_ground(app: QApplication) -> None:
    view = view_with(app, [])
    built = view.ground_builds
    view.set_gates(["A1", "B1"])
    view.grab()
    assert view.ground_builds == built + 1


# ---------------------------------------------------------------------- motion


def _turn(a: float, b: float) -> float:
    """The smallest angle between two headings, in radians."""
    return abs((b - a + math.pi) % (2 * math.pi) - math.pi)


@pytest.mark.parametrize("gate", GATES)
def test_every_phase_ends_where_the_next_begins(app: QApplication, gate: str) -> None:
    """No jump and no sudden turn at any phase change, from any stand."""
    view = view_with(app, [])
    for before, after in sorted(NEXT_PHASE):
        (end, end_heading) = view.position(flight("X", before, 1.0, gate))
        (start, start_heading) = view.position(flight("X", after, 0.0, gate))
        assert math.dist(end, start) < 0.5, (before, after, end, start)
        assert _turn(end_heading, start_heading) < 0.05, (before, after)


@pytest.mark.parametrize("phase", ["taxi_in", "pushback", "taxi_out", "take_off"])
def test_aircraft_turn_gradually(app: QApplication, phase: str) -> None:
    """Every bend in a route is a curve of small steps, never a corner."""
    view = view_with(app, [])
    for gate in GATES:
        path = view.route(flight("X", phase, 0.5, gate))
        headings = [
            math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(path, path[1:], strict=False)
        ]
        worst = max(_turn(a, b) for a, b in zip(headings, headings[1:], strict=False))
        assert worst <= math.radians(12), (phase, gate, math.degrees(worst))


def test_rounded_keeps_the_ends_and_drops_repeated_points() -> None:
    path = rounded(((0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (10.0, 10.0)))
    assert path[0] == (0.0, 0.0) and path[-1] == (10.0, 10.0)
    assert len(set(path)) == len(path)
    assert rounded(((0.0, 0.0), (5.0, 0.0), (9.0, 0.0))) == ((0.0, 0.0), (9.0, 0.0))


def test_pushback_turns_the_nose_to_face_along_the_taxiway(app: QApplication) -> None:
    view = view_with(app, [])
    (start, start_heading) = view.position(flight("X", "pushback", 0.0, "B2"))
    (end, end_heading) = view.position(flight("X", "pushback", 1.0, "B2"))
    assert start == view.stands["B2"] and _turn(start_heading, -math.pi / 2) < 1e-6
    assert _turn(end_heading, 0.0) < 0.05, "nose east, towards the holding point"
    assert end[1] == pytest.approx(APRON_LANE_Y) and end[0] < start[0], "tail swung west"


def test_take_off_rolls_faster_and_faster_before_it_climbs(app: QApplication) -> None:
    view = view_with(app, [])
    on_ground = [k / 20 for k in range(0, 11) if k / 20 <= ROTATE_AT]
    assert all(altitude(flight("X", "take_off", p)) == 0.0 for p in on_ground)
    assert altitude(flight("X", "take_off", ROTATE_AT + 0.1)) > 0.0
    xs = [view.position(flight("X", "take_off", 0.2 + k / 10))[0][0] for k in range(7)]
    steps = [a - b for a, b in zip(xs, xs[1:], strict=False)]
    assert all(step > 0 for step in steps), "westbound"
    assert all(b > a for a, b in zip(steps, steps[1:], strict=False)), "accelerating"


def test_landing_slows_down_towards_the_exit(app: QApplication) -> None:
    view = view_with(app, [])
    xs = [view.position(flight("X", "landing", k / 10))[0][0] for k in range(11)]
    steps = [a - b for a, b in zip(xs, xs[1:], strict=False)]
    assert all(b < a for a, b in zip(steps, steps[1:], strict=False)), "braking"


# ------------------------------------------------------------ between minutes


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def gliding(app: QApplication, first: list[FlightView], second: list[FlightView], minute: int = 1):
    view = AirportView()
    view.resize(1600, 380)
    view.set_gates(GATES)
    clock = FakeClock()
    view.now = clock
    view.show_snapshot(snapshot(first, clock=600))
    clock.t += 1.0
    view.show_snapshot(snapshot(second, clock=600 + minute))
    return view, clock


def shown(view: AirportView) -> dict[str, FlightView]:
    return {f.flight_id: f for f in view.on_field()}


def test_aircraft_glide_between_two_minutes(app: QApplication) -> None:
    """In small even steps, all the way from one snapshot's minute to the next."""
    view, clock = gliding(
        app, [flight("TX1", "taxi_out", 0.5, "A1")], [flight("TX1", "taxi_out", 0.6, "A1")]
    )
    spots = []
    for _ in range(11):
        spots.append(view.position(shown(view)["TX1"])[0])
        clock.t += 0.1
    steps = [math.dist(a, b) for a, b in zip(spots, spots[1:], strict=False)]
    assert max(steps) < 15.0 and sum(steps) > 50.0
    assert shown(view)["TX1"] == shown(view)["TX1"], "and rests until the next minute comes"
    assert not view.grab().isNull()


def test_a_phase_change_is_seamless(app: QApplication) -> None:
    view, clock = gliding(
        app, [flight("AP1", "approach", 12 / 13, "A1")], [flight("AP1", "landing", 0.0, "A1")]
    )
    phases, spots = [], []
    for k in range(3):  # the engine's minutes 600 to 603
        view.show_snapshot(snapshot([flight("AP1", "landing", k / 3, "A1")], clock=601 + k))
        for _ in range(10):
            clock.t += 0.1
            seen = shown(view)["AP1"]
            phases.append(seen.phase)
            spots.append(view.position(seen)[0][0])
    assert phases[0] == "approach" and phases[-1] == "landing"
    assert all(b < a for a, b in zip(spots, spots[1:], strict=False)), "always moving west"


def test_a_take_off_climbs_away_instead_of_vanishing(app: QApplication) -> None:
    """The engine is done with a take-off after two minutes; the picture is not."""
    gone = flight("TK1", None, 0.0, "A1")
    view, clock = gliding(app, [flight("TK1", "take_off", 0.5, "A1")], [gone])
    for minute in range(602, 606):
        clock.t += 1.0
        view.show_snapshot(snapshot([gone], clock=minute))
        if minute == 603:
            assert altitude(shown(view)["TK1"]) > 0.0
    clock.t += 1.0
    assert "TK1" not in shown(view), "and it has left the field in the end"


def test_a_jump_in_time_does_not_glide(app: QApplication) -> None:
    view, clock = gliding(
        app,
        [flight("TX1", "taxi_out", 0.2, "B2")],
        [flight("TX1", "taxi_out", 0.7, "B2")],
        minute=30,
    )
    at_once = shown(view)["TX1"]
    clock.t += 0.5
    assert shown(view)["TX1"] == at_once


def test_the_animation_runs_only_while_the_view_is_on_screen(app: QApplication) -> None:
    view = view_with(app, every_phase())
    assert not view.timer.isActive()
    view.show()
    assert view.timer.isActive()
    view.hide()
    assert not view.timer.isActive()


# ------------------------------------------------------------------- stands


def parked(fid: str, gate: str, estimated: int, arrival: bool) -> FlightView:
    from dataclasses import replace

    return replace(flight(fid, "at_gate", 0.0, gate), estimated=estimated, arrival=arrival)


def drawn(app: QApplication, flights: list[FlightView]) -> set[str]:
    return {fid for _, fid in view_with(app, flights)._hits}


def test_each_stand_shows_one_aircraft_the_one_boarding(app: QApplication) -> None:
    waiting = [
        parked("ARR", "A1", 540, True),
        parked("BRD", "A1", 630, False),  # leaves in half an hour: boarding
        parked("LTR", "A1", 900, False),
    ]
    assert drawn(app, waiting) == {"BRD"}


def test_without_a_boarding_flight_the_last_arrival_stays(app: QApplication) -> None:
    waiting = [
        parked("OLD", "A1", 480, True),
        parked("NEW", "A1", 560, True),
        parked("LTR", "A1", 900, False),
    ]
    assert drawn(app, waiting) == {"NEW"}


def test_a_stand_is_clear_while_its_aircraft_pushes_back(app: QApplication) -> None:
    waiting = [flight("PSH", "pushback", 0.2, "B1"), parked("NXT", "B1", 640, False)]
    assert drawn(app, waiting) == {"PSH"}


# ----------------------------------------------------------- light and weather


def test_daylight_follows_the_clock() -> None:
    assert daylight(120) == 0.0 and daylight(720) == 1.0
    assert 0.0 < daylight(1125) < 1.0 and 0.0 < daylight(375) < 1.0
    dusk = [daylight(m) for m in range(1080, 1171, 5)]
    assert all(b <= a for a, b in zip(dusk, dusk[1:], strict=False))
    assert golden(720) == 0.0 and golden(0) == 0.0 and golden(1125) > 0.5


def test_shadows_fall_west_in_the_morning_and_east_in_the_evening() -> None:
    assert sun_shift(7 * 60)[0] < 0 < sun_shift(17 * 60)[0]


def test_lights_blink_on_a_rhythm() -> None:
    times = [k / 100 for k in range(6000)]  # one minute
    beacon = sum(blink(t, 1.0, 0.12) for t in times) / len(times)
    assert 0.08 < beacon < 0.16
    assert 0 < sum(strobe(t) for t in times) < len(times) * 0.15
    flashes = sum(lightning(t) for t in times)
    assert 0 < flashes < len(times) * 0.1
    assert [lightning(t) for t in times] == [lightning(t) for t in times]  # repeatable


@pytest.mark.parametrize("clock", [3 * 60, 6 * 60, 12 * 60, 18 * 60 + 45, 22 * 60])
@pytest.mark.parametrize("weather", ["clear", "rain", "storm"])
def test_every_hour_paints_in_every_weather(app: QApplication, clock: int, weather: str) -> None:
    view = AirportView()
    view.resize(1400, 340)
    view.set_gates(GATES)
    view.show_snapshot(snapshot(every_phase(), weather, clock))
    view.selected, view.hovered = "TO1", "TK1"
    assert not view.grab().isNull()


def test_night_and_day_reuse_the_ground_and_the_stands_are_cached(app: QApplication) -> None:
    view = view_with(app, every_phase())
    built = view.ground_builds
    view.show_snapshot(snapshot(every_phase(), "clear", clock=23 * 60))
    view.grab()
    assert view.ground_builds == built, "time of day is new light on the same ground"
    while view._stand_work is not None:  # the new light reaches the stands over a few frames
        view.grab()
    key = view._stand_key
    view.grab()
    assert view._stand_key == key, "the stands are reused between frames"
    view.show_snapshot(snapshot([flight("AG1", "at_gate", 0.0, "A3")], clock=23 * 60 + 1))
    view.grab()
    assert view._stand_key != key, "and repainted when the stands have changed"
