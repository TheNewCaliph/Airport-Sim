"""The isometric airfield: projection, altitude, heading, selection and caching."""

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
    MAX_ALTITUDE,
    PHASE_NAMES,
    AirportView,
    altitude,
    status_colour,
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


def snapshot(flights: list[FlightView], weather: str = "clear") -> Snapshot:
    return Snapshot(clock=600, weather=weather, flights=tuple(flights), modules={}, metrics={})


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


def test_a_parked_aircraft_sits_on_its_stand(app: QApplication) -> None:
    view = view_with(app, [flight("AG1", "at_gate", 0.0, "B1")])
    body = dict((fid, pt) for pt, fid in view._hits)["AG1"]
    stand = view.project(*view.stands["B1"])
    assert body.x() == pytest.approx(stand.x()) and body.y() == pytest.approx(stand.y())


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
