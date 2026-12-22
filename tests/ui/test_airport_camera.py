"""The camera (zoom, pan, follow) and the attitude that makes aircraft solid bodies."""

import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from aom.engine.snapshot import FlightView
from aom.ui import theme
from aom.ui.airport_view import (
    CACHE_EDGE,
    CLIMB,
    FLARE,
    GEAR_H,
    GLIDE,
    MAX_BANK,
    MAX_ZOOM,
    MIN_ZOOM,
    ROTATE_AT,
    AirportView,
    airline_colour,
    attitude,
)
from tests.ui.test_airport_view import GATES, every_phase, flight, snapshot


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def view(app: QApplication, flights: list[FlightView] | None = None) -> AirportView:
    """A view that has been painted once, so its fit and caches are real."""
    made = AirportView()
    made.resize(1400, 360)
    made.set_gates(GATES)
    made.show_snapshot(snapshot(flights if flights is not None else every_phase()))
    made.grab()
    return made


def press(widget: AirportView, at: QPointF, kind: QEvent.Type, buttons: Qt.MouseButton) -> None:
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            kind, at, at, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier
        ),
    )


def drag(widget: AirportView, start: QPointF, end: QPointF) -> None:
    press(widget, start, QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton)
    press(widget, end, QEvent.Type.MouseMove, Qt.MouseButton.LeftButton)
    press(widget, end, QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)


def wheel(widget: AirportView, at: QPointF, notches: int) -> None:
    QApplication.sendEvent(
        widget,
        QWheelEvent(
            at,
            at,
            QPoint(0, 0),
            QPoint(0, 120 * notches),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),  # fmt: skip
    )


def tap(widget: AirportView, key: Qt.Key) -> None:
    QApplication.sendEvent(
        widget, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    )


# ------------------------------------------------------------------- attitude


def test_an_approach_holds_its_deck_angle_and_flares_at_the_end() -> None:
    assert attitude(flight("X", "approach", 0.2))[0] == pytest.approx(GLIDE)
    assert attitude(flight("X", "approach", 0.8))[0] == pytest.approx(GLIDE)
    assert attitude(flight("X", "approach", 1.0))[0] == pytest.approx(FLARE)
    rising = [attitude(flight("X", "approach", 0.82 + k / 100))[0] for k in range(19)]
    assert all(b >= a for a, b in zip(rising, rising[1:], strict=False))


def test_the_nose_comes_down_early_in_the_landing_roll() -> None:
    assert attitude(flight("X", "landing", 0.0))[0] == pytest.approx(FLARE)
    assert attitude(flight("X", "landing", 0.16))[0] == pytest.approx(0.0, abs=1e-9)
    assert attitude(flight("X", "landing", 0.9))[0] == 0.0


def test_a_take_off_rotates_then_climbs_and_folds_its_gear_away() -> None:
    assert attitude(flight("X", "take_off", ROTATE_AT))[0] == 0.0
    assert attitude(flight("X", "take_off", ROTATE_AT))[1] == 1.0  # still on its wheels
    assert 0.0 < attitude(flight("X", "take_off", ROTATE_AT + 0.05))[0] < CLIMB
    assert attitude(flight("X", "take_off", 0.95))[0] == pytest.approx(CLIMB)
    assert attitude(flight("X", "take_off", 0.95))[1] == pytest.approx(0.0)
    gear = [attitude(flight("X", "take_off", 0.5 + k / 50))[1] for k in range(25)]
    assert all(b <= a for a, b in zip(gear, gear[1:], strict=False)), "gear only ever goes up"


@pytest.mark.parametrize("phase", ["at_gate", "taxi_in", "taxi_out", "pushback", "holding"])
def test_an_aircraft_on_its_wheels_is_level_with_its_gear_down(phase: str) -> None:
    assert attitude(flight("X", phase, 0.5)) == (0.0, 1.0)


def test_only_an_aircraft_in_the_air_banks(app: QApplication) -> None:
    sky = view(app)
    for phase in ("taxi_in", "taxi_out", "pushback", "at_gate", "holding", "landing"):
        assert sky.bank(flight("X", phase, 0.5)) == 0.0


def test_the_turn_onto_final_banks_and_the_wings_level_off(app: QApplication) -> None:
    sky = view(app)
    turning = [abs(sky.bank(flight("X", "approach", k / 40))) for k in range(1, 30)]
    assert max(turning) > math.radians(8), "the turn onto final should be a visible bank"
    assert max(turning) <= MAX_BANK
    assert sky.bank(flight("X", "approach", 0.97)) == pytest.approx(0.0, abs=1e-6), "wings level"


def test_a_banked_aircraft_has_one_wing_higher_than_the_other(app: QApplication) -> None:
    sky = view(app)
    moments = [flight("BA1", "approach", k / 40) for k in range(41)]
    turning = max(moments, key=lambda f: abs(sky.bank(f)))
    assert abs(sky.bank(turning)) > math.radians(5)
    sky.show_snapshot(snapshot([turning]))
    sky.grab()
    trig = _trig(sky, turning)
    port = sky._solid((((-4.2, -10.4, 0.0),)), 500.0, 150.0, 20.0, trig, 1.0, 4.0).at(0)
    starboard = sky._solid((((-4.2, 10.4, 0.0),)), 500.0, 150.0, 20.0, trig, 1.0, 4.0).at(0)
    assert abs(port.y() - starboard.y()) > 4.0, "the wings are not level in a turn"


def test_a_flaring_aircraft_has_its_nose_above_its_tail(app: QApplication) -> None:
    sky = view(app)
    flaring = flight("LA1", "landing", 0.0)
    trig = _trig(sky, flaring)
    nose = sky._solid((((12.0, 0.0, 0.0),)), 500.0, 150.0, 0.0, trig, 1.0, 4.0).at(0)
    tail = sky._solid((((-12.0, 0.0, 0.0),)), 500.0, 150.0, 0.0, trig, 1.0, 4.0).at(0)
    assert nose.y() < tail.y() - 4.0, "the nose should be drawn above the tail"


def _trig(sky: AirportView, moving: FlightView) -> tuple[float, float, float, float, float, float]:
    pitch, _gear = attitude(moving)
    roll = sky.bank(moving)
    return (
        math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll), 1.0, 0.0
    )  # fmt: skip


def test_each_airline_gets_its_own_colour_and_the_rest_a_neutral_one() -> None:
    assert airline_colour(flight("PK1", "at_gate")) == theme.AIRLINES["PK"]
    assert airline_colour(flight("EK1", "at_gate")) == theme.AIRLINES["EK"]
    assert airline_colour(flight("ZZ1", "at_gate")) == theme.NEUTRAL


# --------------------------------------------------------------------- camera


def test_the_view_starts_fitted_and_resets_to_it(app: QApplication) -> None:
    sky = view(app)
    assert sky.zoom == MIN_ZOOM and sky.offset == QPointF()
    sky.zoom_about(QPointF(400, 150), 3.0)
    sky.pan_by(-40, 25)
    assert sky.zoom > MIN_ZOOM and sky.offset != QPointF()
    sky.reset_view()
    assert sky.zoom == MIN_ZOOM and sky.offset == QPointF() and not sky.follow


def test_zoom_keeps_what_is_under_the_pointer_in_place(app: QApplication) -> None:
    sky = view(app)
    for at in (QPointF(300, 120), QPointF(1100, 260), QPointF(700, 180)):
        sky.reset_view()
        under = sky._tf.inverted()[0].map(at)
        sky.zoom_about(at, 2.5)
        after = sky._tf.map(under)
        assert after.x() == pytest.approx(at.x(), abs=0.5)
        assert after.y() == pytest.approx(at.y(), abs=0.5)


def test_zoom_stops_at_its_limits(app: QApplication) -> None:
    sky = view(app)
    for _ in range(20):
        sky.zoom_about(QPointF(700, 180), 2.0)
    assert sky.zoom == MAX_ZOOM
    for _ in range(20):
        sky.zoom_about(QPointF(700, 180), 0.5)
    assert sky.zoom == MIN_ZOOM


def test_the_view_can_never_be_pushed_off_the_airport(app: QApplication) -> None:
    sky = view(app)
    for dx, dy in ((9000, 0), (-9000, 0), (0, 9000), (0, -9000)):
        sky.reset_view()
        sky.zoom_about(QPointF(700, 180), 3.0)
        sky.pan_by(dx, dy)
        middle = sky._tf.inverted()[0].map(QPointF(sky.width() / 2, sky.height() / 2))
        board = sky._base.inverted()[0].map(sky._base_box.center())
        assert math.dist((middle.x(), middle.y()), (board.x(), board.y())) < 900


def test_the_wheel_zooms_and_dragging_pans(app: QApplication) -> None:
    sky = view(app)
    wheel(sky, QPointF(700, 180), 3)
    assert sky.zoom > MIN_ZOOM
    before = QPointF(sky.offset)
    drag(sky, QPointF(700, 180), QPointF(640, 205))
    assert sky.offset.x() == pytest.approx(before.x() - 60, abs=1.0)
    assert sky.offset.y() == pytest.approx(before.y() + 25, abs=1.0)


def test_a_click_still_selects_and_a_drag_does_not(app: QApplication) -> None:
    sky = view(app)
    chosen: list[str] = []
    sky.flight_clicked.connect(chosen.append)
    at = dict((fid, pt) for pt, fid in sky._hits)["TO1"]
    press(sky, at, QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton)
    press(sky, at, QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)
    assert chosen == ["TO1"] and sky.selected == "TO1"
    empty = QPointF(sky.width() - 6, sky.height() - 6)
    drag(sky, empty, QPointF(empty.x() - 120, empty.y() - 40))
    assert chosen == ["TO1"], "dragging empty ground selects nothing"


def test_the_keyboard_drives_the_camera(app: QApplication) -> None:
    sky = view(app)
    tap(sky, Qt.Key.Key_Plus)
    assert sky.zoom > MIN_ZOOM
    before = QPointF(sky.offset)
    tap(sky, Qt.Key.Key_Left)
    assert sky.offset.x() > before.x()
    tap(sky, Qt.Key.Key_Minus)
    tap(sky, Qt.Key.Key_R)
    assert sky.zoom > MIN_ZOOM, "the way back is a glide, not a jump"
    sky.settle()
    assert sky.zoom == MIN_ZOOM and sky.offset == QPointF()


def test_the_hud_buttons_work_and_do_not_select_an_aircraft(app: QApplication) -> None:
    sky = view(app)
    sky.selected = "TO1"
    buttons = dict((name, box) for box, name in sky._buttons)
    assert set(buttons) == {"in", "out", "follow", "reset"}
    press(sky, buttons["in"].center(), QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton)
    assert sky.zoom > MIN_ZOOM
    press(sky, buttons["follow"].center(), QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton)
    assert sky.follow
    press(sky, buttons["reset"].center(), QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton)
    sky.settle()
    assert sky.zoom == MIN_ZOOM and not sky.follow
    assert sky.selected == "TO1", "a button press is not a click on the field"


# --------------------------------------------------------------------- follow


def test_following_brings_the_aircraft_to_the_middle_and_pulls_in(app: QApplication) -> None:
    sky = view(app)
    sky.selected = "TO1"
    sky.set_follow(True)
    for _ in range(60):
        sky.grab()
    assert sky.zoom >= 2.0, "following pulls the camera in"
    spot = sky.position(next(f for f in sky.on_field() if f.flight_id == "TO1"))
    assert spot is not None
    at = sky.project(spot[0][0], spot[0][1])
    assert at.x() == pytest.approx(sky.width() / 2, abs=40)
    assert at.y() == pytest.approx(sky.height() / 2, abs=40)


def test_following_lets_go_when_the_aircraft_leaves_the_field(app: QApplication) -> None:
    sky = view(app)
    sky.selected = "TO1"
    sky.set_follow(True)
    sky.grab()
    assert sky.follow
    sky.show_snapshot(snapshot([f for f in every_phase() if f.flight_id != "TO1"], clock=601))
    sky.grab()
    assert not sky.follow, "nothing to follow any more"


def test_taking_the_camera_by_hand_stops_following(app: QApplication) -> None:
    sky = view(app)
    sky.selected = "TO1"
    sky.set_follow(True)
    sky.grab()
    drag(sky, QPointF(700, 180), QPointF(650, 190))
    assert not sky.follow
    sky.set_follow(True)
    wheel(sky, QPointF(700, 180), -2)
    assert not sky.follow


def test_follow_needs_something_selected(app: QApplication) -> None:
    sky = view(app)
    sky.selected = None
    sky.set_follow(True)
    assert not sky.follow


# ---------------------------------------------------------- the cached layers


def test_a_moving_camera_does_not_repaint_the_ground_every_frame(app: QApplication) -> None:
    sky = view(app)
    sky.zoom_about(QPointF(700, 180), 2.5)
    sky.grab()
    builds = sky.ground_builds
    for _ in range(20):  # a slow drag, the way a hand moves
        sky.pan_by(-3, 1)
        sky.grab()
    assert sky.ground_builds - builds <= 6, "the cached layers are stretched, not redrawn"
    assert sky._stretch() <= CACHE_EDGE, "and never stretched past their spare edge"


def test_a_camera_that_jumps_redraws_at_once(app: QApplication) -> None:
    sky = view(app)
    sky.grab()
    builds = sky.ground_builds
    sky.pan_by(-3 * CACHE_EDGE, 0)
    sky.grab()
    assert sky.ground_builds == builds + 1
    assert sky._shift() is None, "the layers caught up with the camera"


def test_an_aircraft_stays_clickable_where_it_is_drawn_while_the_camera_moves(
    app: QApplication,
) -> None:
    sky = view(app)
    sky.zoom_about(QPointF(700, 180), 2.0)
    sky.grab()
    for _ in range(6):
        sky.pan_by(-9, 4)
        sky.grab()
        for at, fid in sky._hits:
            if sky.rect().adjusted(30, 30, -30, -30).contains(at.toPoint()):
                assert sky.flight_at(at) == fid
                break


def test_the_whole_widget_is_painted_at_every_zoom(app: QApplication) -> None:
    """No unpainted corner, even while the cached layers are catching up."""
    sky = view(app)
    for zoom in (1.0, 1.8, 3.4, 6.0):
        sky.reset_view()
        sky.zoom_about(QPointF(700, 180), zoom)
        sky.pan_by(-25, 9)  # move without letting the layers settle
        image = sky.grab().toImage()
        for x, y in ((2, 2), (sky.width() - 3, 2), (2, sky.height() - 3), (sky.width() - 3, 60)):
            assert image.pixelColor(x, y).alpha() == 255, f"a gap at {x},{y} on zoom {zoom}"


def test_a_parked_aircraft_is_hit_where_the_stand_layer_drew_it(app: QApplication) -> None:
    sky = view(app)
    parked = dict((fid, pt) for pt, fid in sky._hits).get("AG1")
    assert parked is not None
    assert sky.flight_at(parked) == "AG1"
    assert 0 < parked.x() < sky.width() and 0 < parked.y() < sky.height()


def test_the_gear_holds_the_body_off_the_ground(app: QApplication) -> None:
    sky = view(app)
    on_wheels = dict((fid, pt) for pt, fid in sky._hits)["AG1"]
    stand = sky.project(*sky.stands["A1"])
    assert on_wheels.y() < stand.y() - GEAR_H
