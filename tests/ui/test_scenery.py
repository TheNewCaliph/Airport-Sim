"""The world around the airfield, its light, and how both keep up with the camera."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from aom.ui import airliner, scenery
from aom.ui.airport_view import (
    FOLLOW_ZOOM,
    FRAME_MS,
    IDLE_MS,
    MAX_ZOOM,
    MIN_ZOOM,
    SLOW_FRAME_MS,
    AirportView,
    in_words,
    wing_state,
)
from aom.ui.plan import CACHE_EDGE
from aom.ui.scenery import MASTS, ambient, flood, town, woods
from tests.ui.test_airport_view import GATES, FakeClock, every_phase, flight, snapshot

NIGHT, NOON, DUSK = 23 * 60, 12 * 60, 18 * 60 + 45


@pytest.fixture(scope="module")
def app() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def field(
    clock: int = NOON, weather: str = "clear", size: tuple[int, int] = (1200, 380)
) -> AirportView:
    view = AirportView()
    view.now = FakeClock()
    view.resize(*size)
    view.set_gates(GATES)
    view.show_snapshot(snapshot([], weather, clock=clock))
    view.grab()
    return view


def picture(view: AirportView) -> QImage:
    return view.grab().toImage()


def light_at(view: AirportView, x: float, y: float) -> float:
    """The average brightness of a small patch of the picture round a spot on the plan."""
    image, at = picture(view), view.project(x, y)
    spots = [(int(at.x()) + dx, int(at.y()) + dy) for dx in range(-3, 4) for dy in range(-2, 3)]
    return sum(image.pixelColor(px, py).lightnessF() for px, py in spots) / len(spots)


# --------------------------------------------------------------------- the world


def test_the_town_is_the_same_every_time_and_keeps_off_the_airfield() -> None:
    first = town()
    town.cache_clear()
    assert town() == first
    for b in town():
        assert b.x0 < b.x1 and b.y0 < b.y1 and b.height > 0
        fire_station = 460 < b.x0 < 520 and 200 < b.y0 < 240
        assert b.y1 <= 0 or b.y0 >= 320 or fire_station, "no building stands on a taxiway"
    assert all(not (0 < x < 1100 and 20 < y < 300) for x, y, _ in woods()), "nor does a tree"


@pytest.mark.parametrize("zoom", [1.0, 2.5, 6.0, MAX_ZOOM])
@pytest.mark.parametrize("size", [(420, 190), (1200, 380), (1536, 864)])
def test_there_is_world_in_every_corner(
    app: QApplication, zoom: float, size: tuple[int, int]
) -> None:
    view = field(size=size)
    for corner in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        view.reset_view()
        view.zoom_about(QPointF(corner[0] * size[0], corner[1] * size[1]), zoom)
        view.pan_by((0.5 - corner[0]) * 6000, (0.5 - corner[1]) * 6000)
        image = picture(view)
        for px in (0, size[0] - 1):
            for py in (0, size[1] - 1):
                seen = image.pixelColor(px, py)
                assert seen.alpha() == 255 and seen.lightnessF() > 0.02, "a hole in the world"


# --------------------------------------------------------------------- the light


def test_night_is_dark_where_no_lamp_reaches_and_bright_under_the_floodlights(
    app: QApplication,
) -> None:
    day, night = field(NOON), field(NIGHT)
    open_grass, under_lamp = (250.0, 215.0), (MASTS[1] + 14, 112.0)
    assert light_at(night, *open_grass) < 0.45 * light_at(day, *open_grass)
    assert light_at(night, *under_lamp) > 1.8 * light_at(night, *open_grass)
    assert light_at(night, *under_lamp) > 0.45 * light_at(day, *under_lamp)


def test_floodlights_fall_off_with_distance() -> None:
    mast = MASTS[1]
    levels = [flood(mast, scenery.MAST_Y + scenery.POOL_AT + d) for d in range(0, 80, 8)]
    assert levels == sorted(levels, reverse=True) and levels[0] > 0.8 and levels[-1] < 0.05


def test_the_sky_gets_darker_through_dusk_and_warm_in_the_middle_of_it() -> None:
    totals = [sum(ambient(n / 10, 0.0)) for n in range(11)]
    assert totals == sorted(totals, reverse=True)
    red, _, blue = ambient(0.5, 1.0)
    assert red > blue, "a low sun is warm"
    red, _, blue = ambient(1.0, 0.0)
    assert blue > red, "moonlight is not"


def test_lit_windows_come_up_at_night(app: QApplication) -> None:
    def warm_spots(view: AirportView) -> int:
        image = picture(view)
        box = QRectF(view.project(120, 78, 11), view.project(300, 78, 0)).normalized()
        return sum(
            QColor(image.pixel(px, py)).red() > 150
            and QColor(image.pixel(px, py)).red() > QColor(image.pixel(px, py)).blue() + 20
            for px in range(int(box.left()), int(box.right()), 2)
            for py in range(int(box.top()), int(box.bottom()), 2)
        )

    assert warm_spots(field(NIGHT)) > 10 * max(1, warm_spots(field(NOON)))


def test_wet_ground_shines_at_night(app: QApplication) -> None:
    dry, wet = field(NIGHT), field(NIGHT, "rain")
    assert dry._field is not None and wet._field is not None
    a, b = dry._baked(dry._field).toImage(), wet._baked(wet._field).toImage()
    at = dry.project(MASTS[1], 116) + QPointF(CACHE_EDGE, CACHE_EDGE)
    px, py = int(at.x()), int(at.y())
    assert b.pixelColor(px, py).lightnessF() > a.pixelColor(px, py).lightnessF()


def test_an_aircraft_is_painted_by_the_light_it_stands_in(app: QApplication) -> None:
    def brightness(light: tuple[float, float, float]) -> float:
        falling, given = airliner._light(normals, paints, *light)
        return float((falling + given)[top].mean())

    import numpy as np

    faces, paints, _ = airliner.mesh(True)
    across = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals = across / np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
    top = normals[:, 2] > 0.4  # what is seen from above
    noon, moon, apron = (brightness(light) for light in ((0, 0, 0), (1, 0, 0), (1, 0, 1)))
    assert moon < apron < noon
    cabin = paints == airliner.CABIN
    _, given = airliner._light(normals, paints, 1.0, 0.0, 0.0)
    assert given[cabin].min() > 0.3 > given[paints == airliner.BODY].max(), "windows glow"


# ------------------------------------------------------- keeping up with the camera


def test_a_new_field_is_built_behind_the_old_one_without_holding_up_a_frame(
    app: QApplication,
) -> None:
    view = field()
    built = view.ground_builds
    view.zoom_about(QPointF(600, 190), 2.0)
    view.grab()
    assert view.ground_builds == built and view._pending is not None, "still on its way"
    left = [len(view._pending.steps)]
    while view._pending is not None:
        view.grab()
        left.append(len(view._pending.steps) if view._pending else 0)
        assert len(left) < 200, "it has to finish"
    assert left[-1] == 0 and view.ground_builds == built + 1
    assert view._field is not None and view._field.camera == view._camera_now()
    assert view._shift() is None, "sharp again"


def test_a_field_built_in_steps_is_the_field_built_at_once(app: QApplication) -> None:
    slow, fast = field(NIGHT), field(NIGHT)
    for view in (slow, fast):
        view.zoom_about(QPointF(600, 190), 2.0)
    slow.grab()
    while slow._pending is not None:
        slow.grab()
    fast._field = fast._wide = fast._pending = None
    fast.grab()
    assert slow._field is not None and fast._field is not None
    assert slow._field.ground == fast._field.ground
    assert slow._field.lamps == fast._field.lamps


def test_a_zoom_paints_ahead_for_where_it_will_end(app: QApplication) -> None:
    view = field(NIGHT)
    view.show_snapshot(snapshot(every_phase(), clock=NIGHT + 1))
    view.grab()
    view.glide_zoom(QPointF(600, 190), 2.0)
    aim = view._aim()
    assert aim[0] == pytest.approx(2.0, abs=1e-3) and view.zoom < 1.6, "asking moves nothing"
    view.grab()
    assert view._pending is not None
    assert view._pending.camera == pytest.approx(aim, abs=0.2)
    for _ in range(80):
        view.grab()
    assert view._field is not None
    assert view._field.camera[0] == view._stand_camera[0] == view._camera_now()[0], "sharp"


def test_changing_direction_in_the_middle_of_a_zoom_recovers(app: QApplication) -> None:
    view = field()
    view.show_snapshot(snapshot(every_phase(), clock=NOON + 1))
    for k in range(40):
        if k % 3 == 0:
            spot = QPointF(100 + 25 * k, 40 + 7 * k)
            view.glide_zoom(spot, 1.8 if k % 2 else 1 / 1.7)
        if k % 7 == 0:
            view.pan_by(90, -30)
        view.grab()
    for _ in range(120):
        view.grab()
    assert view._pending is None and view._stand_work is None
    assert view._field is not None and view._covers(view._field.camera)
    assert view._field.camera[0] == view._camera_now()[0]
    assert view._stand_camera[0] == view._camera_now()[0]


def test_zooming_out_never_shows_an_edge(app: QApplication) -> None:
    view = field()
    view.zoom_about(QPointF(600, 190), 6.0)
    for _ in range(120):
        view.grab()
    for _ in range(6):
        view.zoom_about(QPointF(600, 190), 0.7)
        image = picture(view)
        for px in (0, 599, 1199):
            for py in (0, 379):
                assert image.pixelColor(px, py).lightnessF() > 0.05


def test_changing_light_costs_a_blend_and_not_a_new_ground(app: QApplication) -> None:
    view = field()
    built = view.ground_builds
    for clock in range(17 * 60, 20 * 60, 7):
        view.show_snapshot(snapshot([], "clear" if clock % 2 else "rain", clock=clock))
        view.grab()
    assert view.ground_builds == built


# ------------------------------------------------------------------- the animation


def test_a_zoom_starts_at_once_and_glides_to_where_it_was_sent(app: QApplication) -> None:
    view = field()
    at = QPointF(300, 150)
    under = view._tf.inverted()[0].map(at)
    view.glide_zoom(at, 2.0)
    zooms = [view.zoom]
    assert 1.0 < zooms[0] < 2.0
    for _ in range(60):
        view.grab()
        zooms.append(view.zoom)
    assert zooms == sorted(zooms), "it never goes back on itself"
    assert zooms[-1] == pytest.approx(2.0, rel=0.01)
    moved = view.project(under.x(), under.y()) - at
    assert moved.manhattanLength() < 3.0, "the spot under the pointer stays under it"


def test_several_wheel_notches_add_up_and_stop_at_the_limits(app: QApplication) -> None:
    view = field()
    for _ in range(3):
        view.glide_zoom(QPointF(600, 190), 1.2)
    view.settle()
    assert view.zoom == pytest.approx(1.2**3, rel=1e-6)
    view.glide_zoom(QPointF(600, 190), 1000.0)
    view.settle()
    assert view.zoom == MAX_ZOOM and view._glide is None
    view.glide_zoom(QPointF(600, 190), 1e-6)
    view.settle()
    assert view.zoom == MIN_ZOOM and view._glide is None


def test_going_home_glides_and_ends_exactly_on_the_whole_field(app: QApplication) -> None:
    view = field()
    view.zoom_about(QPointF(200, 100), 5.0)
    view.glide_home()
    for _ in range(80):
        view.grab()
    assert view.zoom == MIN_ZOOM and view.offset == QPointF() and not view._homing


def test_following_glides_in(app: QApplication) -> None:
    view = field()
    view.show_snapshot(snapshot(every_phase(), clock=NOON + 1))
    view.selected = "TO1"
    view.set_follow(True)
    assert view.zoom < FOLLOW_ZOOM
    for _ in range(60):
        view.grab()
    assert view.zoom == pytest.approx(FOLLOW_ZOOM, rel=0.02)


def test_a_jet_bridge_runs_out_after_arrival_and_back_before_departure(app: QApplication) -> None:
    from dataclasses import replace

    view = field()
    clock = view.now
    assert isinstance(clock, FakeClock)
    reach: list[float] = []
    away: list[bool] = []
    day = [("AA1", "landing", 0.5), ("AA1", "taxi_in", 0.1), *[("AA1", "at_gate", 0.0)] * 6,
           *[("AA2", "at_gate", 0.0)] * 3, ("AA2", "pushback", 0.1), ("AA2", "pushback", 0.6),
           *[("AA2", "taxi_out", k / 8) for k in range(1, 4)]]  # fmt: skip
    for k, (fid, phase, progress) in enumerate(day):
        shown = replace(flight(fid, phase, progress, "A3"), arrival=fid == "AA1")
        view.show_snapshot(snapshot([shown], clock=NOON + 1 + k))
        for _ in range(10):
            clock.t += 0.1
            view.grab()
            reach.append(view._reaches({f.gate_id or "" for f in view.on_field()
                                        if f.phase == "at_gate"})["A3"])  # fmt: skip
            away.append(any(f.phase == "pushback" and f.progress > 0.2 for f in view.on_field()))
    out = reach.index(1.0)
    assert reach[0] == 0.0 and reach[-1] == 0.0
    assert reach[: out + 1] == sorted(reach[: out + 1]), "out once, without a jerk"
    assert any(0.0 < r < 1.0 for r in reach[:out]), "and it takes its time"
    assert reach[away.index(True)] == 0.0, "clear of the aircraft before it has gone anywhere"
    assert max(abs(b - a) for a, b in zip(reach, reach[1:], strict=False)) < 0.35


def test_the_wing_changes_shape_with_what_it_is_doing() -> None:
    assert wing_state(flight("X", "landing", 0.3)) == airliner.SPOILERS
    assert wing_state(flight("X", "approach", 0.3)) == airliner.FLAPS
    assert wing_state(flight("X", "take_off", 0.3)) == airliner.FLAPS
    assert wing_state(flight("X", "at_gate", 0.0)) == airliner.CLEAN
    clean, flaps, spoilers = (len(airliner.mesh(True, k)[0]) for k in range(3))
    assert clean < flaps < spoilers


def test_frames_come_faster_when_the_computer_can_keep_up(app: QApplication) -> None:
    view = field()
    view.show_snapshot(snapshot(every_phase(), clock=NOON + 1))
    view._cost = 3.0
    view._animate()
    assert view._interval == FRAME_MS
    view._cost = 25.0
    view._animate()
    assert view._interval == SLOW_FRAME_MS
    assert isinstance(view.now, FakeClock)
    view.now.t += 100
    view._animate()
    assert view._interval == IDLE_MS, "nothing on the field is moving"


@pytest.mark.parametrize("weather", ["clear", "rain", "storm"])
@pytest.mark.parametrize("clock", [NIGHT, 6 * 60, NOON, DUSK])
@pytest.mark.parametrize("zoom", [1.0, 4.0, 12.0])
def test_everything_paints_in_any_light_and_weather(
    app: QApplication, weather: str, clock: int, zoom: float
) -> None:
    view = field(clock, weather)
    view.selected, view.hovered = "TO1", "TK1"
    for spot in ((150.0, 110.0), (430.0, 230.0), (900.0, 240.0)):
        view.reset_view()
        view.zoom_about(view.project(*spot), zoom)
        view.show_snapshot(snapshot(every_phase(), weather, clock=clock + 1))
        for _ in range(4):
            assert isinstance(view.now, FakeClock)
            view.now.t += 0.17
            assert not view.grab().isNull()


# ----------------------------------------------------------------- the human touch


def test_the_news_says_what_is_happening_in_plain_words(app: QApplication) -> None:
    view = field()
    assert view.news() == "All quiet on the runway"
    view.show_snapshot(snapshot([flight("PK300", "pushback", 0.2, "A3", delay=22)], clock=NOON + 1))
    assert isinstance(view.now, FakeClock)
    view.now.t += 5
    shown = {f.flight_id: f for f in view.on_field()}
    if shown["PK300"].phase == "pushback":
        assert view.news() == "PK300 is pushing back from A3, bound for Dubai, 22 min late"
    words = in_words(flight("PK301", "landing", 0.2, "A3"))
    assert words == "PK301 from Karachi is landing"


def test_a_line_of_news_stays_long_enough_to_read(app: QApplication) -> None:
    view = field()
    assert isinstance(view.now, FakeClock)
    changes, last = [], ""
    view.show_snapshot(snapshot(every_phase(), clock=NOON + 1))
    for minute in range(2, 12):
        view.show_snapshot(snapshot(every_phase(), clock=NOON + minute))
        for _ in range(10):
            view.now.t += 0.1
            if view.news() != last:
                last = view.news()
                changes.append(view.now.t)
    assert all(b - a > 0.9 for a, b in zip(changes, changes[1:], strict=False))
