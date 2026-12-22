"""What stands still: the airfield's surfaces and buildings, the town around it, and the light.

A *field* is one finished picture of all of it for one position of the camera.
It is made of three parts, painted once:

* the ground, in daylight colours;
* a light map, small and soft: how much light falls on each spot at night, dim
  blue moonlight with warm pools under the floodlights and street lamps;
* the lamps themselves, which are added on top.

The time of day only changes how the three are combined, so night is the day
picture *lit differently*, not the day picture behind a dark filter: under a
floodlight the concrete, its joints and its paint come up almost as by day.

Painting a field takes far longer than one frame, so it is cut into short steps.
While the camera moves, the finished field slides and stretches along with it,
and a sharp one for the new place is built a few steps per frame behind it.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import TypeVar

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QTransform,
)

from aom.ui import theme
from aom.ui.plan import (
    CACHE_EDGE,
    EXIT_X,
    HOLD_X,
    INBOUND_Y,
    LABELS,
    LIFT,
    REMOTE,
    RUNWAY_EAST,
    RUNWAY_HALF,
    RUNWAY_WEST,
    RUNWAY_Y,
    TAXIWAY_Y,
    TERMINAL_BACK,
    TERMINAL_FRONT,
    TERMINALS,
    TOWER_AT,
    TOWER_HEIGHT,
    TURN,
    WIDE_BODY,
    Point,
    along,
    rounded,
)

Camera = tuple[float, float, float]
Rgb = tuple[float, float, float]

BUDGET_MS = 6.0  # how long a frame may spend on a field that is still being built
LIGHT_SCALE = 4  # the light map is this many times smaller than the picture
NIGHT_STEPS, WARM_STEPS = 24, 8  # how finely dawn and dusk are divided

WALL_H = 11.0  # terminal walls up to the eaves
VAULT = 6.5  # how much higher the middle of the roof is
SHED = 9.5  # buildings no taller than this are warehouses
OVERHANG = 5.0  # how far the roof reaches out over the glass
BOULEVARD_Y, AVENUE_Y, PERIMETER_Y = -22.0, -94.0, 306.0  # roads: terminals, city, runway side
CAR_PARK = (-78.0, -36.0)
HANGARS = ((1014.0, 1092.0, 30.0, 80.0), (1014.0, 1092.0, 92.0, 142.0))
TANKS = ((-14.0, 66.0, 11.0), (14.0, 78.0, 9.0), (-12.0, 96.0, 11.0), (14.0, 106.0, 9.0))
MAST_Y, MAST_H = 95.0, 24.0
MASTS = tuple(76.0 + 60.5 * k for k in range(16))
POOL = (52.0, 40.0)  # a floodlight's pool: half its width and its depth
POOL_AT = 28.0  # how far in front of the mast it falls


# ================================================================= the light


def _rgb(hex_code: str) -> Rgb:
    c = QColor(hex_code)
    return c.redF(), c.greenF(), c.blueF()


def _lerp(a: Rgb, b: Rgb, f: float) -> Rgb:
    return a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f


def flood(x: float, y: float) -> float:
    """How strongly the apron floodlights reach a spot on the plan, 0..1. O(masts nearby)."""
    dark = 1.0
    for mast in MASTS:
        dx = (x - mast) / POOL[0]
        if abs(dx) < 1.0:
            dy = (y - MAST_Y - POOL_AT) / POOL[1]
            reach = dx * dx + dy * dy
            if reach < 1.0:
                dark *= 1.0 - 0.85 * (1.0 - reach) ** 1.4
    return 1.0 - dark


def ambient(night: float, warm: float) -> Rgb:
    """What the sky alone leaves of a daylight colour, per channel. O(1).

    Darkness comes late: halfway through dusk the ground is still bright, and
    warm, and the lamps are already on.
    """
    sky = _lerp((1.0, 1.0, 1.0), _rgb(theme.NIGHT_AMBIENT), night**1.5)
    low = _lerp((1.0, 1.0, 1.0), _rgb(theme.DUSK_AMBIENT), warm)
    return sky[0] * low[0], sky[1] * low[1], sky[2] * low[2]


# ================================================================== the town


@dataclass(frozen=True, slots=True)
class Building:
    x0: float
    y0: float
    x1: float
    y1: float
    height: float
    front: str
    seed: int

    @property
    def order(self) -> float:
        """How far from the camera its front is; the plan is turned ten degrees. O(1)."""
        return self.y1 - 0.18 * (self.x0 + self.x1) / 2


@lru_cache(maxsize=1)
def town() -> tuple[Building, ...]:
    """Every building beyond the fence, farthest first. The same town every time. O(n log n)."""
    rng = random.Random(1947)
    out: list[Building] = []

    def block(x: float, y: float, w: float, d: float, tall: float, full: float) -> None:
        lots = rng.choice((1, 2, 2, 3))
        for k in range(lots):
            if rng.random() > full:
                continue
            x0 = x + w * k / lots + 2
            x1 = x + w * (k + 1) / lots - 2
            deep = d * rng.uniform(0.55, 0.95)
            y0 = y + (d - deep) * rng.random()
            height = tall * rng.uniform(0.45, 1.25)
            out.append(
                Building(x0, y0, x1, y0 + deep, height, rng.choice(theme.CITY), rng.randrange(9999))
            )

    for row in range(13):  # the city, rising towards its centre
        y = -160.0 - row * 62
        for column in range(-12, 24):
            x = column * 84.0
            centre = math.exp(-(((x - 700) / 330) ** 2) - ((y + 520) / 210) ** 2)
            block(x, y, 72, 50, 11 + 62 * centre + 0.006 * -y, 0.92)
    for row in range(7):  # low suburbs beyond the runway
        y = 372.0 + row * 58
        for column in range(-9, 20):
            block(column * 92.0, y, 78, 44, 7.0, 0.5)
    out.append(Building(852, -78, 926, -46, 27.0, theme.CITY[4], 7))  # the airport hotel
    out.append(Building(470, 214, 512, 230, 6.0, theme.CITY[3], 3))  # the fire station
    return tuple(sorted(out, key=lambda b: b.order))


@lru_cache(maxsize=1)
def woods() -> tuple[tuple[float, float, float], ...]:
    """Every tree as (x, y, crown), farthest first. O(n log n)."""
    rng = random.Random(7)
    trees = [(x + rng.uniform(-3, 3), BOULEVARD_Y - 9.5, 2.6) for x in range(-300, 1300, 17)]
    trees += [(x + rng.uniform(-3, 3), 1.0, 2.2) for x in range(60, 810, 21)]
    trees += [(x + rng.uniform(-4, 4), AVENUE_Y + 11, 3.2) for x in range(-500, 1500, 24)]
    trees += [(x + rng.uniform(-6, 6), PERIMETER_Y + 11, 3.4) for x in range(-400, 1400, 27)]
    for _ in range(150):  # loose clumps on the open ground
        x, y = rng.uniform(-500, 1500), rng.uniform(322, 366)
        trees.append((x, y, rng.uniform(2.6, 5.2)))
    for _ in range(80):
        trees.append((rng.uniform(-420, -40), rng.uniform(-10, 290), rng.uniform(2.6, 5.4)))
        trees.append((rng.uniform(1105, 1500), rng.uniform(-10, 200), rng.uniform(2.6, 5.4)))
    for _ in range(320):  # street trees and parks in the town
        trees.append((rng.uniform(-900, 1900), rng.uniform(-880, -112), rng.uniform(2.4, 4.6)))
    return tuple(sorted(trees, key=lambda t: t[1] - 0.18 * t[0]))


# ================================================================== the lamps


@lru_cache(maxsize=900)
def _halo(hex_code: str, radius: int, core: int, alpha: int) -> QPixmap:
    """A lamp as a small picture, sizes in half pixels: drawn once, stamped many times. O(1)."""
    r = radius / 2
    side = math.ceil(2 * r) + 2
    pixmap = QPixmap(side, side)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    middle = QPointF(side / 2, side / 2)
    glow = QRadialGradient(middle, r)
    for at, share in ((0.0, 0.62), (0.18, 0.34), (0.45, 0.10), (1.0, 0.0)):
        glow.setColorAt(at, theme.colour(hex_code, int(alpha * share)))
    p.setBrush(QBrush(glow))
    p.drawEllipse(middle, r, r)
    bright = QRadialGradient(middle, max(0.6, core / 2))
    bright.setColorAt(0.0, _mix(hex_code, theme.ON_FILL, 0.75, alpha))
    bright.setColorAt(0.55, _mix(hex_code, theme.ON_FILL, 0.35, alpha))
    bright.setColorAt(1.0, theme.colour(hex_code, 0))
    p.setBrush(QBrush(bright))
    p.drawEllipse(middle, max(0.6, core / 2), max(0.6, core / 2))
    p.end()
    return pixmap


@dataclass(slots=True)
class Field:
    """One picture of everything that stands still, for one camera. See the module docstring."""

    key: tuple[object, ...]
    camera: Camera
    ground: QImage
    lamps: QImage
    wet: QImage
    light: QImage
    steps: list[Callable[[], None]] = field(default_factory=list)
    baked: QPixmap | None = None
    baked_for: tuple[int, int, bool, bool] | None = None


def void(_: object) -> None:
    """Run something for its effect alone. O(1)."""


T = TypeVar("T")
Lamp = tuple[float, float, float, str, float]  # x, y, height, colour, size
Pool = tuple[float, float, float, float, str, float]


class Scenery:
    """Paints fields and keeps one ready for the camera. Mixed into ``AirportView``."""

    # what the view provides
    gates: list[str]
    stands: dict[str, Point]
    zoom: float
    offset: QPointF
    now: Callable[[], float]
    _base: QTransform
    _tf: QTransform
    width: Callable[[], int]
    height: Callable[[], int]
    devicePixelRatioF: Callable[[], float]  # noqa: N815 (Qt's name)
    project: Callable[..., QPointF]
    _unit: Callable[[float, float], float]
    _flat: Callable[..., QPolygonF]
    _camera: Callable[[float, QPointF], QTransform]
    _aim: Callable[[], Camera]

    def _start_scenery(self) -> None:
        self._field: Field | None = None
        self._pending: Field | None = None
        self._wide: Field | None = None  # the whole field, kept behind a zoomed-in one
        self._lighting: tuple[float, float] = (0.0, 0.0)  # night, warmth
        self._air = (False, False)  # raining, and storming
        self._live = False  # painting things that move, which are lit one by one
        self.ground_builds = 0  # how many fields have been painted

    # ------------------------------------------------------------ keeping a field ready

    def _camera_now(self) -> Camera:
        """The camera as a comparable value. O(1)."""
        return (round(self.zoom, 4), round(self.offset.x(), 1), round(self.offset.y(), 1))

    def _frozen(self, camera: Camera) -> QTransform:
        """The transform a layer for this camera is painted with.

        It carries the spare edge, so a point at the top-left of the widget
        lands ``CACHE_EDGE`` into the layer rather than on its corner.
        """
        zoom, ox, oy = camera
        edge = QTransform()
        edge.translate(CACHE_EDGE, CACHE_EDGE)
        return self._base * self._camera(zoom, QPointF(ox, oy)) * edge

    def _shift_from(self, camera: Camera) -> QTransform | None:
        """What moves a layer painted for ``camera`` to where it belongs now. O(1)."""
        if camera == self._camera_now():
            return None
        zoom, ox, oy = camera
        k = self.zoom / zoom
        shift = QTransform()
        shift.translate(self.offset.x() - ox * k, self.offset.y() - oy * k)
        shift.scale(k, k)
        return shift

    def _covers(self, camera: Camera) -> bool:
        """Whether a layer painted for ``camera`` still reaches every corner of the view. O(1)."""
        shift = self._shift_from(camera)
        if shift is None:
            return True
        w, h = self.width(), self.height()
        layer = QRectF(-CACHE_EDGE, -CACHE_EDGE, w + 2 * CACHE_EDGE, h + 2 * CACHE_EDGE)
        return shift.mapRect(layer).contains(QRectF(0, 0, w, h))

    def _keep_field(self) -> Field:
        """The field to show this frame, moving on with the next one if one is due. O(steps)."""
        key = (self.width(), self.height(), tuple(self.gates), self.devicePixelRatioF())
        camera, aim = self._camera_now(), self._aim()
        if self._field is None or self._field.key != key:
            self._wide = self._pending = None
            self._field = self._finished(self._begin(key, camera))
        elif aim != self._field.camera:
            old = self._field.camera
            moved = max(abs(aim[1] - old[1]), abs(aim[2] - old[2]))
            behind = self._wide is not None and self._covers(self._wide.camera)
            if not self._covers(old) and not behind:
                self._pending = None  # nothing to show there: it has to be now
                self._field = self._finished(self._begin(key, camera))
            elif self._pending is None and (aim[0] != old[0] or moved > CACHE_EDGE * 0.35):
                self._pending = self._begin(key, aim)
        if self._pending is not None:
            started = time.perf_counter()
            while self._pending.steps:
                self._pending.steps.pop(0)()
                if (time.perf_counter() - started) * 1000 > BUDGET_MS:
                    break
            if not self._pending.steps:
                if self._covers(self._pending.camera):
                    self._field, self._pending = self._pending, None
                    self.ground_builds += 1
                elif self._pending.camera != aim:
                    self._pending = None  # the camera has gone somewhere else since
        if self._field.camera[0] == 1.0:
            self._wide = self._field
        return self._field

    def _finished(self, field_: Field) -> Field:
        while field_.steps:
            field_.steps.pop(0)()
        self.ground_builds += 1
        return field_

    def _image(self, scale: float = 1.0, opaque: bool = False) -> QImage:
        """An empty picture, the widget plus its spare edge. O(pixels)."""
        ratio = self.devicePixelRatioF() * scale
        side = 2 * CACHE_EDGE
        size = QSize(
            max(1, math.ceil((self.width() + side) * ratio)),
            max(1, math.ceil((self.height() + side) * ratio)),
        )
        kind = QImage.Format.Format_RGB32 if opaque else QImage.Format.Format_ARGB32_Premultiplied
        image = QImage(size, kind)
        image.setDevicePixelRatio(ratio)
        image.fill(theme.colour(theme.SAND) if opaque else Qt.GlobalColor.transparent)
        return image

    def _begin(self, key: tuple[object, ...], camera: Camera) -> Field:
        """A new field and the list of short steps that paint it. O(1)."""
        made = Field(
            key, camera, self._image(opaque=True), self._image(), self._image(),
            self._image(1 / LIGHT_SCALE),
        )  # fmt: skip
        frozen = self._frozen(camera)

        def on(image: QImage, paint: Callable[[QPainter], None]) -> Callable[[], None]:
            def step() -> None:
                live, self._tf, self._live = self._tf, frozen, False
                p = QPainter(image)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                try:
                    paint(p)
                finally:
                    p.end()
                    self._tf = live

            return step

        def split(items: list[T], size: int) -> Iterable[list[T]]:
            return (items[k : k + size] for k in range(0, len(items), size))

        ground, steps = made.ground, made.steps

        def plan_town() -> None:
            """Leave out everything this camera cannot see, then line up the rest."""
            houses = self._in_view(
                town(), [((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, 48.0, b.height) for b in town()],
                frozen,
            )  # fmt: skip
            trees = self._in_view(woods(), [(x, y, 8.0, 8.0) for x, y, _ in woods()], frozen)
            lamps = self._lamps()
            lamps = self._in_view(lamps, [(x, y, 4.0, z) for x, y, z, _, _ in lamps], frozen)
            pools = _pools()
            pools = self._in_view(pools, [(x, y, max(a, b), 0.0) for x, y, a, b, _, _ in pools],
                                  frozen)  # fmt: skip
            for behind in (True, False):
                for some in split([b for b in houses if (b.y1 < 0) == behind], 24):
                    steps.append(on(ground, partial(self._paint_buildings, group=some)))
                for wood in split([t for t in trees if (t[1] < 0) == behind], 50):
                    steps.append(on(ground, partial(self._paint_trees, group=wood)))
                if behind:
                    for letter in TERMINALS:
                        steps.append(on(ground, partial(self._paint_terminal, letter=letter)))
                    steps.append(on(ground, self._paint_tower))
                    steps.append(on(ground, self._paint_outbuildings))
                    steps.append(on(ground, self._paint_signs))
            for lit in split(pools, 120):
                steps.append(on(made.light, partial(self._paint_light_map, group=lit)))
            for some in split(houses, 40):
                steps.append(on(made.lamps, partial(self._light_windows, group=some)))
            for letter in TERMINALS:
                steps.append(on(made.lamps, partial(self._light_terminal, letter=letter)))
            steps.append(on(made.lamps, self._light_outbuildings))
            steps.append(on(made.lamps, self._light_signs))
            for lamp in split(lamps, 130):
                steps.append(on(made.lamps, partial(self._light_lamps, group=lamp)))
                steps.append(on(made.wet, partial(self._light_reflections, group=lamp)))
            steps.append(lambda: void(self._baked(made)))

        steps.append(on(ground, self._paint_grass))
        for part in range(3):
            steps.append(on(ground, partial(self._paint_patches, part=part)))
        steps.append(on(ground, self._paint_landside))
        steps.append(on(ground, self._paint_roads))
        for letter in TERMINALS:
            steps.append(on(ground, partial(self._paint_car_park, letter=letter)))
        steps.append(on(ground, self._paint_paving))
        steps.append(on(ground, self._paint_runway))
        steps.append(on(ground, self._paint_taxi_lines))
        steps.append(on(ground, self._paint_stands))
        steps.append(plan_town)
        return made

    def _in_view(
        self, items: Sequence[T], where: list[tuple[float, float, float, float]], tf: QTransform
    ) -> list[T]:
        """The items that touch a layer, each given as (x, y, reach, height). O(n)."""
        if not items:
            return []
        at = np.array(where)
        x, y = at[:, 0], at[:, 1]
        w = tf.m13() * x + tf.m23() * y + tf.m33()
        px = (tf.m11() * x + tf.m21() * y + tf.m31()) / w
        py = (tf.m12() * x + tf.m22() * y + tf.m32()) / w
        unit = np.hypot(tf.m11() - px * tf.m13(), tf.m12() - py * tf.m13()) / np.abs(w)
        span, up = at[:, 2] * unit, at[:, 3] * unit
        wide, tall = self.width() + 2 * CACHE_EDGE, self.height() + 2 * CACHE_EDGE
        seen = (px > -span) & (px < wide + span) & (py > -span) & (py < tall + span + up)
        return [items[k] for k in np.flatnonzero(seen & (w > 0)).tolist()]

    # ----------------------------------------------------------- lighting a field

    def _relight(self, night: float, warm: float, weather: str) -> None:
        """Set how much of the night it is, how warm the light is, and the weather. O(1)."""
        self._lighting = (night, warm)
        self._air = (weather in ("rain", "storm"), weather == "storm")

    def _baked(self, made: Field) -> QPixmap:
        """The field as it looks right now: ground x light map + lamps. O(pixels), then cached."""
        night, warm = self._lighting
        wet, storm = self._air
        now = (round(night * NIGHT_STEPS), round(warm * WARM_STEPS), wet, storm)
        if made.baked is not None and made.baked_for == now:
            return made.baked
        night, warm = now[0] / NIGHT_STEPS, now[1] / WARM_STEPS
        picture = made.ground.copy()
        area = QRectF(0, 0, self.width() + 2 * CACHE_EDGE, self.height() + 2 * CACHE_EDGE)
        p = QPainter(picture)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if wet:  # wet ground is darker by day and shines by night
            p.fillRect(
                area, theme.colour(theme.NIGHT, int((62 if storm else 36) * (1 - 0.7 * night)))
            )
        if night > 0 or warm > 0:
            light = QImage(made.light.size(), QImage.Format.Format_RGB32)
            light.setDevicePixelRatio(made.light.devicePixelRatio())
            sky = ambient(night, warm)
            light.fill(QColor.fromRgbF(*sky))
            q = QPainter(light)
            q.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            q.setOpacity(night)
            q.drawImage(QPointF(0, 0), made.light)
            q.end()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
            p.drawImage(area, light)
        if warm > 0:  # violet in the shadows, and the low sun raking in from the west
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
            p.fillRect(area, theme.colour(theme.DUSK_SHADE, int(120 * warm)))
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            rake = QLinearGradient(area.topLeft(), QPointF(area.width() * 0.9, area.height()))
            rake.setColorAt(0.0, theme.colour(theme.DUSK, int(64 * warm)))
            rake.setColorAt(0.5, theme.colour(theme.DUSK, int(20 * warm)))
            rake.setColorAt(1.0, theme.colour(theme.DUSK, 0))
            p.fillRect(area, QBrush(rake))
        self._haze(p, area, made.camera, night, warm, storm)
        lit = night**0.8
        if lit > 0.01:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            p.setOpacity(lit)
            p.drawImage(QPointF(0, 0), made.lamps)
            if wet:
                p.setOpacity(lit * 0.9)
                p.drawImage(QPointF(0, 0), made.wet)
        p.end()
        made.baked, made.baked_for = QPixmap.fromImage(picture), now
        return made.baked

    def _haze(
        self, p: QPainter, area: QRectF, camera: Camera, night: float, warm: float, storm: bool
    ) -> None:
        """Air between the camera and the far town: it takes on the colour of the sky. O(1)."""
        live, self._tf = self._tf, self._frozen(camera)
        near, distant = self.project(500, -90).y(), self.project(500, -640).y()
        self._tf = live
        hue = _mix(theme.HAZE["storm" if storm else "day"], theme.HAZE["dusk"], min(1, warm * 1.3))
        hue = _mix(hue.name(), theme.HAZE["night"], night)
        veil = QLinearGradient(QPointF(0, near), QPointF(0, distant))
        thick = 235 if storm else 205
        for at, share in ((0.0, 0.0), (0.35, 0.30), (0.7, 0.72), (1.0, 1.0)):
            shade = QColor(hue)
            shade.setAlpha(int(thick * share * (1.0 - 0.25 * night)))
            veil.setColorAt(at, shade)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        p.setOpacity(1.0)
        p.fillRect(QRectF(0, 0, area.width(), max(0.0, near)), QBrush(veil))

    def _tone(self, hex_code: str, x: float, y: float) -> QColor:
        """A paint colour as it looks at a spot right now. Only for what moves. O(masts nearby)."""
        colour = QColor(hex_code)
        night, warm = self._lighting
        if not self._live or (night <= 0 and warm <= 0):
            return colour
        sky = ambient(night, warm)
        pool = flood(x, y) * night * 0.9
        lamp = _rgb(theme.FLOOD_LIGHT)
        return QColor(
            *(
                min(255, int(value * min(1.0, s * 1.25 + pool * lit)))
                for value, s, lit in zip(
                    (colour.red(), colour.green(), colour.blue()), sky, lamp, strict=True
                )
            )
        )

    def _paint_light_map(self, p: QPainter, group: list[Pool]) -> None:
        """Warm pools under every lamp, to be added to the moonlight. O(lamps)."""
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for x, y, rx, ry, hex_code, power in group:
            unit, at = self._unit(x, y), self.project(x, y)
            glow = pool_picture(hex_code)
            wide, tall = rx * unit, ry * unit * 0.62
            p.setOpacity(power)
            p.drawPixmap(
                QRectF(at.x() - wide, at.y() - tall, 2 * wide, 2 * tall), glow, QRectF(glow.rect())
            )

    # -------------------------------------------------------------- small painters

    def _rect(self, x0: float, y0: float, x1: float, y1: float) -> QPolygonF:
        """A rectangle on the plan, as it is seen. O(1)."""
        return self._tf.map(
            QPolygonF([QPointF(x0, y0), QPointF(x1, y0), QPointF(x1, y1), QPointF(x0, y1)])
        )

    def _grain(self, p: QPainter, shape: QPolygonF, scale: float, strength: float) -> None:
        """Fine texture over a painted surface: ``scale`` plan units to a texel. O(pixels)."""
        unit = self._unit(500.0, 160.0)
        size = max(0.5, scale * unit)
        brush = QBrush(_noise())
        brush.setTransform(QTransform.fromScale(size, size * 0.6))
        p.setPen(Qt.PenStyle.NoPen)
        p.setOpacity(strength)
        p.setBrush(brush)
        p.drawPolygon(shape)
        p.setOpacity(1.0)

    def _paint_grass(self, p: QPainter) -> None:
        """Dry ground to the horizon, and mown grass inside the fence."""
        p.setPen(Qt.PenStyle.NoPen)
        whole = self._rect(-2600, -2600, 3600, 860)
        p.setBrush(theme.colour(theme.SAND))
        p.drawPolygon(whole)
        inside = self._rect(-420, -8, 1500, PERIMETER_Y - 5)
        p.setBrush(theme.colour(theme.GRASS))
        p.drawPolygon(inside)
        p.setBrush(theme.colour(theme.GRASS_LIGHT, 60))
        for stripe in range(-420, 1500, 36):
            p.drawPolygon(self._rect(stripe, -8, stripe + 18, PERIMETER_Y - 5))
        p.setBrush(theme.colour(theme.VERGE))
        p.drawPolygon(self._rect(-900, PERIMETER_Y + 5, 1900, 368))
        p.drawPolygon(self._rect(-900, CAR_PARK[0] - 6, 1900, BOULEVARD_Y - 5))
        self._grain(p, whole, 0.5, 0.42)

    def _paint_patches(self, p: QPainter, part: int) -> None:
        """Broad, soft changes of tone in the grass, never an edge."""
        rng = random.Random(25 + part)
        p.setPen(Qt.PenStyle.NoPen)
        for _ in range(18):
            x, y = rng.uniform(-400, 1450), rng.uniform(20, 360)
            span = rng.uniform(34, 90) * self._unit(x, y)
            tone = rng.choice((theme.GRASS_DARK, theme.GRASS_DARK, theme.GRASS_LIGHT, theme.SAND))
            at = self.project(x, y)
            patch = QRadialGradient(QPointF(0, 0), 1.0)
            patch.setColorAt(0.0, theme.colour(tone, rng.randint(40, 90)))
            patch.setColorAt(1.0, theme.colour(tone, 0))
            p.save()
            p.translate(at)
            p.scale(span, span * 0.5)
            p.setBrush(QBrush(patch))
            p.drawEllipse(QPointF(0, 0), 1.0, 1.0)
            p.restore()

    def _paint_landside(self, p: QPainter) -> None:
        """The town's ground: paved blocks between its streets."""
        p.setPen(Qt.PenStyle.NoPen)
        rng = random.Random(4)
        for row in range(13):
            y = -160.0 - row * 62
            p.setBrush(theme.colour(theme.ROAD))
            p.drawPolygon(self._rect(-1010, y - 6, 2020, y + 56))
            for column in range(-12, 24):
                x = column * 84.0
                tone = theme.VERGE if rng.random() < 0.14 else theme.APRON_JOINT
                p.setBrush(theme.colour(tone))
                p.drawPolygon(self._rect(x - 2, y - 1, x + 74, y + 51))
        for row in range(7):
            y = 372.0 + row * 58
            p.setBrush(theme.colour(theme.ROAD))
            p.drawPolygon(self._rect(-900, y + 47, 1900, y + 54))

    def _paint_roads(self, p: QPainter) -> None:
        """The terminal boulevard, the city avenue and the road round the runway."""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.ROAD))
        for y, half in ((BOULEVARD_Y, 5.5), (AVENUE_Y, 8.0), (PERIMETER_Y, 3.6)):
            p.drawPolygon(self._rect(-1100, y - half, 2100, y + half))
        for x in (-60.0, 318.0, 830.0, 1150.0):  # links between them
            p.drawPolygon(self._rect(x - 4, -160, x + 4, BOULEVARD_Y))
        p.drawPolygon(self._rect(52, 4, 806, 14))  # the kerb where people are dropped off
        p.drawPolygon(self._rect(52, BOULEVARD_Y, 62, 10))
        p.drawPolygon(self._rect(796, BOULEVARD_Y, 806, 10))
        paint = QPen(theme.colour(theme.MARKING, 130), max(0.6, 0.35 * self._unit(500, 0)))
        paint.setDashPattern([7.0, 7.0])
        p.setPen(paint)
        for y in (BOULEVARD_Y - 2.7, BOULEVARD_Y + 2.7, AVENUE_Y - 4, AVENUE_Y + 4, PERIMETER_Y):
            p.drawLine(self.project(-1100, y), self.project(2100, y))
        p.setPen(QPen(theme.colour(theme.VERGE), max(1.0, 1.0 * self._unit(500, 0))))
        for y in (BOULEVARD_Y, AVENUE_Y):  # planted strip between the two directions
            p.drawLine(self.project(-1100, y), self.project(2100, y))

    def _paint_car_park(self, p: QPainter, letter: str) -> None:
        """The car park behind a terminal, mostly full."""
        rng = random.Random(ord(letter))
        y0, y1 = CAR_PARK
        for x0, x1 in (TERMINALS[letter],):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.colour(theme.TARMAC))
            p.drawPolygon(self._rect(x0, y0, x1, y1))
            rows: dict[str, list[QLineF]] = {}
            bays: list[QLineF] = []
            for y in (y0 + 4, y0 + 13, y0 + 22, y0 + 31, y1 - 3):
                x = x0 + 5.0
                while x < x1 - 4:
                    bays.append(
                        QLineF(self.project(x - 1.6, y - 2.4), self.project(x - 1.6, y + 2.4))
                    )
                    if rng.random() < 0.78:
                        car = QLineF(self.project(x, y - 1.7), self.project(x, y + 1.7))
                        rows.setdefault(rng.choice(theme.CARS), []).append(car)
                    x += 3.2
            unit = self._unit((x0 + x1) / 2, (y0 + y1) / 2)
            if unit > 1.2:
                p.setPen(QPen(theme.colour(theme.MARKING, 90), 0.2 * unit))
                p.drawLines(bays)
            for hex_code, cars in rows.items():
                pen = QPen(theme.colour(theme.SHADOW, 90), 1.9 * unit)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                p.setPen(pen)
                p.drawLines([line.translated(0.35 * unit, 0.25 * unit) for line in cars])
                pen = QPen(theme.colour(hex_code), 1.6 * unit)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                p.setPen(pen)
                p.drawLines([line.translated(0, -0.8 * unit) for line in cars])

    # ------------------------------------------------------------------ buildings

    def _seen_side(self, x0: float, x1: float, y0: float, y1: float, h: float) -> QPolygonF | None:
        """The end wall of a block that faces the camera, if either does. O(1)."""
        for x, turn in ((x0, 1.0), (x1, -1.0)):
            quad = QPolygonF(
                [self.project(x, y0), self.project(x, y1), self.project(x, y1, h),
                 self.project(x, y0, h)]
            )  # fmt: skip
            a, b, c = quad.at(0), quad.at(1), quad.at(2)
            area = (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x())
            if area * turn < -0.5:
                return quad
        return None

    def _paint_buildings(self, p: QPainter, group: list[Building]) -> None:
        """Blocks of the town: a shadow, an end wall, a front with its floors, a roof."""
        for b in group:
            unit = self._unit(b.x0, b.y1)
            h = b.height
            p.setPen(Qt.PenStyle.NoPen)
            reach = min(26.0, h * 0.55)
            p.setBrush(theme.colour(theme.SHADOW, 70))
            p.drawPolygon(
                self._tf.map(
                    QPolygonF(
                        [QPointF(b.x1, b.y0), QPointF(b.x1 + reach, b.y0 + reach * 0.45),
                         QPointF(b.x1 + reach, b.y1 + reach * 0.45),
                         QPointF(b.x0 + reach, b.y1 + reach * 0.45), QPointF(b.x0, b.y1),
                         QPointF(b.x1, b.y1)]
                    )
                )
            )  # fmt: skip
            side = self._seen_side(b.x0, b.x1, b.y0, b.y1, h)
            if side is not None:
                p.setBrush(_mix(b.front, theme.SHADOW, 0.42))
                p.drawPolygon(side)
            low_l, low_r = self.project(b.x0, b.y1), self.project(b.x1, b.y1)
            top_l, top_r = self.project(b.x0, b.y1, h), self.project(b.x1, b.y1, h)
            p.setBrush(_mix(b.front, theme.SHADOW, 0.20))
            p.drawPolygon(QPolygonF([low_l, low_r, top_r, top_l]))
            floors = max(1, int(h // 3.6))
            if unit > 0.9:
                p.setPen(QPen(theme.colour(theme.CURTAIN, 150), 1.5 * unit))
                bands = []
                for k in range(floors):
                    z = (k + 0.55) * h / floors
                    bands.append(
                        QLineF(self.project(b.x0 + 1, b.y1, z), self.project(b.x1 - 1, b.y1, z))
                    )
                p.drawLines(bands)
                p.setPen(Qt.PenStyle.NoPen)
            roof = QPolygonF(
                [top_l, top_r, self.project(b.x1, b.y0, h), self.project(b.x0, b.y0, h)]
            )
            p.setBrush(_mix(b.front, theme.ON_FILL, 0.10))
            p.drawPolygon(roof)
            if h <= SHED:  # a warehouse: a ribbed metal roof with strips of skylight
                self._shed_roof(p, b, unit)
            elif unit > 0.7:  # a lift house, off centre
                x = b.x0 + (b.x1 - b.x0) * (0.25 + 0.4 * (b.seed % 7) / 7)
                y = (b.y0 + b.y1) / 2
                self._box(
                    p, [(x, y - 2), (x + 5, y - 2), (x + 5, y + 2), (x, y + 2)], h, h + 2.4,
                    theme.HVAC, theme.TOWER_SHADE,
                )  # fmt: skip

    def _shed_skylights(self, b: Building) -> list[QPolygonF]:
        """Two rows of panes along the roof of a low, wide building. O(width)."""
        h, deep = b.height, (b.y1 - b.y0) * 0.16
        count = max(3, int((b.x1 - b.x0) // 4))
        wide = (b.x1 - b.x0) / count * 0.6
        middle = b.y0 + (b.y1 - b.y0) * 0.5
        return [
            QPolygonF(
                [self.project(x, y, h), self.project(x + wide, y, h),
                 self.project(x + wide, y + deep, h), self.project(x, y + deep, h)]
            )
            for x in (b.x0 + (b.x1 - b.x0) * (k + 0.2) / count for k in range(1, count - 1, 3))
            for y in (middle - deep * 1.7, middle + deep * 0.7)
        ]  # fmt: skip

    def _shed_roof(self, p: QPainter, b: Building, unit: float) -> None:
        """Ribs, skylights and a door for a low, wide building. O(width)."""
        h = b.height
        count = max(3, int((b.x1 - b.x0) // 4))
        ribs = []
        for k in range(1, count):
            x = b.x0 + (b.x1 - b.x0) * k / count
            ribs.append(QLineF(self.project(x, b.y0, h), self.project(x, b.y1, h)))
        p.setPen(QPen(_mix(b.front, theme.SHADOW, 0.16), max(0.6, 0.22 * unit)))
        p.drawLines(ribs)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.GLASS_SHINE, 170))
        for pane in self._shed_skylights(b):
            p.drawPolygon(pane)
        self._box(
            p, [(b.x0 + 4, b.y0 + 3), (b.x0 + 9, b.y0 + 3), (b.x0 + 9, b.y0 + 7),
                (b.x0 + 4, b.y0 + 7)], h, h + 1.6, theme.HVAC, theme.TOWER_SHADE,
        )  # fmt: skip

    def _light_windows(self, p: QPainter, group: list[Building]) -> None:
        """Rooms with somebody in, and a red light on anything tall."""
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setPen(Qt.PenStyle.NoPen)
        for b in group:
            rng = random.Random(b.seed)
            unit = self._unit(b.x0, b.y1)
            floors = max(1, int(b.height // 3.6))
            columns = max(2, int((b.x1 - b.x0) // 3.4))
            size = (1.7 * unit, 1.5 * unit)
            awake = rng.uniform(0.22, 0.6)
            left, right = self.project(b.x0 + 1.4, b.y1), self.project(b.x1 - 1.4, b.y1)
            rise = LIFT * unit * b.height / floors
            warm: list[QRectF] = []
            cool: list[QRectF] = []
            for k in range(floors):
                for c in range(columns):
                    if rng.random() > awake:
                        continue
                    f = (c + 0.5) / columns
                    x = left.x() + (right.x() - left.x()) * f - size[0] / 2
                    y = left.y() + (right.y() - left.y()) * f - (k + 0.55) * rise - size[1] / 2
                    (cool if rng.random() < 0.22 else warm).append(QRectF(x, y, *size))
            p.setBrush(theme.colour(theme.WARM_ROOM, 170))
            p.drawRects(warm)
            p.setBrush(theme.colour(theme.NEON, 130))
            p.drawRects(cool)
            if b.height <= SHED and b.seed % 5 < 3:  # a night shift: light through the roof
                p.setBrush(theme.colour(theme.NEON if b.seed % 2 else theme.WARM_ROOM, 105))
                for pane in self._shed_skylights(b):
                    p.drawPolygon(pane)
            if b.height > 34:
                self._stamp(p, self.project((b.x0 + b.x1) / 2, b.y0 + 3, b.height + 3), unit,
                            theme.TAIL_LIGHT)  # fmt: skip

    def _vault(
        self,
        p: QPainter,
        box: tuple[float, float, float, float],
        wall: float,
        rise: float,
        over: float,
        lit: str,
        shaded: str,
    ) -> list[QPolygonF]:
        """A curved roof over ``box``, shaded by how each strip faces the sky. O(strips)."""
        x0, x1, y0, y1 = box
        strips: list[QPolygonF] = []
        count = 14
        reach = y1 + over - y0

        def height(t: float) -> float:
            return wall + rise * math.sin(math.pi * (0.06 + 0.88 * t)) - rise * 0.18

        for k in range(count):
            t0, t1 = k / count, (k + 1) / count
            strip = QPolygonF(
                [self.project(x0 - 1.5, y0 + reach * t0, height(t0)),
                 self.project(x1 + 1.5, y0 + reach * t0, height(t0)),
                 self.project(x1 + 1.5, y0 + reach * t1, height(t1)),
                 self.project(x0 - 1.5, y0 + reach * t1, height(t1))]
            )  # fmt: skip
            slope = math.cos(
                math.pi * (0.06 + 0.88 * (t0 + t1) / 2)
            )  # up at the back, down in front
            tone = _mix(lit, shaded, min(1.0, max(0.0, 0.42 - 0.55 * slope)))
            p.setPen(QPen(tone, 0.8))
            p.setBrush(tone)
            p.drawPolygon(strip)
            strips.append(strip)
        return strips

    def _paint_terminal(self, p: QPainter, letter: str) -> None:
        """One terminal: glass hall, columns, end walls, and a vaulted roof with skylights."""
        x0, x1 = TERMINALS[letter]
        y0, y1 = TERMINAL_BACK, TERMINAL_FRONT
        h = WALL_H
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, 60))
        p.drawPolygon(self._rect(x0 + 4, y1 - 2, x1 + 9, y1 + 7))
        for x in (x0, x1):  # end walls follow the curve of the roof
            curve = [self.project(x, y0)]
            for k in range(11):
                t = k / 10
                z = h + VAULT * math.sin(math.pi * (0.06 + 0.88 * t)) - VAULT * 0.18
                curve.append(self.project(x, y0 + (y1 - y0) * t, z))
            curve.append(self.project(x, y1))
            wall = QLinearGradient(curve[0], curve[-1])
            wall.setColorAt(0.0, theme.colour(theme.WALL))
            wall.setColorAt(1.0, theme.colour(theme.CURTAIN))
            p.setBrush(QBrush(wall))
            p.drawPolygon(QPolygonF(curve))
        front = QPolygonF(
            [self.project(x0, y1), self.project(x1, y1), self.project(x1, y1, h),
             self.project(x0, y1, h)]
        )  # fmt: skip
        box = front.boundingRect()
        glass = QLinearGradient(box.topLeft(), box.bottomLeft())
        glass.setColorAt(0.0, theme.colour(theme.CURTAIN))
        glass.setColorAt(0.55, theme.colour(theme.GLASS_SHINE))
        glass.setColorAt(1.0, theme.colour(theme.CURTAIN))
        p.setBrush(QBrush(glass))
        p.drawPolygon(front)
        unit = self._unit((x0 + x1) / 2, y1)
        rng = random.Random(ord(letter))
        panes = []
        x = x0 + 2.0
        while x < x1 - 2:  # some panes catch the sky
            if rng.random() < 0.3:
                panes.append((x, rng.choice((0.1, 0.52)), rng.randint(20, 70)))
            x += 3.0
        for x, low, shine in panes:
            p.setBrush(theme.colour(theme.ON_FILL, shine))
            p.drawPolygon(
                QPolygonF(
                    [self.project(x, y1, h * low), self.project(x + 2.6, y1, h * low),
                     self.project(x + 2.6, y1, h * (low + 0.38)),
                     self.project(x, y1, h * (low + 0.38))]
                )
            )  # fmt: skip
        p.setPen(QPen(theme.colour(theme.WALL), max(0.7, 0.5 * unit)))
        p.drawLine(self.project(x0, y1, h * 0.5), self.project(x1, y1, h * 0.5))
        p.setPen(QPen(theme.colour(theme.WALL, 190), max(0.4, 0.16 * unit)))
        x = x0
        mullions = []
        while x <= x1:
            mullions.append(QLineF(self.project(x, y1), self.project(x, y1, h)))
            x += 3.0
        p.drawLines(mullions)
        self._vault(p, (x0, x1, y0, y1), h, VAULT, OVERHANG, theme.ROOF_LIT, theme.TERMINAL)
        p.setPen(QPen(theme.colour(theme.TERMINAL, 120), max(0.4, 0.18 * unit)))
        ribs = (x1 - x0) / max(1, round((x1 - x0) / 13))
        x = x0
        while x <= x1 + 0.1:  # the seams between roof panels, following the curve
            p.drawPolyline(QPolygonF([self._roof(x, k / 10) for k in range(11)]))
            x += ribs
        for x, x_end in self._skylights(letter):
            p.setPen(QPen(theme.colour(theme.ROOF_EDGE), 0.6))
            p.setBrush(theme.colour(theme.CURTAIN))
            p.drawPolygon(self._skylight(x, x_end))
        p.setPen(QPen(theme.colour(theme.MARKING), max(0.9, 0.5 * unit)))
        p.drawLine(self._roof(x0 - 1.5, 1.0), self._roof(x1 + 1.5, 1.0))
        p.setPen(QPen(theme.colour(theme.WALL), max(0.8, 0.45 * unit)))
        columns = []
        x = x0 + 6
        while x < x1:  # columns holding up the overhang
            columns.append(QLineF(self.project(x, y1 + 3.6), self.project(x, y1 + 3.6, h - 0.6)))
            x += 15
        p.drawLines(columns)
        self._roof_name(p, letter)

    def _roof(self, x: float, t: float) -> QPointF:
        """A point on a terminal roof, ``t`` of the way from its back to its front edge. O(1)."""
        y = TERMINAL_BACK + (TERMINAL_FRONT + OVERHANG - TERMINAL_BACK) * t
        z = WALL_H + VAULT * math.sin(math.pi * (0.06 + 0.88 * t)) - VAULT * 0.18
        return self.project(x, y, z)

    def _skylights(self, letter: str) -> list[tuple[float, float]]:
        x0, x1 = TERMINALS[letter]
        middle = (x0 + x1) / 2
        keep = 46.0  # clear of the name in the middle
        spans = []
        x = x0 + 10
        while x + 16 < x1 - 6:
            if x + 16 < middle - keep or x > middle + keep:
                spans.append((x, x + 16))
            x += 22
        return spans

    def _skylight(self, x: float, x_end: float) -> QPolygonF:
        return QPolygonF(
            [self._roof(x, 0.40), self._roof(x_end, 0.40), self._roof(x_end, 0.58),
             self._roof(x, 0.58)]
        )  # fmt: skip

    def _roof_name(
        self, p: QPainter, letter: str, hex_code: str = theme.INK, alpha: int = 235
    ) -> None:
        """The terminal's name, painted along its roof. O(1)."""
        x0, x1 = TERMINALS[letter]
        middle = (x0 + x1) / 2
        start, end = self._roof(middle - 40, 0.55), self._roof(middle + 40, 0.55)
        label = QFont()
        label.setPointSizeF(max(6.5, 3.4 * self._unit(middle, 50)))
        label.setBold(True)
        p.save()
        p.translate((start + end) / 2)
        p.rotate(math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x())))
        p.setFont(label)
        p.setPen(theme.colour(hex_code, alpha))
        size = p.fontMetrics()
        p.drawText(
            QRectF(-400, -size.height(), 800, 2 * size.height()),
            Qt.AlignmentFlag.AlignCenter,
            LABELS[letter],
        )
        p.restore()

    def _light_signs(self, p: QPainter) -> None:
        """Signs lit from inside, and the terminals' names in light along their roofs."""
        self._paint_signs(p)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for letter in TERMINALS:
            self._roof_name(p, letter, theme.NEON, 150)

    def _light_terminal(self, p: QPainter, letter: str) -> None:
        """Halls full of light behind the glass, glowing skylights, a line of light on the roof."""
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        rng = random.Random(ord(letter) + 5)
        h, y1 = WALL_H, TERMINAL_FRONT
        for x0, x1 in (TERMINALS[letter],):
            unit = self._unit((x0 + x1) / 2, y1)
            p.setPen(Qt.PenStyle.NoPen)
            for low, high in ((0.03, 0.46), (0.54, 0.97)):
                front = QPolygonF(
                    [self.project(x0, y1, h * low), self.project(x1, y1, h * low),
                     self.project(x1, y1, h * high), self.project(x0, y1, h * high)]
                )  # fmt: skip
                p.setBrush(theme.colour(theme.WARM_ROOM, 74))
                p.drawPolygon(front)
                x = x0 + 0.3
                while x < x1 - 2.6:  # brighter and dimmer rooms behind each pane
                    power = rng.random()
                    if power > 0.22:
                        p.setBrush(theme.colour(theme.WARM_ROOM, int(20 + 120 * power**2)))
                        p.drawPolygon(
                            QPolygonF(
                                [self.project(x, y1, h * low), self.project(x + 2.5, y1, h * low),
                                 self.project(x + 2.5, y1, h * high), self.project(x, y1, h * high)]
                            )
                        )  # fmt: skip
                    x += 3.0
            for x, x_end in self._skylights(letter):
                p.setBrush(theme.colour(theme.WARM_ROOM, 120))
                p.drawPolygon(self._skylight(x, x_end))
            edge = (self._roof(x0 - 1.5, 1.0), self._roof(x1 + 1.5, 1.0))
            for width, alpha in ((5.0, 34), (2.4, 70), (0.7, 230)):  # the light line, and its glow
                pen = QPen(theme.colour(theme.NEON, alpha), max(0.8, width * unit))
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(*edge)

    def _light_outbuildings(self, p: QPainter) -> None:
        """The tower's cab, open hangar doors, and light hanging in the air under the masts."""
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        x, y = TOWER_AT
        p.setPen(Qt.PenStyle.NoPen)
        cab = QPolygonF(
            [self.project(x - 6.5, y + 6.5, TOWER_HEIGHT - 7.8),
             self.project(x + 6.5, y + 6.5, TOWER_HEIGHT - 7.8),
             self.project(x + 6.5, y + 6.5, TOWER_HEIGHT - 2.2),
             self.project(x - 6.5, y + 6.5, TOWER_HEIGHT - 2.2)]
        )  # fmt: skip
        p.setBrush(theme.colour(theme.NEON, 120))
        p.drawPolygon(cab)
        for lo, _hi, y0, y_end in HANGARS:  # open hangar doors on the apron side
            door = QPolygonF(
                [self.project(lo, y0 + 5, 0.4), self.project(lo, y_end - 5, 0.4),
                 self.project(lo, y_end - 5, 9), self.project(lo, y0 + 5, 9)]
            )  # fmt: skip
            p.setBrush(theme.colour(theme.WARM_ROOM, 190))
            p.drawPolygon(door)
        p.setPen(Qt.PenStyle.NoPen)
        for x in MASTS:  # a faint cone of light in the air under each mast
            head = self.project(x, MAST_Y, MAST_H)
            unit = self._unit(x, MAST_Y)
            foot = self.project(x, MAST_Y + POOL_AT)
            cone = QPolygonF(
                [
                    head,
                    QPointF(foot.x() + 30 * unit, foot.y()),
                    QPointF(foot.x() - 30 * unit, foot.y()),
                ]
            )
            air = QLinearGradient(head, QPointF(head.x(), foot.y()))
            air.setColorAt(0.0, theme.colour(theme.FLOOD_LIGHT, 58))
            air.setColorAt(0.5, theme.colour(theme.FLOOD_LIGHT, 14))
            air.setColorAt(1.0, theme.colour(theme.FLOOD_LIGHT, 0))
            p.setBrush(QBrush(air))
            p.drawPolygon(cone)

    def _paint_tower(self, p: QPainter) -> None:
        """The control tower between terminals A and B: a tapered shaft, a glass cab, a mast."""
        x, y = TOWER_AT
        top = TOWER_HEIGHT

        def square(half: float) -> list[Point]:
            return [(x - half, y - half), (x + half, y - half), (x + half, y + half),
                    (x - half, y + half)]  # fmt: skip

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, 70))
        p.drawPolygon(self._rect(x - 2, y + 2, x + 22, y + 11))
        for k in range(7):
            half = 4.6 - 0.22 * k
            self._box(p, square(half), k * (top - 9) / 7, (k + 1) * (top - 9) / 7, theme.TOWER,
                      theme.TOWER_SHADE)  # fmt: skip
        self._box(p, square(5.4), top - 9, top - 8, theme.TOWER, theme.TOWER_SHADE)
        self._box(p, square(6.6), top - 8, top - 2, theme.TOWER_GLASS, theme.GLASS_SHINE)
        self._box(p, square(7.4), top - 2, top - 0.6, theme.TOWER, theme.TOWER_SHADE)
        self._box(p, square(3.4), top - 0.6, top + 1.4, theme.TOWER, theme.TOWER_SHADE)
        p.setPen(QPen(theme.colour(theme.TOWER_SHADE), max(0.8, 0.35 * self._unit(x, y))))
        p.drawLine(self.project(x, y, top), self.project(x, y, top + 8))

    def _paint_outbuildings(self, p: QPainter) -> None:
        """Hangars, the fuel farm, floodlight masts and the localiser at the end of the runway."""
        for lo, hi, y0, y1 in HANGARS:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.colour(theme.APRON))
            p.drawPolygon(self._rect(lo - 26, y0, lo, y1))
            wall = QPolygonF(
                [self.project(lo, y0), self.project(lo, y1), self.project(lo, y1, 10),
                 self.project(lo, y0, 10)]
            )  # fmt: skip
            p.setBrush(theme.colour(theme.WALL))
            p.drawPolygon(wall)
            p.setBrush(_mix(theme.HANGAR, theme.SHADOW, 0.25))
            p.drawPolygon(
                QPolygonF(
                    [self.project(lo, y1), self.project(hi, y1), self.project(hi, y1, 10),
                     self.project(lo, y1, 10)]
                )
            )  # fmt: skip
            self._vault(p, (lo, hi, y0, y1), 10.0, 7.0, 0.0, theme.ROOF_LIT, theme.HANGAR)
        for x, y, r in TANKS:
            self._tank(p, x, y, r, 9.0)
        for x in MASTS:
            foot, head = self.project(x, MAST_Y), self.project(x, MAST_Y, MAST_H)
            unit = self._unit(x, MAST_Y)
            p.setPen(QPen(theme.colour(theme.TOWER_SHADE), max(0.8, 0.45 * unit)))
            p.drawLine(foot, head)
            p.setPen(QPen(theme.colour(theme.MARKING), max(1.0, 0.8 * unit)))
            p.drawLine(
                QPointF(head.x() - 2.2 * unit, head.y()), QPointF(head.x() + 2.2 * unit, head.y())
            )
        unit = self._unit(0, RUNWAY_Y)
        for k in range(9):  # the localiser's row of aerials
            hue = theme.MARKING if k % 2 else theme.VEST
            p.setPen(QPen(theme.colour(hue), max(0.7, 0.3 * unit)))
            y = RUNWAY_Y - 12 + k * 3
            p.drawLine(self.project(-24, y), self.project(-24, y, 3.4))

    def _tank(self, p: QPainter, x: float, y: float, r: float, h: float) -> None:
        """A round fuel tank. O(1)."""
        turn = [2 * math.pi * k / 28 for k in range(28)]
        low = self._flat([(x + r * math.cos(a), y + r * math.sin(a)) for a in turn])
        top = QPolygonF(low)
        top.translate(0.0, -h * LIFT * self._unit(x, y))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour(theme.SHADOW, 70))
        p.drawPolygon(
            self._flat([(x + 4 + r * math.cos(a), y + 2 + r * math.sin(a)) for a in turn])
        )
        box = low.boundingRect()
        side = QLinearGradient(box.left(), 0, box.right(), 0)
        for at, shade in ((0.0, 0.30), (0.35, 0.0), (1.0, 0.5)):
            side.setColorAt(at, _mix(theme.TANK, theme.SHADOW, shade))
        p.setBrush(QBrush(side))
        p.drawPolygon(low)
        p.drawRect(QRectF(QPointF(box.left(), top.boundingRect().center().y()),
                          QPointF(box.right(), box.center().y())))  # fmt: skip
        p.setBrush(theme.colour(theme.TANK))
        p.setPen(QPen(theme.colour(theme.ROOF_EDGE), 0.6))
        p.drawPolygon(top)

    def _paint_trees(self, p: QPainter, group: list[tuple[float, float, float]]) -> None:
        """Trees as a few overlapping clumps, sunlit on one side, with a shadow on the ground."""
        p.setPen(Qt.PenStyle.NoPen)
        for x, y, crown in group:
            unit = self._unit(x, y)
            r = crown * unit
            base, top = self.project(x, y), self.project(x, y, crown * 1.5)
            p.setBrush(theme.colour(theme.SHADOW, 60))
            p.drawEllipse(QPointF(base.x() + r * 0.7, base.y() + r * 0.1), r * 1.1, r * 0.45)
            if r < 3.2:  # far away: two dabs are enough
                p.setBrush(theme.colour(theme.TREE))
                p.drawEllipse(top, r, r * 0.95)
                p.setBrush(theme.colour(theme.TREE_LIT))
                p.drawEllipse(QPointF(top.x() - r * 0.25, top.y() - r * 0.3), r * 0.6, r * 0.5)
                continue
            rng = random.Random(int(x * 31 + y * 17))
            p.setPen(QPen(theme.colour(theme.RUBBER), max(0.8, r * 0.16)))
            p.drawLine(base, top)
            p.setPen(Qt.PenStyle.NoPen)
            for k in range(9):
                angle = k * 2.4 + rng.random()
                far = 0.55 * r if k else 0.0
                at = QPointF(
                    top.x() + math.cos(angle) * far, top.y() + math.sin(angle) * far * 0.75
                )
                size = r * rng.uniform(0.42, 0.62)
                light = min(
                    1.0, max(0.0, 0.5 - (at.x() - top.x() + (at.y() - top.y()) * 1.4) / r / 2)
                )
                p.setBrush(_mix(theme.TREE, theme.TREE_LIT, light))
                p.drawEllipse(at, size, size * 0.85)
                p.setBrush(theme.colour(theme.GRASS_LIGHT, int(110 * light)))
                p.drawEllipse(
                    QPointF(at.x() - size * 0.25, at.y() - size * 0.3), size * 0.5, size * 0.4
                )

    # ---------------------------------------------------------------------- lamps

    def _stamp(
        self, p: QPainter, at: QPointF, size: float, hex_code: str, alpha: int = 255,
        spread: float = 4.6,
    ) -> None:  # fmt: skip
        """One light: a bright heart in a soft halo, ``size`` pixels across. O(1)."""
        core = max(1.1, min(size * 1.5, 9.0))
        radius = max(4, round(2 * min(size * spread, 60.0)))
        radius = round(radius, -1) if radius > 60 else radius // 2 * 2  # few sizes, many stamps
        lamp = _halo(hex_code, radius, round(2 * core), max(0, min(255, alpha // 16 * 16 + 15)))
        half = lamp.width() / 2
        p.drawPixmap(QPointF(at.x() - half, at.y() - half), lamp)

    def _light_lamps(self, p: QPainter, group: list[Lamp]) -> None:
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for x, y, z, hex_code, size in group:
            self._stamp(p, self.project(x, y, z), self._unit(x, y) * size, hex_code)

    def _light_reflections(self, p: QPainter, group: list[Lamp]) -> None:
        """What a wet surface does with every lamp: a long streak of it, towards the camera."""
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setPen(Qt.PenStyle.NoPen)
        for x, y, z, hex_code, size in group:
            if not (76 < y < 268 and 30 < x < 1000):  # only the paving shines
                continue
            if z > 20:  # the masts are three lamps each, but one broad reflection
                if x in MASTS:
                    self._sheen(p, x, y + 8, hex_code)
                continue
            unit = self._unit(x, y)
            at = self.project(x, y)
            long = unit * (9.0 + z * 1.3)
            wide = max(1.0, unit * size * 0.9)
            streak = QLinearGradient(at, QPointF(at.x(), at.y() + long))
            streak.setColorAt(0.0, theme.colour(hex_code, 120))
            streak.setColorAt(0.3, theme.colour(hex_code, 46))
            streak.setColorAt(1.0, theme.colour(hex_code, 0))
            p.setBrush(QBrush(streak))
            p.drawRoundedRect(QRectF(at.x() - wide / 2, at.y(), wide, long), wide / 2, wide / 2)

    def _sheen(self, p: QPainter, x: float, y: float, hex_code: str) -> None:
        """The broad shine of a floodlight on a wet apron. O(1)."""
        unit = self._unit(x, y)
        at = self.project(x, y)
        p.save()
        p.translate(at.x(), at.y() + 14 * unit)
        p.scale(4.5 * unit, 17 * unit)
        shine = QRadialGradient(QPointF(0, 0), 1.0)
        for stop, alpha in ((0.0, 110), (0.4, 52), (1.0, 0)):
            shine.setColorAt(stop, theme.colour(hex_code, alpha))
        p.setBrush(QBrush(shine))
        p.drawEllipse(QPointF(0, 0), 1.0, 1.0)
        p.restore()

    def _lamps(self) -> list[Lamp]:
        """Every fixed light as (x, y, height, colour, size). O(lights)."""
        x: float
        y: float
        out: list[Lamp] = []
        for x in range(int(RUNWAY_WEST) + 4, int(RUNWAY_EAST), 24):  # runway edges
            for side in (-1.0, 1.0):
                out.append((x, RUNWAY_Y + side * (RUNWAY_HALF + 0.8), 0.4, theme.EDGE_LIGHT, 0.9))
        for x in range(int(RUNWAY_WEST) + 16, int(RUNWAY_EAST), 12):  # and its centreline
            hue = theme.BAD if x < RUNWAY_WEST + 90 else theme.EDGE_LIGHT
            out.append((x, RUNWAY_Y, 0.0, hue, 0.42))
        for k in range(12):  # touchdown zone
            for side in (-1.0, 1.0):
                for b in range(3):
                    out.append(
                        (RUNWAY_EAST - 24 - k * 13, RUNWAY_Y + side * (4.5 + b * 1.6), 0.0,
                         theme.EDGE_LIGHT, 0.36)
                    )  # fmt: skip
        for k in range(9):  # green threshold at the landing end, red at the far end
            lane = RUNWAY_Y - RUNWAY_HALF + 1.5 + k * (2 * RUNWAY_HALF - 3) / 8
            out += [(RUNWAY_EAST + 0.8, lane, 0.2, theme.NAV_GREEN, 0.95),
                    (RUNWAY_WEST - 0.8, lane, 0.2, theme.BAD, 0.95)]  # fmt: skip
        for x in range(988, 1160, 8):  # approach lighting, with crossbars
            for d in (-1.4, 0.0, 1.4):
                out.append((x, RUNWAY_Y + d, 0.6, theme.EDGE_LIGHT, 0.7))
        for bar, wide in ((1012, 9), (1060, 12), (1108, 15)):
            for d in range(-wide, wide + 1, 3):
                out.append((bar, RUNWAY_Y + d, 0.6, theme.EDGE_LIGHT, 0.8))
        for k, hue in enumerate((theme.EDGE_LIGHT, theme.EDGE_LIGHT, theme.BAD, theme.BAD)):
            out.append((RUNWAY_EAST - 66, RUNWAY_Y + RUNWAY_HALF + 5 + k * 2.6, 0.8, hue, 1.2))
        for path in self._taxi_paths():  # green centreline lights every 11 units
            total = sum(math.dist(a, b) for a, b in zip(path, path[1:], strict=False))
            for k in range(int(total // 11) + 1):
                (x, y), _ = along(path, k * 11 / max(total, 1.0))
                out.append((x, y, 0.0, theme.GOOD, 0.5))
        for x in range(60, 980, 22):  # blue edge lights, clear of the junctions
            if min(abs(x - EXIT_X), abs(x - HOLD_X)) > 16:
                out.append((x, INBOUND_Y + 9.5, 0.4, theme.TAXI_EDGE, 0.7))
        for x in (EXIT_X, HOLD_X):  # stop bars
            out += [(x - 6 + k * 3, RUNWAY_Y - 18, 0.2, theme.BAD, 0.8) for k in range(5)]
        for x in MASTS:
            for d in (-1.8, 0.0, 1.8):
                out.append((x + d, MAST_Y, MAST_H, theme.FLOOD_LIGHT, 0.75))
        out += [(x, y, 5.5, theme.STREET, 0.95) for x, y in _street_lamps()]
        for x, y, r in TANKS:
            out.append((x, y, 10.0, theme.BAD, 0.7 + r * 0.01))
        return out

    # ------------------------------------------------------ the airfield's surfaces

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
        p.restore()
        self._grain(p, self._rect(44, 80, 992, INBOUND_Y + 9), 0.28, 0.6)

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
        p.restore()
        self._grain(p, self._rect(w0, y - half, w1, y + half), 0.22, 0.8)
        p.save()
        p.setTransform(self._tf)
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

    def _paint_signs(self, p: QPainter) -> None:
        """A red mandatory sign at the holding point and a yellow-on-black one at the exit."""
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
            font = QFont()  # as tall as the sign, so it can be read from close by
            font.setPixelSize(max(1, int(1.9 * self._unit(x, y))))
            font.setBold(True)
            p.setFont(font)
            p.setPen(theme.colour(ink))
            if font.pixelSize() > 4:
                p.drawText(face.boundingRect(), Qt.AlignmentFlag.AlignCenter, text)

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
        p.setBrush(self._tone(side_hex or theme.VEHICLE_SHADE, cx, cy))
        for _, quad in sorted(sides, key=lambda side: side[0]):
            p.drawPolygon(quad)
        p.setBrush(self._tone(hex_code, cx, cy))
        p.drawPolygon(high)


@lru_cache(maxsize=1)
def _pools() -> list[Pool]:
    """Every pool of light on the ground: (x, y, half width, half depth, colour, power). O(n)."""
    out: list[Pool] = [(x, MAST_Y + POOL_AT, *POOL, theme.FLOOD_LIGHT, 0.62) for x in MASTS]
    for x0, x1 in TERMINALS.values():  # light spilling out of the glass
        for k in range(int((x1 - x0) // 22) + 1):
            out.append((x0 + 11 + k * 22, TERMINAL_FRONT + 7, 24, 16, theme.WARM_ROOM, 0.30))
        for k in range(int((x1 - x0) // 30) + 1):
            out.append((x0 + 15 + k * 30, TERMINAL_BACK - 10, 26, 14, theme.WARM_ROOM, 0.24))
    for x in range(int(RUNWAY_WEST) + 4, int(RUNWAY_EAST), 24):
        for side in (-1.0, 1.0):
            out.append((x, RUNWAY_Y + side * RUNWAY_HALF, 13, 12, theme.EDGE_LIGHT, 0.34))
    out += [(x, y, 15, 13, theme.STREET, 0.50) for x, y in _street_lamps()]
    for b in town():
        if b.height <= SHED and b.seed % 5 < 4:  # the yard in front of its doors
            hue = theme.STREET if b.seed % 3 else theme.FLOOD_LIGHT
            out.append(((b.x0 + b.x1) / 2, b.y1 + 5, (b.x1 - b.x0) * 0.62, 17, hue, 0.42))
    for lo, hi, y0, y1 in HANGARS:
        out.append(((lo + hi) / 2 - 30, (y0 + y1) / 2, 34, 30, theme.WARM_ROOM, 0.45))
    return out


@lru_cache(maxsize=16)
def pool_picture(hex_code: str) -> QPixmap:
    """A soft round glow, to be stretched over the ground. O(1) when cached."""
    picture = QPixmap(96, 96)
    picture.fill(Qt.GlobalColor.transparent)
    p = QPainter(picture)
    glow = QRadialGradient(QPointF(48, 48), 48)
    for at, share in ((0.0, 1.0), (0.3, 0.80), (0.62, 0.34), (0.85, 0.09), (1.0, 0.0)):
        glow.setColorAt(at, theme.colour(hex_code, int(255 * share)))
    p.fillRect(QRectF(0, 0, 96, 96), QBrush(glow))
    p.end()
    return picture


@lru_cache(maxsize=1)
def _street_lamps() -> tuple[tuple[float, float], ...]:
    """Where the street lamps stand. O(lamps)."""
    out = [(float(x), BOULEVARD_Y + side * 6.5) for x in range(-600, 1600, 26) for side in (-1, 1)]
    out += [(float(x), AVENUE_Y + side * 9.0) for x in range(-900, 1900, 34) for side in (-1, 1)]
    out += [(float(x), PERIMETER_Y + 5.0) for x in range(-600, 1600, 44)]
    for x0, x1 in TERMINALS.values():
        for y in (CAR_PARK[0] + 9, CAR_PARK[0] + 27):
            out += [(x0 + 14 + k * 30, y) for k in range(int((x1 - x0) // 30))]
    for row in range(12):  # streets of the town
        out += [(column * 42.0, -164.0 - row * 62) for column in range(-22, 46)]
    for row in range(6):
        out += [(column * 58.0, 422.0 + row * 58) for column in range(-14, 32)]
    return tuple(out)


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


def _mix(a: str, b: str, f: float, alpha: int = 255) -> QColor:
    """The colour a fraction ``f`` of the way from ``a`` to ``b``. O(1)."""
    ca, cb = QColor(a), QColor(b)
    return QColor(
        round(ca.red() + (cb.red() - ca.red()) * f),
        round(ca.green() + (cb.green() - ca.green()) * f),
        round(ca.blue() + (cb.blue() - ca.blue()) * f),
        alpha,
    )
