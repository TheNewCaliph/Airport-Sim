"""One airliner as a solid, lit body: the shape every aircraft on the field is drawn from.

The aircraft is a small mesh built once: a round fuselage lofted through rings
from the nose to the tail cone, swept wings with thickness and dihedral, two
engine barrels, a tailplane and a fin. Drawing it turns the mesh to the
aircraft's attitude, drops the faces that point away from the camera, shades
the rest by how squarely they face the sun, and paints them far to near.

Lengths are plan units in the aircraft's own frame: nose along +x, port wing
towards -y, z up from the belly.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from aom.ui import theme

Array = NDArray[np.float64]

SIDES = 16  # faces round the fuselage
RADIUS = 1.5
AXIS = 1.55  # height of the fuselage centreline above the belly
RINGS = (  # station along the body, share of the full radius, rise of the centreline
    (12.0, 0.10, -0.45), (11.7, 0.34, -0.38), (11.1, 0.60, -0.24), (10.2, 0.83, -0.10),
    (9.0, 0.97, 0.0), (7.6, 1.0, 0.0), (2.0, 1.0, 0.0), (-4.0, 1.0, 0.0), (-6.6, 0.97, 0.05),
    (-8.8, 0.78, 0.28), (-10.8, 0.48, 0.60), (-12.2, 0.16, 0.90),
)  # fmt: skip
LIVERY_FROM = -6.0  # the tail aft of here wears the airline's colour
LIGHT = (-0.38, 0.30, 0.87)  # towards the sun, on the plan
VIEW = (0.10, 0.81, 0.58)  # towards the camera, on the plan
AMBIENT = 0.50

BODY, BELLY, LIVERY, GLASS, METAL, DARK, WING = range(7)
PAINT = {
    BODY: theme.FUSELAGE,
    BELLY: theme.ENGINE,
    GLASS: theme.COCKPIT,
    METAL: theme.ENGINE,
    DARK: theme.INTAKE,
    WING: theme.WING,
}


class _Builder:
    def __init__(self) -> None:
        self.faces: list[list[tuple[float, float, float]]] = []
        self.paint: list[int] = []
        self.bias: list[float] = []

    def add(self, points: list[tuple[float, float, float]], paint: int, bias: float = 0.0) -> None:
        self.faces.append(points if len(points) == 4 else [*points, points[-1]])
        self.paint.append(paint)
        self.bias.append(bias)

    def slab(
        self, top: list[tuple[float, float, float]], thick: float, paint: int, bias: float = 0.0
    ) -> None:
        """A thin plate: its upper face, its underside and the edge between them."""
        low = [(x, y, z - thick) for x, y, z in top]
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(top, [*top[1:], top[0]], strict=True))
        if area < 0:
            top, low = top[::-1], low[::-1]
        self.add(top, paint, bias)
        self.add(low[::-1], paint, bias)
        n = len(top)
        for k in range(n):
            j = (k + 1) % n
            self.add([low[k], low[j], top[j], top[k]], paint, bias)


def _ring(x: float, radius: float, y: float, z: float, k: int, sides: int) -> tuple[
    float, float, float
]:  # fmt: skip
    turn = 2 * math.pi * (k + 0.5) / sides
    return x, y + radius * math.sin(turn), z + radius * math.cos(turn)


def _barrel(b: _Builder, y: float, z: float) -> None:
    """One engine: a cowl in the airline's colour, a metal lip, a dark intake and a tailpipe."""
    sides = 10
    stations = ((3.3, 0.72, METAL), (2.9, 0.84, LIVERY), (0.9, 0.80, LIVERY), (-0.6, 0.50, METAL))
    for (x0, r0, paint), (x1, r1, _) in zip(stations, stations[1:], strict=False):
        for k in range(sides):
            b.add(
                [_ring(x0, r0, y, z, k, sides), _ring(x0, r0, y, z, k + 1, sides),
                 _ring(x1, r1, y, z, k + 1, sides), _ring(x1, r1, y, z, k, sides)], paint,
            )  # fmt: skip
    for x, r, flip in ((3.28, 0.70, False), (-0.6, 0.48, True)):
        rim = [_ring(x, r, y, z, k, sides) for k in range(sides)]
        for k in range(0, sides - 2, 2):
            face = [rim[0], rim[k + 1], rim[k + 2], rim[min(k + 3, sides - 1)]]
            b.add(face if flip else face[::-1], DARK, 0.05)


@lru_cache(maxsize=2)
def mesh(detail: bool) -> tuple[Array, Array, Array]:
    """The faces (n, 4, 3), their paint and their depth bias. Built once. O(faces)."""
    b = _Builder()
    for (x0, s0, u0), (x1, s1, u1) in zip(RINGS, RINGS[1:], strict=False):
        for k in range(SIDES):
            across = abs((k + 1 + SIDES / 2) % SIDES - SIDES / 2)  # 0 on top, SIDES/2 under
            middle = (x0 + x1) / 2
            paint = BODY
            if middle < LIVERY_FROM - 0.6:
                paint = LIVERY
            elif across >= SIDES * 0.36:
                paint = BELLY
            if 9.0 < middle < 11.2 and SIDES * 0.05 < across + 0.6 < SIDES * 0.22:
                paint = GLASS if middle > 9.7 else BODY
            b.add(
                [_ring(x0, RADIUS * s0, 0, AXIS + u0, k, SIDES),
                 _ring(x0, RADIUS * s0, 0, AXIS + u0, k + 1, SIDES),
                 _ring(x1, RADIUS * s1, 0, AXIS + u1, k + 1, SIDES),
                 _ring(x1, RADIUS * s1, 0, AXIS + u1, k, SIDES)], paint,
            )  # fmt: skip
    for side in (-1.0, 1.0):
        # leading edge, trailing edge, span and height at the root, the kink, and the tip
        wing = ((3.6, -2.6, 0.9, 0.75), (1.5, -2.9, 4.0, 0.95), (-1.2, -4.0, 7.6, 1.25),
                (-3.3, -4.7, 10.4, 1.5))  # fmt: skip
        for (l0, t0, y0, z0), (l1, t1, y1, z1) in zip(wing, wing[1:], strict=False):
            b.slab(
                [(l0, side * y0, z0), (l1, side * y1, z1), (t1, side * y1, z1),
                 (t0, side * y0, z0)], 0.26, WING,
            )  # fmt: skip
        tip = [(-3.5, 1.5), (-4.7, 1.5), (-5.3, 3.1), (-4.7, 3.1)]
        for off in (-0.08, 0.08):
            face = [(x, side * 10.4 + off, z) for x, z in tip]
            b.add(face if off < 0 else face[::-1], LIVERY, 0.1)
        b.slab(
            [(-9.0, side * 0.6, 2.35), (-11.1, side * 4.2, 2.6), (-12.1, side * 4.2, 2.6),
             (-11.3, side * 0.6, 2.35)], 0.18, WING,
        )  # fmt: skip
        _barrel(b, side * 4.0, 0.1)
        if detail:  # a row of windows, and the doors
            for k in range(26):
                x = 8.0 - k * 0.56
                lean = math.radians(68)
                y = side * (RADIUS + 0.02) * math.sin(lean)
                z = AXIS + RADIUS * math.cos(lean)
                face = [(x, y, z), (x + 0.24, y, z), (x + 0.24, y * 0.955, z + 0.30),
                        (x, y * 0.955, z + 0.30)]  # fmt: skip
                b.add(face if side < 0 else face[::-1], GLASS, 0.4)
    fin = [(-7.4, 2.9), (-10.9, 7.0), (-12.5, 7.0), (-11.7, 2.4)]
    for off in (-0.14, 0.14):
        face = [(x, off, z) for x, z in fin]
        b.add(face if off < 0 else face[::-1], LIVERY, 0.2)
    b.add([(-10.9, -0.14, 7.0), (-10.9, 0.14, 7.0), (-12.5, 0.14, 7.0), (-12.5, -0.14, 7.0)],
          LIVERY, 0.25)  # fmt: skip
    return np.array(b.faces, dtype=float), np.array(b.paint), np.array(b.bias)


@lru_cache(maxsize=1024)
def _shade(hex_code: str, level: int) -> QColor:
    """A paint colour under ``level`` (0..32) of light. O(1)."""
    base = theme.colour(hex_code)
    k = level / 32
    cool = 1.0 + 0.05 * (1.0 - k)  # shade is a little bluer than sun
    return QColor(
        min(255, int(base.red() * k)),
        min(255, int(base.green() * k)),
        min(255, int(base.blue() * k * cool)),
    )


def draw(
    p: QPainter,
    origin: QPointF,
    ground: tuple[float, float, float, float],
    lift: float,
    attitude: tuple[float, float, float],
    size: float,
    livery: str,
    detail: bool,
) -> None:
    """Paint one aircraft with its belly at ``origin``. O(faces log faces).

    ``ground`` maps plan offsets to pixels as (dx/dx, dx/dy, dy/dx, dy/dy);
    ``lift`` is how many pixels one unit of height is; ``attitude`` is pitch,
    roll and heading in radians.
    """
    faces, paints, bias = mesh(detail)
    pitch, roll, heading = attitude
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    ch, sh = math.cos(heading), math.sin(heading)
    nose_up = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    banked = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    turned = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
    points = faces @ (turned @ banked @ nose_up).T * size
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 1e-9, lengths, 1.0)[:, None]
    view, sun = np.array(VIEW), np.array(LIGHT)
    facing = normals @ view
    seen = np.flatnonzero((facing > 0.0) & (lengths > 1e-9))
    depth = points[seen].mean(axis=1) @ view + bias[seen] * size
    light = AMBIENT + (1.02 - AMBIENT) * np.clip(normals[seen] @ sun, 0.0, 1.0)
    levels = np.clip(np.rint(light * 32), 0, 32).astype(int)
    a, b, c, d = ground
    xs = origin.x() + points[seen][:, :, 0] * a + points[seen][:, :, 1] * b
    ys = origin.y() + points[seen][:, :, 0] * c + points[seen][:, :, 1] * d
    ys -= points[seen][:, :, 2] * lift
    xs_list, ys_list = xs.tolist(), ys.tolist()
    pen = QPen()
    pen.setWidthF(0.5)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    for k in np.argsort(depth, kind="stable").tolist():
        paint = int(paints[seen[k]])
        fill = _shade(livery if paint == LIVERY else PAINT[paint], int(levels[k]))
        pen.setColor(fill)  # closes the hairline gap between neighbouring faces
        p.setPen(pen)
        p.setBrush(fill)
        p.drawPolygon(
            QPolygonF([QPointF(x, y) for x, y in zip(xs_list[k], ys_list[k], strict=True)])
        )
