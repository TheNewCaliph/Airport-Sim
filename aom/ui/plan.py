"""Where everything on the airfield is: the flat plan the diorama is built on.

Plain numbers and two small geometry helpers, shared by the view that moves the
aircraft (``airport_view``) and the painter of what stands still (``scenery``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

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

LIFT = 0.9  # how tall one height unit looks, relative to one unit along the ground
WIDE_BODY = 1.2  # C-gate aircraft are drawn this much larger
TURN = 12.0  # corner radius of every taxi route
CACHE_EDGE = 110.0  # they are painted this much wider than the widget, so a moving
# camera slides them without ever exposing an unpainted edge

# ------------------------------------------------------------------- heights
TERMINAL_HEIGHT = 17.0
TOWER_HEIGHT = 36.0
BRIDGE_LOW, BRIDGE_HIGH = 3.6, 6.2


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
