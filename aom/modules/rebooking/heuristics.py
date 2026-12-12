"""Heuristics for A* and greedy best-first rebooking (M3).

A heuristic estimates the cost still to go from an airport to the passenger's
destination, in the same units as the search cost: minutes.

The haversine heuristic
-----------------------
No passenger can reach the destination faster than flying straight there at the
fastest speed any route in the network manages. So

    h(airport) = great-circle km to the destination / v_max km per hour * 60

where ``v_max`` is :attr:`RouteNetwork.max_speed_kmh`.

Why it never overestimates (admissible)
---------------------------------------
Every route's block time satisfies ``block >= distance / v_max * 60``, because
``v_max`` is the largest ``distance / block`` in the network. Flying several
legs covers at least the straight-line distance (a straight line is the
shortest path on a sphere), so the flying time alone is at least ``h``. Real
routes add waiting time and connection penalties on top, which only makes the
true remaining cost larger. An admissible heuristic is what makes A* return the
same cost as uniform-cost search.

It is also consistent (monotone): for a flight from ``a`` to ``b``, the step
cost is at least that flight's block time, which is at least
``h(a) - h(b)``. So A* never needs to reopen a state it has already settled.
"""

from __future__ import annotations

from typing import Protocol

from aom.modules.rebooking.network import RouteNetwork, great_circle_km


class Heuristic(Protocol):
    """Estimated minutes from an airport to the destination."""

    def __call__(self, airport: int) -> float:
        """Estimate for ``airport``. O(1)."""
        ...


class _TableHeuristic:
    """A heuristic precomputed once per airport, then read in O(1)."""

    __slots__ = ("minutes", "name")

    def __init__(self, name: str, minutes: list[float]) -> None:
        self.name = name
        self.minutes = minutes

    def __call__(self, airport: int) -> float:
        """Estimated minutes from ``airport`` to the destination. O(1)."""
        return self.minutes[airport]


def zero_heuristic(network: RouteNetwork, dest: int) -> Heuristic:
    """``h = 0`` everywhere: admissible, but gives no sense of direction. O(A).

    A* with this heuristic behaves exactly like uniform-cost search, which is
    how the tests check that the two agree.
    """
    _check(network, dest)
    return _TableHeuristic("zero", [0.0] * len(network.airports))


def haversine_heuristic(network: RouteNetwork, dest: int) -> Heuristic:
    """Straight-line distance to ``dest`` divided by the network's fastest speed.

    Builds the table in O(A) for A airports; each lookup is then O(1).

    Raises:
        IndexError: if ``dest`` is not an airport id.
        ValueError: if the network has no routes, so there is no fastest speed.
    """
    _check(network, dest)
    speed = network.max_speed_kmh
    if speed <= 0:
        raise ValueError("network has no routes, so v_max is unknown")
    target = network.airports[dest]
    minutes = [
        great_circle_km(a.lat, a.lon, target.lat, target.lon) / speed * 60.0
        for a in network.airports
    ]
    return _TableHeuristic("haversine", minutes)


def _check(network: RouteNetwork, dest: int) -> None:
    if not 0 <= dest < len(network.airports):
        raise IndexError(f"destination {dest} out of range")
