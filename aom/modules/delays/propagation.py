"""Delay propagation along aircraft rotations (Project Scope 5.4).

Rotations form a graph: an edge from each flight to the same aircraft's next
flight. When a flight finishes ``delta`` minutes late, the next flight inherits
whatever its slack cannot absorb::

    delta_next = max(0, delta - slack),   slack = (dep_next - arr) - turn_min

The walk is breadth-first over our graph with our queue, and stops along a
branch as soon as the delay is absorbed. For a chain of one aircraft this is a
simple loop, but the same code works if a flight ever has several successors.
"""

from __future__ import annotations

from dataclasses import dataclass

from aom.core.graph import Graph
from aom.core.hash_table import HashTable
from aom.core.queues import Queue
from aom.model.entities import Flight, FlightStatus
from aom.model.state import AirportState

_FINISHED = (FlightStatus.DEPARTED, FlightStatus.ARRIVED, FlightStatus.CANCELLED)


@dataclass(frozen=True, slots=True)
class Knock:
    """A flight that inherits ``minutes`` of delay, and how much slack it had."""

    flight_id: str
    minutes: int
    slack: int


class RotationGraph:
    """Directed graph with an edge from each leg to the aircraft's next leg."""

    def __init__(self, state: AirportState) -> None:
        """Build from every aircraft's rotation. O(f log r)."""
        self.state = state
        self.graph: Graph[str, None] = Graph(directed=True)
        self._vertex: HashTable[str, int] = HashTable()
        for flight in state.flights:
            self._vertex.put(flight.flight_id, self.graph.add_vertex(flight.flight_id))
        for aircraft in state.aircraft:
            legs = state.rotation(aircraft.tail)
            for i in range(len(legs) - 1):
                self.graph.add_edge(
                    self._vertex.get(legs[i].flight_id), self._vertex.get(legs[i + 1].flight_id)
                )

    def successors(self, flight_id: str) -> list[Flight]:
        """The flights that follow this one on the same aircraft. O(degree)."""
        if flight_id not in self._vertex:
            return []
        out = []
        for w in self.graph.neighbors(self._vertex.get(flight_id)):
            out.append(self.state.flight(self.graph.label(w)))
        return out

    def previous(self, flight: Flight) -> Flight | None:
        """The leg before this one on the same aircraft, if any. O(r)."""
        legs = self.state.rotation(flight.tail)
        for i in range(len(legs)):
            if legs[i].flight_id == flight.flight_id:
                return legs[i - 1] if i > 0 else None
        return None


def slack_between(state: AirportState, earlier: Flight, later: Flight, arrival_before: int) -> int:
    """Spare minutes on the ground, ignoring the delay just added to ``earlier``.

    ``arrival_before`` is when ``earlier`` was due to arrive before the new
    delay. Slack is scheduled ground time minus the aircraft's minimum turn. O(1).
    """
    turn = state.aircraft_by_tail(earlier.tail).min_turn
    return (later.est_dep - arrival_before) - turn


def propagate(graph: RotationGraph, flight_id: str, minutes: int) -> list[Knock]:
    """Knock-on delays caused by ``flight_id`` having just been delayed ``minutes``.

    The engine has already applied the delay, so the flight's old arrival is
    ``est_arr - minutes``. Breadth-first with our queue; a branch stops where
    slack absorbs the delay. O(V + E) over the rotation graph.
    """
    state = graph.state
    start = state.flight(flight_id)
    out: list[Knock] = []
    queue: Queue[tuple[Flight, int, int]] = Queue()
    queue.enqueue((start, minutes, start.est_arr - minutes))
    seen: HashTable[str, bool] = HashTable()
    seen.put(flight_id, True)
    while not queue.is_empty():
        flight, delta, old_arrival = queue.dequeue()
        for nxt in graph.successors(flight.flight_id):
            if nxt.flight_id in seen or nxt.status in _FINISHED:
                continue
            slack = max(0, slack_between(state, flight, nxt, old_arrival))
            inherited = max(0, delta - slack)
            if inherited == 0:
                continue  # absorbed: this branch ends
            seen.put(nxt.flight_id, True)
            out.append(Knock(nxt.flight_id, inherited, slack))
            queue.enqueue((nxt, inherited, nxt.est_arr))
    return out
