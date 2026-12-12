"""Turns, and the validator that re-checks every hard constraint (Project Scope 5.2).

A turn is one aircraft visit to a gate: an arrival and the departure that
follows it, or a single flight (the first departure or last arrival of that
aircraft's day). Its times follow the flights' *estimated* times, so a delay
stretches it. The aircraft cannot leave before it has been on the ground for
its minimum turn time, whatever the departure estimate says.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from aom.model.entities import Aircraft, Flight, FlightStatus, Gate
from aom.model.state import AirportState
from aom.modules.gates.domain import TurnContext
from aom.modules.gates.turn import Turn

_CANCELLED = FlightStatus.CANCELLED


@dataclass(slots=True)
class GateTurn:
    """One aircraft visit to a gate."""

    turn_id: str
    aircraft: Aircraft
    arrival: Flight | None
    departure: Flight | None

    def legs(self) -> list[Flight]:
        """The flights that still operate, arrival first. O(1)."""
        return [
            leg for leg in (self.arrival, self.departure) if leg and leg.status is not _CANCELLED
        ]

    def times(self) -> tuple[int, int] | None:
        """(arrival, departure) minutes on the ground, or None if no leg operates. O(1)."""
        arrival = self.arrival if self.arrival and self.arrival.status is not _CANCELLED else None
        departure = (
            self.departure if self.departure and self.departure.status is not _CANCELLED else None
        )
        minimum = self.aircraft.min_turn
        if arrival and departure:
            start = arrival.est_arr
            return start, max(departure.est_dep, start + minimum)
        if departure:
            return departure.est_dep - minimum, departure.est_dep
        if arrival:
            return arrival.est_arr, arrival.est_arr + minimum
        return None

    def interval(self) -> Turn | None:
        """The turn as a buffered interval, or None if it no longer exists. O(1)."""
        times = self.times()
        return None if times is None else Turn(*times)

    def finished(self, now: int) -> bool:
        """True once the aircraft has left, or the gate is no longer needed. O(1)."""
        times = self.times()
        if times is None:
            return True
        if self.departure and self.departure.status is FlightStatus.DEPARTED:
            return True
        departing = self.departure and self.departure.status is not _CANCELLED
        return not departing and now > times[1]

    def locked(self, now: int) -> bool:
        """True while the aircraft is physically on its gate, so it cannot move. O(1)."""
        times = self.times()
        if times is None:
            return False
        if self.arrival and self.arrival.status is not _CANCELLED:
            return self.arrival.status is FlightStatus.ARRIVED
        return now >= times[0]

    def holdable(self) -> Flight | None:
        """The leg to delay if no gate is free: the first one that has not yet moved. O(1)."""
        for leg in self.legs():
            if leg.status not in (FlightStatus.ARRIVED, FlightStatus.DEPARTED):
                return leg
        return None

    def requires_customs(self) -> bool:
        """True if any operating leg is international. O(1)."""
        return any(leg.international for leg in self.legs())


def build_turns(state: AirportState) -> list[GateTurn]:
    """Group every aircraft's rotation into turns. O(f log f)."""
    turns: list[GateTurn] = []
    for aircraft in state.aircraft:
        legs = state.rotation(aircraft.tail)
        i = 0
        while i < len(legs):
            leg = legs[i]
            nxt = legs[i + 1] if i + 1 < len(legs) else None
            turn_id = f"{aircraft.tail}-{len(turns)}"
            if leg.is_arrival and nxt is not None and not nxt.is_arrival:
                turns.append(GateTurn(turn_id, aircraft, leg, nxt))
                i += 2
            elif leg.is_arrival:
                turns.append(GateTurn(turn_id, aircraft, leg, None))
                i += 1
            else:
                turns.append(GateTurn(turn_id, aircraft, None, leg))
                i += 1
    return turns


def contexts_for(turns: Iterable[GateTurn]) -> list[TurnContext]:
    """Turn contexts for the rules engine, from each turn's current times. O(n)."""
    contexts: list[TurnContext] = []
    for turn in turns:
        interval = turn.interval()
        if interval is None:
            continue
        contexts.append(
            TurnContext(turn.turn_id, interval, turn.aircraft, turn.arrival, turn.departure)
        )
    return contexts


@dataclass(frozen=True, slots=True)
class Violation:
    """One broken hard constraint."""

    kind: str  # overlap, size, customs, remote, missing or unknown_gate
    turns: tuple[str, ...]
    detail: str


def validate_plan(
    turns: Sequence[GateTurn], assignment: Mapping[str, str], gates: Iterable[Gate]
) -> list[Violation]:
    """Every hard constraint a plan breaks; an empty list means the plan is valid.

    Checks, independently of the solver and the rules engine: each turn has a
    known gate, the aircraft fits it, international turns have customs, two
    turns whose buffered intervals overlap never share a gate (touching
    endpoints do not overlap), and no more turns sit on remote stands at once
    than there are stands. O(n log n).
    """
    gate_list = list(gates)
    by_id = {gate.gate_id: gate for gate in gate_list}
    problems: list[Violation] = []
    per_gate: dict[str, list[tuple[int, int, str]]] = {}
    remote_events: list[tuple[int, int]] = []

    for turn in turns:
        interval = turn.interval()
        if interval is None:
            continue
        gate_id = assignment.get(turn.turn_id)
        if gate_id is None:
            problems.append(Violation("missing", (turn.turn_id,), "no gate assigned"))
            continue
        gate = by_id.get(gate_id)
        if gate is None:
            problems.append(Violation("unknown_gate", (turn.turn_id,), gate_id))
            continue
        if not gate.fits(turn.aircraft.size):
            problems.append(
                Violation("size", (turn.turn_id,), f"{turn.aircraft.size.value} on {gate_id}")
            )
        if turn.requires_customs() and not gate.customs:
            problems.append(Violation("customs", (turn.turn_id,), f"{gate_id} has no customs"))
        per_gate.setdefault(gate_id, []).append(
            (interval.buffered_start, interval.buffered_end, turn.turn_id)
        )
        if gate.remote:
            remote_events.append((interval.buffered_start, 1))
            remote_events.append((interval.buffered_end, -1))

    for gate_id, spans in per_gate.items():
        spans.sort()
        latest_end, latest_id = spans[0][1], spans[0][2]
        for start, end, turn_id in spans[1:]:
            if start < latest_end:
                problems.append(Violation("overlap", (latest_id, turn_id), f"both on {gate_id}"))
            if end > latest_end:
                latest_end, latest_id = end, turn_id

    limit = sum(1 for gate in gate_list if gate.remote)
    remote_events.sort()  # at equal minutes a -1 sorts first: half-open intervals
    at_once = 0
    for minute, change in remote_events:
        at_once += change
        if at_once > limit:
            problems.append(Violation("remote", (), f"{at_once} remote turns at minute {minute}"))
            break
    return problems
