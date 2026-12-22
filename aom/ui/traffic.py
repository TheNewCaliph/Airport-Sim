"""Keeps the aircraft on the airfield apart: one runway, two taxiways, no overlaps.

The engine times each flight on its own: two flights that land in the same
minute have the same phase and the same progress, so drawn literally they are
one aircraft on top of another. A real tower never lets that happen, and this
module is that tower. Each flight that is about to move is given a *movement*:
its whole path from the approach to the stand, or from the stand to the
climb-out, as a timeline. The movement is checked against every movement
already cleared, and if the two aircraft would ever come too close it is put
back a fraction of a minute at a time until they do not. An arrival is held
farther out on the approach; a departure waits on its stand.

Only the picture is affected. The engine's times, delays and statistics are
untouched, and a flight with nothing in its way moves exactly when the engine
says. Everything here is plain arithmetic, testable without a screen.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from aom.engine import snapshot as engine
from aom.engine.snapshot import FlightView

Array = NDArray[np.float64]
Spot = tuple[tuple[float, float], float]

TICK = 0.1  # minutes between two checks of where everybody is
TAXI_SPEED = 100.0  # plan units a minute, the same for all, so nobody is caught up
SLOWEST_TAXI = 9.5  # minutes; no taxi route takes longer than this
LINE_UP = 0.5  # minutes stopped at the holding point before entering the runway
CLIMB_OUT = 4.0  # minutes from brake release to leaving the picture
LONGEST_WAIT = 40.0  # minutes; past this the best gap found so far is taken
CLEAR_OF_STAND = 3.0  # minutes from push to the stand being free
AIRBORNE = ("approach", "landing", "take_off")

# An aircraft as three discs along its length: (distance ahead, radius).
DISCS = ((7.5, 4.6), (-3.0, 10.6), (-10.0, 4.6))
MARGIN = 1.0  # daylight kept between two aircraft on the ground
AIR_MARGIN = 28.0  # and between two that are both landing or taking off


@dataclass(frozen=True, slots=True)
class Leg:
    """One phase of a movement, from ``start`` to ``end`` in simulated minutes."""

    start: float
    end: float
    phase: str


@dataclass(slots=True)
class Movement:
    """A cleared timeline for one aircraft."""

    flight_id: str
    arrival: bool
    gate_id: str | None
    legs: tuple[Leg, ...]
    wanted: float  # the runway time the engine asked for
    first: int  # tick of the first row of ``discs``
    discs: Array  # (ticks, 3, 2): where each disc is
    radii: Array  # (ticks, 3)
    room: Array  # (ticks,): extra space it needs from another aircraft like it

    @property
    def start(self) -> float:
        return self.legs[0].start

    @property
    def end(self) -> float:
        return self.legs[-1].end

    def at(self, minute: float) -> tuple[str, float] | None:
        """The phase and progress at ``minute``, or None before and after. O(1)."""
        if not self.start <= minute < self.end:
            return None
        for leg in self.legs:
            if minute < leg.end:
                span = leg.end - leg.start
                return leg.phase, (minute - leg.start) / span if span > 0 else 1.0
        return None


def _up(minutes: float) -> float:
    """Rounded up to a whole tick, so every movement shares one grid. O(1)."""
    return math.ceil(minutes / TICK - 1e-9) * TICK


class GroundControl:
    """Clears every aircraft on the field, in the order it is first heard from.

    ``locate`` says where a flight in a given phase and progress is, and
    ``distance`` how long its current route is; both come from the view, so the
    paths checked here are exactly the paths drawn.
    """

    def __init__(
        self,
        locate: Callable[[FlightView], Spot | None],
        distance: Callable[[FlightView], float],
        size: Callable[[FlightView], float],
    ) -> None:
        self._locate, self._distance, self._size = locate, distance, size
        self.movements: dict[str, Movement] = {}

    def clear(self) -> None:
        """Forget everybody: a new day, or a jump in time. O(1)."""
        self.movements = {}

    # ------------------------------------------------------------------ clearing

    def update(
        self, flights: Iterable[FlightView], minute: int, holds: Mapping[str, int] | None = None
    ) -> None:
        """Take a new minute: clear whoever starts to move, drop whoever is done.

        O(new x moving x ticks), with the ticks compared in one numpy step.
        """
        waiting: list[tuple[float, str, FlightView]] = []
        known = {f.flight_id: f for f in flights}
        for fid, movement in list(self.movements.items()):
            flight = known.get(fid)
            if (
                flight is None
                or movement.end <= minute - 1
                or flight.status == "cancelled"
                and movement.start >= minute
            ):
                del self.movements[fid]
        for flight in known.values():
            wanted = self._wanted(flight, minute, (holds or {}).get(flight.flight_id))
            if wanted is None:
                continue
            current = self.movements.get(flight.flight_id)
            if current is not None:
                same = abs(current.wanted - wanted) < 0.5 and current.gate_id == flight.gate_id
                if same or self._rolling(current, minute):
                    continue
                del self.movements[flight.flight_id]
            waiting.append((wanted, flight.flight_id, flight))
        for wanted, fid, flight in sorted(waiting, key=lambda item: item[:2]):
            self.movements[fid] = self._cleared(flight, wanted)

    @staticmethod
    def _rolling(movement: Movement, minute: float) -> bool:
        """Whether an aircraft is too far along to be given a new time. O(1)."""
        if movement.arrival:
            return minute >= movement.legs[0].end - 4  # on short final or down
        return minute >= movement.start

    @staticmethod
    def _wanted(flight: FlightView, minute: int, hold: int | None) -> float | None:
        """When the engine puts this flight on the runway, from its phase. None if parked. O(1)."""
        p = flight.progress
        if flight.phase == "approach":
            return minute - p * (engine.APPROACH - engine.LANDING_BEFORE) + engine.APPROACH
        if flight.phase == "landing":
            return (
                minute
                - p * (engine.LANDING_BEFORE + engine.LANDING_AFTER)
                + (engine.LANDING_BEFORE)
            )
        if flight.phase == "taxi_in":
            return minute - p * engine.TAXI_IN - engine.LANDING_AFTER
        if flight.phase == "pushback":
            ready = minute - p * engine.PUSHBACK + engine.PUSHBACK + engine.TAXI_OUT
            return max(ready, hold or 0)
        if flight.phase == "taxi_out":
            return max(minute - p * engine.TAXI_OUT + engine.TAXI_OUT, hold or 0)
        if flight.phase == "holding":
            return max(minute + 1.0, hold or 0)
        if flight.phase == "take_off":
            return minute - p * engine.TAKE_OFF
        return None

    def _legs(self, flight: FlightView, runway: float) -> tuple[Leg, ...]:
        """The timeline that uses the runway at ``runway``. O(1)."""
        phase = "taxi_in" if flight.arrival else "taxi_out"
        length = self._distance(replace(flight, phase=phase, progress=0.0))
        taxi = _up(max(1.0, min(SLOWEST_TAXI, length / TAXI_SPEED)))
        if flight.arrival:
            down = runway - engine.LANDING_BEFORE
            off = runway + engine.LANDING_AFTER
            return (
                Leg(runway - engine.APPROACH, down, "approach"),
                Leg(down, off, "landing"),
                Leg(off, off + taxi, "taxi_in"),
            )
        hold = runway - LINE_UP
        pushed = hold - taxi
        return (
            Leg(pushed - engine.PUSHBACK, pushed, "pushback"),
            Leg(pushed, hold, "taxi_out"),
            Leg(hold, runway, "holding"),
            Leg(runway, runway + CLIMB_OUT, "take_off"),
        )

    def _cleared(self, flight: FlightView, wanted: float) -> Movement:
        """The earliest movement from ``wanted`` on that keeps clear of everyone. O(tries x moving).

        The path has the same shape whenever it starts, so it is sampled once
        and slid along the clock.
        """
        wanted = _up(wanted)
        arrival = flight.arrival
        base = self._sample(flight, self._legs(flight, wanted), wanted)
        best, best_gap = 0, -math.inf
        # try every fifth of a minute at first, then every half: a long queue is rare
        for step in (*range(0, 60, 2), *range(60, int(LONGEST_WAIT / TICK), 5)):
            gap = self._gap(base, step)
            if gap >= 0.0:
                best = step
                break
            if gap > best_gap:
                best, best_gap = step, gap
        shift = best * TICK
        legs = tuple(Leg(leg.start + shift, leg.end + shift, leg.phase) for leg in base.legs)
        return Movement(
            flight.flight_id, arrival, flight.gate_id, legs, wanted,
            base.first + best, base.discs, base.radii, base.room,
        )  # fmt: skip

    def _sample(self, flight: FlightView, legs: tuple[Leg, ...], wanted: float) -> Movement:
        """Where the aircraft's three discs are at every tick of a timeline. O(ticks)."""
        movement = Movement(
            flight.flight_id, flight.arrival, flight.gate_id, legs, wanted, 0,
            np.zeros((0, 3, 2)), np.zeros((0, 3)), np.zeros(0),
        )  # fmt: skip
        movement.first = round(legs[0].start / TICK)
        count = round((legs[-1].end - legs[0].start) / TICK)
        size = self._size(flight)
        discs, radii, room = np.zeros((count, 3, 2)), np.zeros((count, 3)), np.zeros(count)
        for k in range(count):
            state = movement.at(legs[0].start + (k + 0.01) * TICK)
            if state is None:
                state = (legs[-1].phase, 1.0)
            phase, progress = state
            spot = self._locate(replace(flight, phase=phase, progress=progress))
            if spot is None:
                continue
            (x, y), heading = spot
            c, s = math.cos(heading), math.sin(heading)
            room[k] = AIR_MARGIN if phase in AIRBORNE else MARGIN
            for d, (ahead, radius) in enumerate(DISCS):
                discs[k, d] = (x + c * ahead * size, y + s * ahead * size)
                radii[k, d] = radius * size
        movement.discs, movement.radii, movement.room = discs, radii, room
        return movement

    def _gap(self, candidate: Movement, step: int) -> float:
        """The least room between this movement, ``step`` ticks later, and any other. O(moving)."""
        least = math.inf
        first = candidate.first + step
        last = first + len(candidate.discs)
        for other in self.movements.values():
            if candidate.gate_id is not None and candidate.gate_id == other.gate_id:
                least = min(least, self._stand_gap(candidate, other, step * TICK))
            lo, hi = max(first, other.first), min(last, other.first + len(other.discs))
            if lo >= hi:
                continue
            a = candidate.discs[lo - first : hi - first, :, None, :]
            b = other.discs[lo - other.first : hi - other.first, None, :, :]
            room = (
                np.sqrt(((a - b) ** 2).sum(axis=-1))
                - candidate.radii[lo - first : hi - first, :, None]
                - other.radii[lo - other.first : hi - other.first, None, :]
            )
            need = np.minimum(
                candidate.room[lo - first : hi - first],
                other.room[lo - other.first : hi - other.first],
            )  # two on the runway keep well apart; one passing a holding aircraft need not
            least = min(least, float((room - need[:, None, None]).min()))
            if least < -30.0:
                break
        return least

    @staticmethod
    def _stand_gap(candidate: Movement, other: Movement, shift: float) -> float:
        """Two aircraft with one stand: the second pulls in only once the first has left. O(1)."""
        if candidate.arrival == other.arrival:
            return math.inf
        if candidate.arrival:
            leaves, enters = other.start + CLEAR_OF_STAND, candidate.end + shift - 1.0
            first_out = other.wanted <= candidate.wanted + engine.TAXI_IN
        else:
            leaves, enters = candidate.start + shift, other.end
            first_out = candidate.wanted <= other.wanted + engine.TAXI_IN
            if not first_out:  # this one leaves the stand the arrival is on its way to
                return (leaves - enters) * 10.0
            leaves, enters = leaves + CLEAR_OF_STAND, other.end - 1.0
        return (enters - leaves) * 10.0 if first_out else math.inf

    # ------------------------------------------------------------------- reading

    def shown(self, flights: Iterable[FlightView], minute: float) -> list[FlightView]:
        """Every flight as it should be drawn at ``minute``; those off the field left out. O(f)."""
        out: list[FlightView] = []
        for flight in flights:
            movement = self.movements.get(flight.flight_id)
            if movement is None:
                if flight.phase is not None:
                    out.append(flight)
                continue
            state = movement.at(minute)
            if state is not None:
                out.append(
                    replace(flight, phase=state[0], progress=state[1], gate_id=movement.gate_id)
                )
            elif minute < movement.start:
                if not flight.arrival:  # cleared, but still waiting on its stand
                    out.append(replace(flight, phase="at_gate", progress=0.0))
            elif flight.arrival and flight.phase is not None:
                out.append(replace(flight, phase="at_gate", progress=0.0))
        return out

    def held(self, flight_id: str, minute: float) -> bool:
        """Whether a departure is cleared but waiting on its stand for a gap. O(1)."""
        movement = self.movements.get(flight_id)
        return movement is not None and not movement.arrival and minute < movement.start
