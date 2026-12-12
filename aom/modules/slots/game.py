"""Runway slot bargaining as a two-player, zero-sum game (Project Scope 5.7).

When a storm cuts runway capacity there are fewer departure slots than flights.
Two airlines compete for the slots in the window:

* **Players**: airline A (the home carrier, MAX) and airline B (its main rival, MIN).
* **State**: which flight holds each slot so far, the next free slot, each
  airline's flights still without a slot, whose turn it is, and whether the
  last move was a pass.
* **Moves**: claim the earliest free slot for one of your flights that is ready
  to go (scheduled at or before the slot), or pass and let the other airline
  take it. Two passes in a row are not allowed, so the game always moves on.
  A slot nobody can use yet is skipped.
* **Terminal**: every slot is used, or nobody has flights left. A flight with no
  slot is pushed past the window, which costs a large delay.
* **Utility for A**: B's total delay cost minus A's, where a flight's cost is
  passengers x minutes late, doubled for passengers on connecting itineraries::

      U(s) = sum_{f in B} cost(f) - sum_{f in A} cost(f),  cost(f) = pax_f * delay_f * (1 + conn_f)

The state carries a Zobrist hash, updated in O(1) per move, so the search can
store positions in our hash table (the transposition table).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

PASS = -1
A, B = 0, 1


@dataclass(frozen=True, slots=True)
class SlotFlight:
    """A flight that wants a slot."""

    flight_id: str
    player: int  # A or B
    ready: int  # minute it could leave (its estimated departure)
    weight: float  # passengers, counting connecting ones twice: cost per minute of delay

    def cost(self, departure: int) -> float:
        """Delay cost if it leaves at ``departure``. O(1)."""
        return self.weight * max(0, departure - self.ready)


@dataclass(frozen=True, slots=True)
class GameState:
    """One position. ``assigned[i]`` is the flight index in slot i, or -1."""

    assigned: tuple[int, ...]
    next_slot: int
    unassigned: int  # bit mask of flights without a slot
    to_move: int
    passed: bool
    cost_a: float
    cost_b: float
    zobrist: int


class SlotGame:
    """The rules: legal moves, applying a move, terminal test, utility, evaluation."""

    def __init__(
        self,
        slots: tuple[int, ...],
        flights: tuple[SlotFlight, ...],
        late: int,
        seed: int = 0,
    ) -> None:
        """Set up a game; ``late`` is the departure of flights left without a slot. O(s * f)."""
        if not slots:
            raise ValueError("a game needs at least one slot")
        self.slots = slots
        self.flights = flights
        self.late = late
        rng = random.Random(f"zobrist:{seed}")
        n = len(flights)
        self._z_slot = [[rng.getrandbits(64) for _ in range(n)] for _ in slots]
        self._z_next = [rng.getrandbits(64) for _ in range(len(slots) + 1)]
        self._z_player = rng.getrandbits(64)
        self._z_passed = rng.getrandbits(64)
        self._mask = [0, 0]
        for i, flight in enumerate(flights):
            self._mask[flight.player] |= 1 << i

    # ----------------------------------------------------------------- states

    def initial(self, first: int = A) -> GameState:
        """The empty board with ``first`` to move. O(s + f)."""
        state = GameState(
            tuple(-1 for _ in self.slots),
            0,
            (1 << len(self.flights)) - 1,
            first,
            False,
            0.0,
            0.0,
            0,
        )
        state = self._with_hash(state)
        return self._skip_dead_slots(state)

    def full_hash(self, state: GameState) -> int:
        """The Zobrist hash computed from scratch (the incremental one must equal it). O(s)."""
        value = self._z_next[state.next_slot]
        for slot, flight in enumerate(state.assigned):
            if flight >= 0:
                value ^= self._z_slot[slot][flight]
        if state.to_move == B:
            value ^= self._z_player
        if state.passed:
            value ^= self._z_passed
        return value

    def _with_hash(self, state: GameState) -> GameState:
        return GameState(
            state.assigned,
            state.next_slot,
            state.unassigned,
            state.to_move,
            state.passed,
            state.cost_a,
            state.cost_b,
            self.full_hash(state),
        )

    def ready(self, state: GameState, player: int) -> list[int]:
        """Indices of ``player``'s flights that could use the next slot. O(f)."""
        if state.next_slot >= len(self.slots):
            return []
        minute = self.slots[state.next_slot]
        mask = state.unassigned & self._mask[player]
        out = []
        i = 0
        while mask:
            if mask & 1 and self.flights[i].ready <= minute:
                out.append(i)
            mask >>= 1
            i += 1
        return out

    def is_terminal(self, state: GameState) -> bool:
        """Every slot used, or nobody left to place. O(1)."""
        return state.next_slot >= len(self.slots) or state.unassigned == 0

    def moves(self, state: GameState) -> list[int]:
        """Legal moves: flight indices to place in the next slot, and maybe PASS. O(f)."""
        if self.is_terminal(state):
            return []
        mine = self.ready(state, state.to_move)
        theirs = self.ready(state, 1 - state.to_move)
        out = list(mine)
        if theirs and (not state.passed or not mine):
            out.append(PASS)
        return out

    def apply(self, state: GameState, move: int) -> GameState:
        """The state after ``move``. O(1) for the hash, O(s) to copy the board."""
        z = state.zobrist ^ self._z_player  # the turn always passes to the other player
        if state.passed:
            z ^= self._z_passed
        if move == PASS:
            nxt = GameState(
                state.assigned,
                state.next_slot,
                state.unassigned,
                1 - state.to_move,
                True,
                state.cost_a,
                state.cost_b,
                z ^ self._z_passed,
            )
            return nxt
        flight = self.flights[move]
        if flight.player != state.to_move:
            raise ValueError("a player can only place their own flights")
        slot = state.next_slot
        assigned = state.assigned[:slot] + (move,) + state.assigned[slot + 1 :]
        cost = flight.cost(self.slots[slot])
        z ^= self._z_slot[slot][move] ^ self._z_next[slot] ^ self._z_next[slot + 1]
        nxt = GameState(
            assigned,
            slot + 1,
            state.unassigned & ~(1 << move),
            1 - state.to_move,
            False,
            state.cost_a + (cost if flight.player == A else 0.0),
            state.cost_b + (cost if flight.player == B else 0.0),
            z,
        )
        return self._skip_dead_slots(nxt)

    def _skip_dead_slots(self, state: GameState) -> GameState:
        """Move past slots that neither airline can use yet. O(s * f)."""
        slot = state.next_slot
        z = state.zobrist
        while (
            slot < len(self.slots)
            and state.unassigned
            and not self.ready(_at(state, slot), A)
            and not self.ready(_at(state, slot), B)
        ):
            z ^= self._z_next[slot] ^ self._z_next[slot + 1]
            slot += 1
        if slot == state.next_slot:
            return state
        return GameState(
            state.assigned,
            slot,
            state.unassigned,
            state.to_move,
            state.passed,
            state.cost_a,
            state.cost_b,
            z,
        )

    # ---------------------------------------------------------------- scoring

    def leftover_costs(self, state: GameState) -> tuple[float, float]:
        """Costs of flights still without a slot if they are pushed past the window. O(f)."""
        a = b = 0.0
        for i, flight in enumerate(self.flights):
            if state.unassigned >> i & 1:
                if flight.player == A:
                    a += flight.cost(self.late)
                else:
                    b += flight.cost(self.late)
        return a, b

    def utility(self, state: GameState) -> float:
        """U for a finished game: B's cost minus A's. O(f)."""
        a, b = self.leftover_costs(state)
        return (state.cost_b + b) - (state.cost_a + a)

    def evaluate(self, state: GameState) -> float:
        """Estimate at the depth limit: costs so far, plus each unplaced flight in
        the earliest free slot it could use (optimistic for both sides). O(f * s)."""
        if self.is_terminal(state):
            return self.utility(state)
        a = b = 0.0
        for i, flight in enumerate(self.flights):
            if not state.unassigned >> i & 1:
                continue
            departure = self.late
            for slot in range(state.next_slot, len(self.slots)):
                if self.slots[slot] >= flight.ready:
                    departure = self.slots[slot]
                    break
            if departure == self.late and flight.ready <= self.slots[state.next_slot]:
                departure = self.slots[state.next_slot]
            if flight.player == A:
                a += flight.cost(departure)
            else:
                b += flight.cost(departure)
        return (state.cost_b + b) - (state.cost_a + a)

    def greedy_value(self, state: GameState, move: int) -> float:
        """How good a move looks at a glance: the cost avoided by placing that flight now.

        High-cost flights into early slots first; a pass looks worst. O(1).
        """
        if move == PASS:
            return float("-inf")
        flight = self.flights[move]
        return flight.cost(self.late) - flight.cost(self.slots[state.next_slot])


def _at(state: GameState, slot: int) -> GameState:
    """The same state looking at another slot (used while skipping dead slots)."""
    return GameState(
        state.assigned,
        slot,
        state.unassigned,
        state.to_move,
        state.passed,
        state.cost_a,
        state.cost_b,
        state.zobrist,
    )


def fcfs(slots: tuple[int, ...], flights: tuple[SlotFlight, ...]) -> list[int]:
    """First-scheduled, first-served (ration-by-schedule): the baseline.

    Each slot goes to the earliest-scheduled flight that is ready for it.
    Returns the flight index in each slot, or -1. O(s * f).
    """
    taken = [False] * len(flights)
    out = []
    for minute in slots:
        best = -1
        for i, flight in enumerate(flights):
            if taken[i] or flight.ready > minute:
                continue
            if best == -1 or (flight.ready, flight.flight_id) < (
                flights[best].ready,
                flights[best].flight_id,
            ):
                best = i
        if best >= 0:
            taken[best] = True
        out.append(best)
    return out
