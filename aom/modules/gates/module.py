"""M2 as an engine module: plans gates, repairs them after delays, takes manual moves.

Event flow (Project Scope 4.4):

* SCHEDULE_LOADED   solve the whole day, emit GATE_ASSIGNED per flight
* FLIGHT_DELAYED    stretch the turn; if it now clashes, emit GATE_CONFLICT
* GATE_CONFLICT     min-conflicts repair from the current plan, emit GATE_CHANGED
                    for each moved flight; if nothing can be found, hold aircraft
                    that have not yet arrived by emitting FLIGHT_DELAYED
* FLIGHT_CANCELLED  the flight's interval is freed at once
* ARRIVAL, DEPARTURE  the aircraft takes or frees its gate
* GATE_CHANGE_REQUESTED  a manual move or an undo, validated against every constraint
* DELAY_PREDICTED   marks turns M4 expects to run late

The plan lives in ``Flight.gate_id`` on the single AirportState; this module
keeps only the turn grouping, the undo stack and statistics.
"""

from __future__ import annotations

from collections.abc import Callable

from aom.core.stack import Stack
from aom.engine.bus import EventBus
from aom.engine.events import (
    flight_delayed,
    gate_assigned,
    gate_changed,
    gate_conflict,
)
from aom.model.entities import Event, EventType, Gate
from aom.model.state import AirportState
from aom.modules.gates.constraint_graph import build_constraint_graph
from aom.modules.gates.csp import SolveResult, solve
from aom.modules.gates.domain import derive_gate_domains
from aom.modules.gates.plan import GateTurn, build_turns, contexts_for, validate_plan
from aom.modules.gates.repair import MAX_STEPS, count_conflicts, min_conflicts

REMOTE_PENALTY = 100
HOLD_STEP = 15  # minutes an aircraft is held when no stand is free
MAX_HOLD = 600  # give up holding one flight after this many minutes
CONTACT_NODE_LIMIT = 20_000
FULL_NODE_LIMIT = 200_000
AT_RISK_PROBABILITY = 0.5
KEPT_REJECTIONS = 5


class GateModule:
    """Gate assignment for the home airport."""

    name = "gates"
    subscribes: tuple[EventType, ...] = (
        EventType.SCHEDULE_LOADED,
        EventType.FLIGHT_CANCELLED,
        EventType.DEPARTURE,
        EventType.ARRIVAL,
        EventType.FLIGHT_DELAYED,
        EventType.DELAY_PREDICTED,
        EventType.GATE_CHANGE_REQUESTED,
        EventType.GATE_CONFLICT,
    )

    def __init__(
        self, repair_steps: int = MAX_STEPS, full_node_limit: int = FULL_NODE_LIMIT
    ) -> None:
        self.repair_steps = repair_steps
        self.full_node_limit = full_node_limit
        self.loaded = False
        self.gates: list[Gate] = []
        self.turns: list[GateTurn] = []
        self.assignment: dict[str, str] = {}  # turn id -> gate id
        self.undo: Stack[tuple[str, str]] = Stack()
        self.undo_depth = 0
        self.last_moved: list[str] = []
        self.rejections: list[str] = []
        self.at_risk: set[str] = set()
        self.stats: dict[str, int] = {
            "nodes": 0,
            "backtracks": 0,
            "pruned": 0,
            "repairs": 0,
            "repair_steps": 0,
            "resolves": 0,
            "holds": 0,
            "manual_moves": 0,
            "undos": 0,
            "rejected": 0,
        }
        self._gate_index: dict[str, int] = {}
        self._turn_by_id: dict[str, GateTurn] = {}
        self._turn_by_flight: dict[str, GateTurn] = {}
        self._domain: dict[str, list[int]] = {}
        self._preferred: dict[str, set[int]] = {}
        self._held: dict[str, int] = {}  # flight id -> minutes held so far
        self._held_at: dict[str, int] = {}  # flight id -> minute of the last hold

    # ------------------------------------------------------------------- events

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> list[Event]:
        """Handle one event. O(solve) at load, O(d * degree) per repair step, else O(n log n)."""
        if not self.loaded:
            self._load(state)
        kind = event.type
        if kind is EventType.SCHEDULE_LOADED:
            return self._initial_plan(state, event.time, bus)
        if kind is EventType.FLIGHT_DELAYED:
            return self._announce_conflicts(state, event.time)
        if kind is EventType.GATE_CONFLICT:
            return self._reconcile(state, event.time, bus)
        if kind is EventType.GATE_CHANGE_REQUESTED:
            return self._manual(event, state)
        if kind is EventType.FLIGHT_CANCELLED:
            return self._cancelled(event, state)
        if kind is EventType.ARRIVAL:
            turn = self._turn_by_flight.get(event.subject)
            if turn is not None and turn.turn_id not in self.assignment:
                return self._announce_conflicts(state, event.time)
            return []
        if kind is EventType.DELAY_PREDICTED:
            self._predicted(event)
        return []

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """The gate chart, conflicts and solver statistics for the dashboard. O(n log n)."""
        if not self.loaded:
            self._load(state)
        now = state.now
        rows: dict[str, list[tuple[int, int, str, list[str], bool, bool]]] = {
            gate.gate_id: [] for gate in self.gates
        }
        remote = 0
        for turn in self.turns:
            gate_id = self.assignment.get(turn.turn_id)
            times = turn.times()
            if gate_id is None or times is None or turn.finished(now):
                continue
            rows[gate_id].append(
                (
                    times[0],
                    times[1],
                    turn.turn_id,
                    [leg.flight_id for leg in turn.legs()],
                    turn.locked(now),
                    turn.turn_id in self.at_risk,
                )
            )
            if self.gates[self._gate_index[gate_id]].remote:
                remote += 1
        plan: dict[str, list[dict[str, object]]] = {}
        clashes: list[dict[str, str]] = []
        for gate_id, entries in rows.items():
            entries.sort()
            latest = -(10**9)
            for start, end, turn_id, _flights, _locked, _risky in entries:
                if start - 10 < latest:
                    clashes.append({"gate": gate_id, "turn": turn_id})
                latest = max(latest, end + 10)
            plan[gate_id] = [
                {
                    "turn": turn_id,
                    "flights": flights,
                    "start": start,
                    "end": end,
                    "locked": locked,
                    "at_risk": risky,
                }
                for start, end, turn_id, flights, locked, risky in entries
            ]
        return {
            "plan": plan,
            "conflicts": clashes,
            "moved": list(self.last_moved),
            "remote_turns": remote,
            "undo_depth": self.undo_depth,
            "rejections": list(self.rejections),
            "stats": dict(self.stats),
        }

    def violations(self, state: AirportState) -> list[str]:
        """Every hard constraint the current plan breaks, as text. Empty means valid. O(n log n)."""
        active = [t for t in self.turns if not t.finished(state.now)]
        found = validate_plan(active, self.assignment, self.gates)
        return [f"{v.kind}: {', '.join(v.turns)} {v.detail}" for v in found]

    # --------------------------------------------------------------------- setup

    def _load(self, state: AirportState) -> None:
        self.gates = list(state.gates)
        self._gate_index = {gate.gate_id: i for i, gate in enumerate(self.gates)}
        self.turns = build_turns(state)
        for turn in self.turns:
            self._turn_by_id[turn.turn_id] = turn
            for leg in (turn.arrival, turn.departure):
                if leg is not None:
                    self._turn_by_flight[leg.flight_id] = turn
        domains = derive_gate_domains(contexts_for(self.turns), self.gates)
        for item in domains:
            turn_id = item.context.turn_id
            self._domain[turn_id] = [self._gate_index[g.gate_id] for g in item.gates]
            self._preferred[turn_id] = {self._gate_index[g.gate_id] for g in item.preferred}
        self.loaded = True

    def _cost(self, active: list[GateTurn]) -> Callable[[int, int], int]:
        def cost(v: int, g: int) -> int:
            remote = REMOTE_PENALTY if self.gates[g].remote else 0
            return remote + (0 if g in self._preferred[active[v].turn_id] else 1)

        return cost

    def _problem(self, state: AirportState) -> tuple[list[GateTurn], list[list[int]]]:
        """The turns still on the airport's books and who overlaps whom. O(n log n + E)."""
        active = [t for t in self.turns if not t.finished(state.now)]
        intervals = [t.interval() for t in active]
        graph = build_constraint_graph(i for i in intervals if i is not None)
        neighbors = [list(graph.neighbors(i)) for i in range(len(active))]
        return active, neighbors

    # ------------------------------------------------------------------- solving

    def _search(
        self,
        active: list[GateTurn],
        neighbors: list[list[int]],
        fixed: dict[int, int],
    ) -> list[int] | None:
        """Solve from scratch, contact gates first, remote stands only if needed."""
        cost = self._cost(active)
        for allow_remote in (False, True):
            domains: list[list[int]] = []
            for i, turn in enumerate(active):
                if i in fixed:
                    domains.append([fixed[i]])
                    continue
                values = self._domain[turn.turn_id]
                if not allow_remote:
                    values = [g for g in values if not self.gates[g].remote]
                domains.append(values)
            limit = self.full_node_limit if allow_remote else CONTACT_NODE_LIMIT
            result = solve(domains, neighbors, cost=cost, node_limit=limit)
            self._count(result)
            if result.assignment is not None:
                return result.assignment
        return None

    def _count(self, result: SolveResult) -> None:
        self.stats["nodes"] += result.nodes
        self.stats["backtracks"] += result.backtracks
        self.stats["pruned"] += result.pruned

    def _greedy(
        self,
        active: list[GateTurn],
        neighbors: list[list[int]],
        fixed: dict[int, int],
    ) -> list[int]:
        """First fit in time order; -1 marks a turn that no gate can take right now."""
        cost = self._cost(active)
        plan = [-1] * len(active)
        for i, gate in fixed.items():
            plan[i] = gate
        starts = []
        for i, turn in enumerate(active):
            interval = turn.interval()
            assert interval is not None
            starts.append((interval.buffered_start, i))
        for _, i in sorted(starts):
            if plan[i] != -1:
                continue
            taken = {plan[u] for u in neighbors[i] if plan[u] != -1}
            options = [g for g in self._domain[active[i].turn_id] if g not in taken]
            if options:
                plan[i] = min(options, key=lambda g: (cost(i, g), g))
        return plan

    def _initial_plan(self, state: AirportState, now: int, bus: EventBus) -> list[Event]:
        active, neighbors = self._problem(state)
        plan = self._search(active, neighbors, {})
        holds: list[Event] = []
        if plan is None:
            plan = self._greedy(active, neighbors, {})
            holds = self._holds(active, plan, now)
        return self._apply(state, now, active, plan, assigning=True) + holds

    def _reconcile(self, state: AirportState, now: int, bus: EventBus) -> list[Event]:
        """Bring the plan back to zero conflicts with as few gate changes as possible."""
        active, neighbors = self._problem(state)
        before = {
            i: self._gate_index[self.assignment[t.turn_id]]
            for i, t in enumerate(active)
            if t.turn_id in self.assignment
        }
        fixed = {i: g for i, g in before.items() if active[i].locked(now)}
        cost = self._cost(active)

        start: list[int] = []
        for i, turn in enumerate(active):
            if i in before:
                start.append(before[i])
                continue
            options = self._domain[turn.turn_id]
            if not options:
                start.append(0)
                continue

            def key(g: int, i: int = i) -> tuple[int, int, int]:
                clash = sum(1 for u in neighbors[i] if u in before and before[u] == g)
                return (clash, cost(i, g), g)

            start.append(min(options, key=key))
        domains = [
            [start[i]] if i in fixed else self._domain[t.turn_id] for i, t in enumerate(active)
        ]
        if count_conflicts(start, neighbors) == 0 and len(before) == len(active):
            return []

        repaired = min_conflicts(
            domains,
            neighbors,
            start,
            [i in fixed for i in range(len(active))],
            bus.rng,
            cost,
            self.repair_steps,
        )
        self.stats["repairs"] += 1
        self.stats["repair_steps"] += repaired.steps
        plan = repaired.assignment
        holds: list[Event] = []
        if repaired.conflicts_left:
            self.stats["resolves"] += 1
            fresh = self._search(active, neighbors, fixed)
            if fresh is not None:
                plan = fresh
            else:
                plan = self._greedy(active, neighbors, fixed)
                holds = self._holds(active, plan, now)
        events = self._apply(state, now, active, plan, assigning=False)
        return events + holds

    def _holds(self, active: list[GateTurn], plan: list[int], now: int) -> list[Event]:
        """Hold aircraft that cannot be placed: delay them so a stand has time to free up."""
        events: list[Event] = []
        for i, turn in enumerate(active):
            if plan[i] != -1:
                continue
            leg = turn.holdable()
            if leg is None or self._held.get(leg.flight_id, 0) >= MAX_HOLD:
                continue
            if self._held_at.get(leg.flight_id) == now:
                continue
            self._held[leg.flight_id] = self._held.get(leg.flight_id, 0) + HOLD_STEP
            self._held_at[leg.flight_id] = now
            self.stats["holds"] += 1
            events.append(flight_delayed(now, leg.flight_id, HOLD_STEP, "gate hold"))
        return events

    def _apply(
        self,
        state: AirportState,
        now: int,
        active: list[GateTurn],
        plan: list[int],
        assigning: bool,
    ) -> list[Event]:
        """Write the plan into the state and return the matching events."""
        events: list[Event] = []
        self.last_moved = []
        for i, turn in enumerate(active):
            if plan[i] == -1:
                self.assignment.pop(turn.turn_id, None)
                for leg in turn.legs():
                    leg.gate_id = None
                continue
            new = self.gates[plan[i]].gate_id
            old = self.assignment.get(turn.turn_id)
            if old == new:
                continue
            self.assignment[turn.turn_id] = new
            for leg in turn.legs():
                leg.gate_id = new
                if old is None:
                    events.append(gate_assigned(now, leg.flight_id, new, turn.turn_id))
                else:
                    events.append(gate_changed(now, leg.flight_id, new, old))
            if old is not None:
                self.last_moved.append(turn.turn_id)
        return events

    # ---------------------------------------------------------------- conflicts

    def _clashes(self, state: AirportState) -> dict[str, list[GateTurn]]:
        """Gates holding turns that overlap, or turns with no gate (key ``""``)."""
        active, neighbors = self._problem(state)
        found: dict[str, list[GateTurn]] = {}
        for i, turn in enumerate(active):
            gate = self.assignment.get(turn.turn_id)
            if gate is None:
                found.setdefault("", []).append(turn)
                continue
            for u in neighbors[i]:
                if u > i and self.assignment.get(active[u].turn_id) == gate:
                    bucket = found.setdefault(gate, [])
                    for member in (turn, active[u]):
                        if member not in bucket:
                            bucket.append(member)
        return found

    def _announce_conflicts(self, state: AirportState, now: int) -> list[Event]:
        events: list[Event] = []
        for gate, members in self._clashes(state).items():
            flights = [leg.flight_id for t in members for leg in t.legs()]
            events.append(gate_conflict(now, gate, flights, [t.turn_id for t in members]))
        return events

    # ----------------------------------------------------------------- the rest

    def _cancelled(self, event: Event, state: AirportState) -> list[Event]:
        flight = state.flight(event.subject)
        flight.gate_id = None
        turn = self._turn_by_flight.get(event.subject)
        if turn is not None and not turn.legs():
            self.assignment.pop(turn.turn_id, None)
        return []

    def _predicted(self, event: Event) -> None:
        turn = self._turn_by_flight.get(event.subject)
        if turn is None:
            return
        probability = event.payload.get("probability", 0.0)
        risky = isinstance(probability, int | float) and probability >= AT_RISK_PROBABILITY
        if risky:
            self.at_risk.add(turn.turn_id)
        else:
            self.at_risk.discard(turn.turn_id)

    def _reject(self, reason: str) -> list[Event]:
        self.stats["rejected"] += 1
        self.rejections.append(reason)
        del self.rejections[:-KEPT_REJECTIONS]
        return []

    def _manual(self, event: Event, state: AirportState) -> list[Event]:
        """A dragged flight or an undo: check every constraint, then apply or refuse."""
        if event.payload.get("undo"):
            if self.undo_depth == 0:
                return self._reject("nothing to undo")
            turn_id, target = self.undo.pop()
            self.undo_depth -= 1
            turn = self._turn_by_id[turn_id]
            record = False
        else:
            turn_found = self._turn_by_flight.get(event.subject)
            target = str(event.payload.get("gate", ""))
            if turn_found is None:
                return self._reject(f"unknown flight {event.subject}")
            turn = turn_found
            record = True

        reason = self._check_move(state, turn, target)
        if reason:
            return self._reject(reason)
        old = self.assignment[turn.turn_id]
        if record:
            self.undo.push((turn.turn_id, old))
            self.undo_depth += 1
        self.assignment[turn.turn_id] = target
        self.last_moved = [turn.turn_id]
        # An undo is not another manual move: counting it made the tally climb
        # when the user took a move back.
        self.stats["manual_moves" if record else "undos"] += 1
        events = []
        for leg in turn.legs():
            leg.gate_id = target
            events.append(gate_changed(event.time, leg.flight_id, target, old, manual=True))
        return events

    def _check_move(self, state: AirportState, turn: GateTurn, target: str) -> str:
        """Why a move is not allowed, or an empty string if it is."""
        now = state.now
        if turn.finished(now) or turn.interval() is None:
            return f"{turn.turn_id} has already left"
        if turn.turn_id not in self.assignment:
            return f"{turn.turn_id} has no gate yet"
        if turn.locked(now):
            return f"{turn.turn_id} is already on its gate"
        index = self._gate_index.get(target)
        if index is None:
            return f"unknown gate {target}"
        gate = self.gates[index]
        if not gate.fits(turn.aircraft.size):
            return f"{turn.aircraft.type_code} does not fit {target}"
        if turn.requires_customs() and not gate.customs:
            return f"{target} has no customs"
        if self.assignment[turn.turn_id] == target:
            return f"{turn.turn_id} is already at {target}"
        mine = turn.interval()
        assert mine is not None
        for other in self.turns:
            if other is turn or self.assignment.get(other.turn_id) != target:
                continue
            theirs = other.interval()
            if theirs is not None and not other.finished(now) and mine.overlaps(theirs):
                return f"{target} is busy with {other.turn_id}"
        return ""
