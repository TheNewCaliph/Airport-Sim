"""M6 as an engine module: passengers flow through check-in, security and boarding.

Event flow (Project Scope 4.4):

* SCHEDULE_LOADED   every departing passenger gets a terminal arrival time from
                    the profile (transfer passengers enter security after their
                    inbound flight lands); the staffing plans for security lanes
                    and check-in counters are optimised by simulated annealing
* TICK              the queues advance one minute
* DEPARTURE         passengers at the gate board; anyone still queuing missed it
* FLIGHT_DELAYED    boarding closes later; transfer passengers' inbound delays
                    push back when they reach security
* FLIGHT_CANCELLED  the flight's passengers leave the terminal
* PAX_REBOOKED      a passenger moved onto one of our departures re-enters at security
* GATE_ASSIGNED, GATE_CHANGED  the gate shown for each boarding queue
* WEATHER_CHANGED   a storm makes passengers arrive later, and the lane plan is
                    re-optimised from the current hour
"""

from __future__ import annotations

import random

from aom.core.hash_table import HashTable
from aom.engine.bus import EventBus
from aom.model.entities import Direction, Event, EventType, Flight, FlightStatus
from aom.model.state import AirportState
from aom.modules.terminal.journey import CHECK_IN, SECURITY, STATE_NAMES, arrival_offset
from aom.modules.terminal.queues import HOURS, TerminalConfig, TerminalSim, Traveller
from aom.modules.terminal.staffing import (
    Plan,
    SearchResult,
    StaffingProblem,
    anneal,
)

TRANSFER_MINUTES = 20  # from landing to the transfer security checkpoint
CHECK_IN_ALLOWANCE = 4.0  # minutes the planner assumes check-in takes
ITERATIONS = 500
_FINISHED = (FlightStatus.DEPARTED, FlightStatus.CANCELLED)


class TerminalModule:
    """Passenger flow and staffing for the home airport's terminal."""

    name = "terminal"
    subscribes: tuple[EventType, ...] = (
        EventType.SCHEDULE_LOADED,
        EventType.TICK,
        EventType.DEPARTURE,
        EventType.FLIGHT_DELAYED,
        EventType.FLIGHT_CANCELLED,
        EventType.PAX_REBOOKED,
        EventType.GATE_ASSIGNED,
        EventType.GATE_CHANGED,
        EventType.WEATHER_CHANGED,
    )

    def __init__(self, config: TerminalConfig | None = None, iterations: int = ITERATIONS) -> None:
        self.config = config or TerminalConfig()
        self.iterations = iterations
        self.sim: TerminalSim | None = None
        self.rng = random.Random(0)
        self.gates: HashTable[str, str] = HashTable()
        self.storm_hours: list[int] = []
        self.lane_search: SearchResult | None = None
        self.counter_search: SearchResult | None = None
        self.alerts: list[str] = []
        self.manual: list[tuple[int, int]] = []  # (hour, lanes) set by hand
        self._transfers: HashTable[str, list[Traveller]] = HashTable()  # inbound flight -> pax
        self.loaded = False

    # ------------------------------------------------------------------ set-up

    def _load(self, state: AirportState) -> None:
        if self.loaded:
            return
        seed = state.seed if state.seed is not None else 0
        self.rng = random.Random(f"{seed}:terminal")
        self.sim = TerminalSim(self.config, random.Random(f"{seed}:queues"))
        for passenger in state.passengers:
            last = state.flight(passenger.itinerary[-1])
            if last.direction is not Direction.DEPARTURE or last.status in _FINISHED:
                continue
            close = last.est_dep - self.config.closes_before
            if passenger.is_connecting:
                inbound = state.flight(passenger.itinerary[0])
                traveller = Traveller(
                    passenger.pnr,
                    last.flight_id,
                    close,
                    passenger.is_business,
                    float(inbound.est_arr + TRANSFER_MINUTES),
                    start=SECURITY,
                    state=SECURITY,
                )
                self._transfer_list(inbound.flight_id).append(traveller)
            else:
                offset = arrival_offset(self.rng, self.config.journey)
                traveller = Traveller(
                    passenger.pnr,
                    last.flight_id,
                    close,
                    passenger.is_business,
                    float(last.est_dep) - offset,
                )
            self.sim.add(traveller)
        self.optimise(0)
        self.loaded = True

    def _transfer_list(self, flight_id: str) -> list[Traveller]:
        if flight_id not in self._transfers:
            self._transfers.put(flight_id, [])
        return self._transfers.get(flight_id)

    # ---------------------------------------------------------------- staffing

    def problems(self) -> tuple[StaffingProblem, StaffingProblem]:
        """The security and check-in planning problems from today's expected arrivals. O(P)."""
        assert self.sim is not None
        to_security: list[tuple[float, int]] = []
        to_check_in: list[tuple[float, int]] = []
        p_check_in = self.config.journey.p_check_in
        for group in self.sim.by_flight.values():
            for t in group:
                if t.done:
                    continue
                if t.start == SECURITY:
                    to_security.append((t.arrive, t.close))
                    continue
                # Planning uses the expected share at check-in, spread evenly by rounding.
                if len(to_check_in) < p_check_in * (len(to_check_in) + len(to_security) + 1):
                    to_check_in.append((t.arrive, t.close))
                    to_security.append((t.arrive + CHECK_IN_ALLOWANCE, t.close))
                else:
                    to_security.append((t.arrive, t.close))
        lo, hi = self.config.security_minutes
        lane_rate = 2.0 / (lo + hi)
        lo, hi = self.config.check_in_minutes
        counter_rate = 2.0 / (lo + hi)
        security = StaffingProblem.from_passengers(
            to_security, lane_rate, low=1, high=self.config.max_lanes
        )
        check_in = StaffingProblem.from_passengers(
            to_check_in,
            counter_rate,
            low=2,
            high=self.config.max_counters,
            server_cost=150.0,
        )
        return security, check_in

    def optimise(self, now: int) -> None:
        """Re-plan lanes and counters by annealing, keeping past hours. O(iterations * day)."""
        assert self.sim is not None
        security, check_in = self.problems()
        hour = min(now // 60, HOURS - 1)
        lanes_start: Plan = tuple(self.sim.lane_plan) if now else security.demand_plan()
        counters_start: Plan = tuple(self.sim.counter_plan) if now else check_in.demand_plan()
        self.lane_search = anneal(security, lanes_start, self.rng, self.iterations, from_hour=hour)
        self.counter_search = anneal(
            check_in, counters_start, self.rng, self.iterations, from_hour=hour
        )
        self.sim.lane_plan = list(self.lane_search.plan)
        self.sim.counter_plan = list(self.counter_search.plan)
        for h, lanes in self.manual:
            if h >= hour:
                self.sim.lane_plan[h] = lanes
        self.alerts = []
        points = self.lane_search.outcome.checkpoints
        for h in range(hour, HOURS):
            later = points[h + 1].missed if h + 1 < HOURS else self.lane_search.outcome.missed
            lost = later - points[h].missed
            if self.sim.lane_plan[h] == self.config.max_lanes and lost >= 1:
                self.alerts.append(
                    f"{h:02d}:00 all {self.config.max_lanes} lanes open, "
                    f"about {round(lost)} passengers may still miss flights"
                )

    def set_lanes(self, hour: int, lanes: int) -> None:
        """Open or close security lanes by hand for one hour. O(1)."""
        assert self.sim is not None
        if not 0 <= hour < HOURS:
            raise ValueError("hour must be 0-23")
        if not 1 <= lanes <= self.config.max_lanes:
            raise ValueError(f"lanes must be 1-{self.config.max_lanes}")
        self.sim.lane_plan[hour] = lanes
        self.manual.append((hour, lanes))

    # ------------------------------------------------------------------ events

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> list[Event]:
        """Handle one event. O(k log n) per tick for k queue changes; O(p) per flight event."""
        self._load(state)
        sim = self.sim
        assert sim is not None
        kind = event.type
        if kind is EventType.TICK:
            sim.advance(event.time + 1)
        elif kind is EventType.DEPARTURE:
            sim.advance(event.time)
            sim.depart(event.subject)
        elif kind is EventType.FLIGHT_CANCELLED:
            sim.cancel(event.subject)
        elif kind is EventType.FLIGHT_DELAYED:
            self._delayed(state.flight(event.subject))
        elif kind is EventType.PAX_REBOOKED:
            self._rebooked(event, state)
        elif kind in (EventType.GATE_ASSIGNED, EventType.GATE_CHANGED):
            self.gates.put(event.subject, str(event.payload.get("gate", "")))
        elif kind is EventType.WEATHER_CHANGED:
            self._weather(event)
        return []

    def _delayed(self, flight: Flight) -> None:
        assert self.sim is not None
        if flight.direction is Direction.DEPARTURE:
            self.sim.delay(flight.flight_id, flight.est_dep - self.config.closes_before)
            return
        if flight.flight_id in self._transfers:
            for traveller in self._transfers.get(flight.flight_id):
                self.sim.reschedule(traveller, float(flight.est_arr + TRANSFER_MINUTES))

    def _rebooked(self, event: Event, state: AirportState) -> None:
        assert self.sim is not None
        if event.payload.get("overnight"):
            return
        flights = event.payload.get("flights")
        if not isinstance(flights, list):
            return
        pnr = str(event.payload.get("pnr", event.subject))
        passenger = state.passenger(pnr)
        for flight_id in flights:
            try:
                flight = state.flight(str(flight_id))
            except KeyError:
                continue
            if flight.direction is not Direction.DEPARTURE or flight.status in _FINISHED:
                continue
            self.sim.add(
                Traveller(
                    pnr,
                    flight.flight_id,
                    flight.est_dep - self.config.closes_before,
                    passenger.is_business,
                    float(event.time),
                    start=SECURITY,
                    state=SECURITY,
                )
            )

    def _weather(self, event: Event) -> None:
        assert self.sim is not None
        if event.detail != "storm" or event.payload.get("source") != "world":
            return
        hour = event.payload.get("hour")
        if not isinstance(hour, int) or hour in self.storm_hours:
            return
        self.storm_hours.append(hour)
        shift = float(self.config.journey.storm_shift)
        start, end = hour * 60, hour * 60 + 60
        for group in self.sim.by_flight.values():
            for traveller in group:
                if traveller.start != SECURITY and start <= traveller.arrive < end:
                    self.sim.reschedule(traveller, traveller.arrive + shift)
        self.optimise(event.time)

    # ---------------------------------------------------------------- snapshot

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """Queues, waits, plans and alerts for the Terminal tab. O(n)."""
        self._load(state)
        sim = self.sim
        assert sim is not None
        counters, lanes, priority, overflow = sim.queue_lengths()
        now = state.now
        risk = sim.at_risk(now)
        search = self.lane_search
        counter_search = self.counter_search
        length, rate, wait = sim.little()
        return {
            "counters": counters[: sim.open_counters(now)],
            "lanes": lanes,
            "open_lanes": sim.open_lanes(now),
            "priority_lane": priority,
            "overflow": overflow,
            "states": {STATE_NAMES[i]: sim.counts[i] for i in range(len(STATE_NAMES))},
            "avg_wait_check_in": round(sim.sum_wait_check_in / sim.served_check_in, 2)
            if sim.served_check_in
            else 0.0,
            "avg_wait_security": round(sim.sum_wait_security / sim.served_security, 2)
            if sim.served_security
            else 0.0,
            "lane_plan": list(sim.lane_plan),
            "counter_plan": list(sim.counter_plan),
            "plan_cost": None if search is None else round(search.outcome.cost, 1),
            "planned_missed": None if search is None else round(search.outcome.missed, 1),
            "counter_cost": None
            if counter_search is None
            else round(counter_search.outcome.cost, 1),
            "at_risk": len(risk),
            "alerts": list(self.alerts),
            "little": {"L": round(length, 3), "lambda": round(rate, 3), "W": round(wait, 3)},
            "in_check_in": sim.counts[CHECK_IN],
        }
