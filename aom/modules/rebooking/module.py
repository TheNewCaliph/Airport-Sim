"""M3 as an engine module: rebooks passengers when a flight is cancelled.

Event flow (Project Scope 4.4):

* SCHEDULE_LOADED   build the route network: the regional timetable plus this
                    airport's own flights, each with its real number of free seats
* FLIGHT_CANCELLED  ban the flight, queue every passenger on it in the priority
                    heap and rebook them most urgent first with the chosen search
                    (A* by default). Emit one PAX_REBOOKED per passenger; a
                    passenger with no route today gets ``overnight: true`` and the
                    first flight tomorrow they are in line for.

The search, the seat ledger, the cache and the heap are Rabeet's
:class:`RebookingService`; this class only translates between the airport's
state and that service. Rebooking plans against the published timetable: a
flight that is later delayed keeps its scheduled time in the network.
"""

from __future__ import annotations

from aom.engine.bus import EventBus
from aom.model.entities import Direction, Event, EventType, Flight, FlightStatus
from aom.model.state import AirportState
from aom.modules.rebooking.network import (
    Airport,
    NetworkConfig,
    RouteNetwork,
    ScheduledFlight,
    generate_network,
)
from aom.modules.rebooking.search import algorithm_names
from aom.modules.rebooking.service import (
    DEFAULT_ALGORITHM,
    PaxRebooked,
    PaxWaitlisted,
    RebookingService,
    StrandedPassenger,
    join_home_departures,
)
from aom.modules.rebooking.service import Event as ServiceEvent

RE_CHECK_IN = 30  # minutes before a stranded passenger can board another flight
_FINISHED = (FlightStatus.DEPARTED, FlightStatus.ARRIVED, FlightStatus.CANCELLED)

# Airports the home airport serves that the regional network does not list.
# (code, city, country, latitude, longitude)
_EXTRA_AIRPORTS: tuple[tuple[str, str, str, float, float], ...] = (
    ("LYP", "Faisalabad", "Pakistan", 31.365, 72.995),
    ("MCT", "Muscat", "Oman", 23.593, 58.284),
    ("MUX", "Multan", "Pakistan", 30.203, 71.419),
    ("PEW", "Peshawar", "Pakistan", 33.994, 71.515),
    ("SHJ", "Sharjah", "United Arab Emirates", 25.329, 55.517),
    ("SKT", "Sialkot", "Pakistan", 32.535, 74.364),
    ("UET", "Quetta", "Pakistan", 30.251, 66.938),
)


def with_airports(network: RouteNetwork, codes: list[str]) -> RouteNetwork:
    """The network plus any of ``codes`` it lacks (from the extra table). O(A + R + F)."""
    known = {a.code for a in network.airports}
    extra = [
        Airport(code, city, country, lat, lon, "PK", False)
        for code, city, country, lat, lon in _EXTRA_AIRPORTS
        if code in codes and code not in known
    ]
    if not extra:
        return network
    return RouteNetwork([*network.airports, *extra], list(network.routes), list(network.flights))


def without_airport(network: RouteNetwork, code: str) -> RouteNetwork:
    """The network minus every timetabled flight touching ``code``, flights renumbered. O(F)."""
    home = network.airport_id(code)
    kept: list[ScheduledFlight] = []
    for f in network.flights:
        if f.origin == home or f.dest == home:
            continue
        kept.append(
            ScheduledFlight(
                len(kept),
                f.number,
                f.airline,
                f.origin,
                f.dest,
                f.dep,
                f.arr,
                f.capacity,
                f.seats_free,
            )
        )
    return RouteNetwork(list(network.airports), list(network.routes), kept)


class _Service(RebookingService):
    """The service, plus a way to rebook a passenger whose new flight is cancelled too."""

    def release(self, pnr: str) -> None:
        """Forget that ``pnr`` was served so they can be queued again. O(1)."""
        self._queued.put(pnr, False)
        self._served.put(pnr, False)


class RebookingModule:
    """Rebooking for passengers of cancelled flights."""

    name = "rebooking"
    subscribes: tuple[EventType, ...] = (EventType.SCHEDULE_LOADED, EventType.FLIGHT_CANCELLED)

    def __init__(self, algorithm: str = DEFAULT_ALGORITHM) -> None:
        self.algorithm = algorithm
        self.service: _Service | None = None
        self.network: RouteNetwork | None = None
        self.home = -1
        self.loaded = False
        self.rebooked = 0
        self.overnight = 0
        self.cancellations: list[dict[str, object]] = []
        self._network_id: dict[str, int] = {}  # sim flight id -> network flight id
        self._sim_id: dict[int, str] = {}  # network flight id -> sim flight id
        # pnr -> home-airport flights on the route they were last rebooked onto
        self._route_of: dict[str, tuple[str, ...]] = {}
        self._view: dict[str, object] | None = None
        self._last_stranded: list[StrandedPassenger] = []
        self.comparison: list[dict[str, object]] = []
        self._view_version = -1

    # ------------------------------------------------------------------ set-up

    def set_algorithm(self, name: str) -> None:
        """Choose the search for the next rebooking (BFS, DFS, IDS, UCS, Greedy, A*). O(1).

        Raises:
            KeyError: if the name is not one of the algorithms.
        """
        if self.service is not None:
            self.service.set_algorithm(name)
        else:
            algorithm_names()  # keep the import honest; validated when the service exists
        self.algorithm = name

    def _load(self, state: AirportState) -> None:
        if self.loaded:
            return
        seed = state.seed if state.seed is not None else 0
        codes: list[str] = []
        for flight in state.flights:
            for code in (flight.origin, flight.destination):
                if code not in codes:
                    codes.append(code)
        network = generate_network(NetworkConfig(seed=seed, days=2))
        network = with_airports(network, codes)
        network = without_airport(network, state.code)
        home_flights: list[ScheduledFlight] = []
        sim_ids: list[str] = []
        for flight in state.flights:
            if flight.status in _FINISHED:
                continue
            try:
                origin = network.airport_id(flight.origin)
                dest = network.airport_id(flight.destination)
            except KeyError:
                continue  # an airport the network does not know: not offered for rebooking
            home_flights.append(
                ScheduledFlight(
                    0,
                    flight.flight_id,
                    flight.airline,
                    origin,
                    dest,
                    flight.sched_dep,
                    flight.sched_arr,
                    flight.capacity,
                    max(0, flight.capacity - len(flight.manifest)),
                )
            )
            sim_ids.append(flight.flight_id)
        first = len(network.flights)
        self.network = join_home_departures(network, home_flights)
        for offset, flight_id in enumerate(sim_ids):
            self._network_id[flight_id] = first + offset
            self._sim_id[first + offset] = flight_id
        self.home = self.network.airport_id(state.code)
        self.service = _Service(self.network, algorithm=self.algorithm)
        self.loaded = True

    # ------------------------------------------------------------------ events

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> list[Event]:
        """Handle one event. O(P * search) for the P passengers of a cancelled flight."""
        self._load(state)
        if event.type is EventType.FLIGHT_CANCELLED:
            return self._cancelled(event, state)
        return []

    def _cancelled(self, event: Event, state: AirportState) -> list[Event]:
        assert self.service is not None
        flight = state.flight(event.subject)
        net_id = self._network_id.get(flight.flight_id)
        if net_id is None:
            return []
        if net_id not in self.service.cancelled:
            self.service.cancelled.append(net_id)
        self.service.cache.drop_flight(net_id)
        stranded = []
        for pnr in flight.manifest:
            if not self._needs_rebooking(pnr, flight.flight_id):
                continue
            passenger = self._stranded(pnr, flight, event.time, state)
            if passenger is not None:
                stranded.append(passenger)
        if stranded:
            self._last_stranded = stranded
        queued = 0
        for passenger in stranded:
            queued += 1 if self.service.enqueue(passenger) else 0
        results = self.service.run(event.time)
        out: list[Event] = []
        placed = 0
        for result in results:
            if isinstance(result, PaxRebooked):
                placed += 1
                self._add_to_manifests(result, state)
            else:
                self._route_of[result.pnr] = ()
            out.append(self._to_event(result, flight.flight_id))
        self.rebooked += placed
        self.overnight += len(results) - placed
        self.cancellations.append(
            {
                "flight": flight.flight_id,
                "time": event.time,
                "passengers": queued,
                "rebooked": placed,
                "overnight": len(results) - placed,
                "algorithm": self.service.algorithm,
            }
        )
        return out

    def _stranded(
        self, pnr: str, cancelled: Flight, now: int, state: AirportState
    ) -> StrandedPassenger | None:
        assert self.network is not None
        passenger = state.passenger(pnr)
        ready = now + RE_CHECK_IN
        if cancelled.direction is Direction.DEPARTURE:
            where = self.home
            if len(passenger.itinerary) > 1:
                inbound = state.flight(passenger.itinerary[0])
                if inbound.status is not FlightStatus.ARRIVED and inbound.status is not (
                    FlightStatus.CANCELLED
                ):
                    ready = max(ready, inbound.est_arr + passenger.min_connection)
        else:
            try:
                where = self.network.airport_id(cancelled.origin)
            except KeyError:
                return None
        goal = cancelled.destination if cancelled.direction is Direction.DEPARTURE else None
        try:
            dest = self.network.airport_id(passenger.destination)
        except KeyError:
            if goal is None:
                return None
            try:
                dest = self.network.airport_id(goal)
            except KeyError:
                return None
        if dest == where:
            return None  # already where they are going
        spare = None
        if len(passenger.itinerary) > 1:
            other = state.flight(passenger.itinerary[0])
            spare = max(0, cancelled.est_dep - other.est_arr)
        return StrandedPassenger(
            pnr=pnr,
            at_airport=where,
            dest=dest,
            ready=ready,
            original_departure=cancelled.sched_dep,
            original_arrival=cancelled.sched_arr,
            cabin=passenger.fare_class.value,
            special_assistance=passenger.special_assistance,
            connection_minutes=spare if cancelled.direction is Direction.DEPARTURE else None,
        )

    def _needs_rebooking(self, pnr: str, flight_id: str) -> bool:
        """True unless this passenger was already moved off ``flight_id``. O(legs).

        A passenger rebooked earlier is only rebooked again if the flight they
        were moved onto is the one now cancelled. The service remembers everyone
        it has served, so that passenger is released from its memory first.
        """
        route = self._route_of.get(pnr)
        if route is None:
            return True
        if flight_id not in route:
            return False
        assert self.service is not None
        self.service.release(pnr)
        return True

    def _add_to_manifests(self, result: PaxRebooked, state: AirportState) -> None:
        home_legs = []
        for net_id in result.flight_ids:
            sim_id = self._sim_id.get(net_id)
            if sim_id is not None:
                state.flight(sim_id).manifest.append(result.pnr)
                home_legs.append(sim_id)
        self._route_of[result.pnr] = tuple(home_legs)

    def _to_event(self, result: ServiceEvent, cancelled_id: str) -> Event:
        if isinstance(result, PaxWaitlisted):
            return Event(
                result.time,
                EventType.PAX_REBOOKED,
                result.pnr,
                "overnight",
                {
                    "pnr": result.pnr,
                    "overnight": True,
                    "flagged_flight": result.flagged_flight_number,
                    "reason": result.reason,
                    "cancelled": cancelled_id,
                },
            )
        return Event(
            result.time,
            EventType.PAX_REBOOKED,
            result.pnr,
            result.algorithm,
            {
                "pnr": result.pnr,
                "overnight": False,
                "flights": list(result.flight_numbers),
                "flight_ids": list(result.flight_ids),
                "arrival": result.arrival,
                "lateness": result.lateness,
                "cost": result.cost,
                "algorithm": result.algorithm,
                "cancelled": cancelled_id,
            },
        )

    # ------------------------------------------------------------- comparison

    def compare_algorithms(self, limit: int = 25) -> list[dict[str, object]]:
        """Re-run every search on the last cancellation's first passengers, booking nothing.

        Shows the trade-off on a real workload: nodes expanded, cost found and
        legs, per algorithm. O(algorithms * limit * search).
        """
        from aom.modules.rebooking.search import get_algorithm

        assert self.service is not None
        sample = self._last_stranded[:limit]
        rows: list[dict[str, object]] = []
        for name in algorithm_names():
            search = get_algorithm(name)
            expanded = generated = found = legs = 0
            cost = 0.0
            for passenger in sample:
                result = search(self.service.problem_for(passenger))
                expanded += result.stats.expanded
                generated += result.stats.generated
                if result.found:
                    found += 1
                    cost += result.cost
                    legs += result.legs
            rows.append(
                {
                    "algorithm": name,
                    "passengers": len(sample),
                    "found": found,
                    "expanded": expanded,
                    "generated": generated,
                    "mean_cost": round(cost / found, 1) if found else None,
                    "mean_legs": round(legs / found, 2) if found else None,
                }
            )
        self.comparison = rows
        self._view = None
        return rows

    # ---------------------------------------------------------------- snapshot

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """What the Rebooking tab draws. Timings are left out so run logs stay identical.

        Rebuilt only after a cancellation changes something: O(1) on a quiet
        tick, O(F) otherwise.
        """
        self._load(state)
        assert self.service is not None
        if (
            self._view is None
            or self._view_version != len(self.cancellations)
            or self._view.get("algorithm") != self.service.algorithm
        ):
            self._view = self._build_view(state)
            self._view_version = len(self.cancellations)
        return self._view

    def _build_view(self, state: AirportState) -> dict[str, object]:
        assert self.service is not None
        view = self.service.snapshot(state.now)
        return {
            "algorithm": view.algorithm,
            "algorithms": algorithm_names(),
            "waiting": len(view.waiting),
            "rebooked": self.rebooked,
            "overnight": self.overnight,
            "recent": [
                {
                    "pnr": r.pnr,
                    "algorithm": r.algorithm,
                    "flights": list(r.flight_numbers),
                    "arrival": r.arrival,
                    "lateness": r.lateness,
                    "booked": r.booked,
                }
                for r in view.recent
            ],
            "stats": [
                {
                    "name": s.name,
                    "runs": s.runs,
                    "found": s.found,
                    "expanded": s.expanded,
                    "generated": s.generated,
                    "total_cost": s.total_cost,
                }
                for s in view.stats
            ],
            "cache": {"hits": view.cache_hits, "misses": view.cache_misses},
            "seats_sold": view.seats_sold,
            "cancellations": list(self.cancellations),
            "comparison": list(self.comparison),
        }
