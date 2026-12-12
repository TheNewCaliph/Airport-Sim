"""The rebooking service: who gets rebooked, onto what, and what the engine hears (M3).

When a flight is cancelled, every passenger on it needs a new route, and the
seats they take are gone for the passengers served after them. This module is
the part that keeps that honest.

How it works
------------
1. **Waiting passengers sit in our min-heap.** The most urgent is served first:
   cabin, then special assistance, then a tight connection, and finally the
   original departure time, so two equally urgent passengers are served in the
   order they were due to fly.
2. **Seats live in our hash table.** The ledger counts seats *sold*, and the
   free count is recomputed as ``capacity - sold`` after every booking, so it
   can never drift or go below zero. Each booking writes the new count back
   onto the flight, so the next search only sees seats that really exist.
3. **Routes are cached** by (origin, destination, ready time). A cached route is
   re-checked for seats before it is reused, and every cached route that uses a
   flight is dropped the moment that flight sells out.
4. **No route today?** The passenger goes on the waitlist and is flagged for the
   first flight tomorrow that can still reach their destination, found with a
   reachability check on our graph.
5. **Events go back to the engine**: one :class:`PaxRebooked` per booking, or a
   :class:`PaxWaitlisted` when nothing could be found.

A passenger part-way through a journey is handled by the same code: their
request starts from the airport they are sitting in, at the minute they are
free to board, not from where their trip began.

No ``dict``, ``set``, ``heapq`` or built-in sort is used here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from aom.core.heap import MinHeap
from aom.modules.rebooking.network import (
    MINUTES_PER_DAY,
    Route,
    RouteNetwork,
    ScheduledFlight,
    great_circle_km,
)
from aom.modules.rebooking.search import (
    DEFAULT_CONNECTION_PENALTY,
    DEFAULT_MIN_CONNECTION,
    RebookingProblem,
    RebookingRequest,
    SearchResult,
    get_algorithm,
)
from aom.modules.rebooking.table import Table

DEFAULT_ALGORITHM = "A*"
TIGHT_CONNECTION_MINUTES = 60  # spare time below this counts as a tight connection
RECENT_ROUTES = 20  # how many recent results the snapshot keeps

# Cabin ranking. Anything unrecognised is treated as economy.
_CABINS: tuple[tuple[str, int], ...] = (("first", 3), ("business", 2), ("premium", 1))

# Urgency weights, largest first: cabin beats assistance beats a tight connection.
_CABIN_WEIGHT = 100
_ASSISTANCE_WEIGHT = 50
_TIGHT_WEIGHT = 25


# --------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class StrandedPassenger:
    """One passenger who needs a new route.

    ``at_airport`` and ``ready`` are where they actually are and when they can
    next board, so a passenger stranded half-way through a connection is
    described the same way as one who never left home.
    """

    pnr: str
    at_airport: int
    dest: int
    ready: int
    original_departure: int
    original_arrival: int
    cabin: str = "economy"
    special_assistance: bool = False
    connection_minutes: int | None = None  # spare time at their connection, if any
    seats: int = 1

    def __post_init__(self) -> None:
        if self.seats < 1:
            raise ValueError("seats must be at least 1")

    @property
    def tight_connection(self) -> bool:
        """True if they were already connecting with little time to spare. O(1)."""
        return self.connection_minutes is not None and (
            self.connection_minutes <= TIGHT_CONNECTION_MINUTES
        )

    @property
    def urgency(self) -> int:
        """How urgently this passenger is rebooked; larger is served first. O(1)."""
        cabin = 0
        for name, rank in _CABINS:
            if self.cabin.strip().lower() == name:
                cabin = rank
                break
        return (
            cabin * _CABIN_WEIGHT
            + (_ASSISTANCE_WEIGHT if self.special_assistance else 0)
            + (_TIGHT_WEIGHT if self.tight_connection else 0)
        )

    def priority(self) -> tuple[int, int]:
        """Heap key: most urgent first, then the earliest original departure. O(1)."""
        return (-self.urgency, self.original_departure)


@dataclass(frozen=True, slots=True)
class PaxRebooked:
    """Event: this passenger has a new confirmed route."""

    time: int
    pnr: str
    flight_numbers: tuple[str, ...]
    flight_ids: tuple[int, ...]
    arrival: int
    lateness: int
    cost: float
    algorithm: str
    type: str = "PAX_REBOOKED"


@dataclass(frozen=True, slots=True)
class PaxWaitlisted:
    """Event: nothing could be booked, so the passenger is on the waitlist."""

    time: int
    pnr: str
    dest: int
    flagged_flight_id: int | None  # the first flight tomorrow that still reaches them
    flagged_flight_number: str | None
    reason: str
    type: str = "PAX_WAITLISTED"


Event = PaxRebooked | PaxWaitlisted


@dataclass(frozen=True, slots=True)
class WaitlistEntry:
    """A passenger with no route today, and the flight they are first in line for."""

    passenger: StrandedPassenger
    since: int
    flagged_flight_id: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class RouteSummary:
    """A finished rebooking, kept for the dashboard's recent-activity list."""

    pnr: str
    algorithm: str
    flight_numbers: tuple[str, ...]
    arrival: int | None
    lateness: int | None
    cost: float
    booked: bool


@dataclass(slots=True)
class AlgorithmStats:
    """Totals for one search algorithm, so the tab can compare them."""

    name: str
    runs: int = 0
    found: int = 0
    expanded: int = 0
    generated: int = 0
    seconds: float = 0.0
    total_cost: float = 0.0

    def record(self, result: SearchResult) -> None:
        """Fold one search result into the totals. O(1)."""
        self.runs += 1
        self.expanded += result.stats.expanded
        self.generated += result.stats.generated
        self.seconds += result.stats.seconds
        if result.found:
            self.found += 1
            self.total_cost += result.cost


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What the Rebooking tab draws each tick."""

    time: int
    algorithm: str
    waiting: tuple[tuple[str, int], ...]  # (pnr, urgency), most urgent first
    waitlisted: tuple[str, ...]
    recent: tuple[RouteSummary, ...]
    stats: tuple[AlgorithmStats, ...]
    cache_hits: int
    cache_misses: int
    seats_sold: int


# ----------------------------------------------------------------- seat ledger


class SeatLedger:
    """Seats sold per flight, held in our hash table.

    The free count is never decremented blindly: it is recomputed from
    ``capacity``, the seats that were already gone when the service started and
    the seats this service has sold. That is what keeps it from drifting or
    falling below zero.
    """

    __slots__ = ("_network", "_network_sold", "_sold")

    def __init__(self, network: RouteNetwork) -> None:
        """Start a ledger for ``network``, taking its current seats as the baseline. O(F).

        A flight that arrives already part-full keeps those seats sold: only the
        seats that were free when the service started are ours to give away.
        """
        self._network = network
        self._sold: Table[int, int] = Table()
        self._network_sold: Table[int, int] = Table()
        for flight in network.flights:
            self._network_sold.put(flight.flight_id, max(0, flight.capacity - flight.seats_free))

    def sold(self, flight_id: int) -> int:
        """Seats this service has sold on the flight. O(1) average."""
        return self._sold.get(flight_id) or 0

    def taken(self, flight_id: int) -> int:
        """Every seat gone: sold before the service started, plus ours. O(1) average."""
        return (self._network_sold.get(flight_id) or 0) + self.sold(flight_id)

    def free(self, flight_id: int) -> int:
        """Seats still available, never negative. O(1) average."""
        return max(0, self._network.flights[flight_id].seats_free)

    def can_seat(self, flight_id: int, seats: int) -> bool:
        """True if ``seats`` are still available on the flight. O(1) average."""
        return self.free(flight_id) >= seats

    def book(self, flight_id: int, seats: int) -> int:
        """Sell ``seats`` and return the seats left afterwards. O(1) average.

        Raises:
            ValueError: if the flight does not have that many seats left, which
                is the overbooking guard.
        """
        flight = self._network.flights[flight_id]
        if seats < 1:
            raise ValueError("a booking needs at least one seat")
        if flight.seats_free < seats:
            raise ValueError(
                f"flight {flight.number} has {flight.seats_free} seats, {seats} requested"
            )
        self._sold.put(flight_id, self.sold(flight_id) + seats)
        return self._recount(flight_id)

    def _recount(self, flight_id: int) -> int:
        """Recompute the flight's free seats from capacity and seats sold. O(1)."""
        flight = self._network.flights[flight_id]
        flight.seats_free = max(0, flight.capacity - self.taken(flight_id))
        return flight.seats_free

    def total_sold(self) -> int:
        """Seats sold across every flight. O(F)."""
        return sum(self.sold(f.flight_id) for f in self._network.flights)

    def check(self) -> None:
        """Assert the ledger and the flights still agree. O(F). For tests.

        Raises:
            AssertionError: if any flight is oversold or out of step.
        """
        for flight in self._network.flights:
            assert flight.seats_free >= 0, f"{flight.number} is oversold"
            assert flight.seats_free == max(0, flight.capacity - self.taken(flight.flight_id)), (
                f"{flight.number} seat count drifted from the ledger"
            )


# ----------------------------------------------------------------- route cache


class RouteCache:
    """Recent routes, keyed by (origin, destination, ready time).

    A cached route is only reused if its flights still have seats, and every
    route through a flight is forgotten as soon as that flight sells out.

    A forgotten route is overwritten with an empty tuple rather than deleted, so
    the cache needs nothing from the core hash table beyond ``put`` and ``get``.
    """

    __slots__ = ("_by_flight", "_routes", "hits", "misses")

    def __init__(self) -> None:
        """Create an empty cache. O(1)."""
        self._routes: Table[tuple[int, int, int], tuple[int, ...]] = Table()
        self._by_flight: Table[int, list[tuple[int, int, int]]] = Table()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[int, int, int]) -> tuple[int, ...] | None:
        """Cached flight ids for this request, or ``None``. O(1) average."""
        route = self._routes.get(key)
        if not route:  # missing, or dropped when one of its flights sold out
            self.misses += 1
            return None
        self.hits += 1
        return route

    def put(self, key: tuple[int, int, int], flight_ids: tuple[int, ...]) -> None:
        """Remember a route, indexed by every flight it uses. O(legs) average."""
        self._routes.put(key, flight_ids)
        for flight_id in flight_ids:
            keys = self._by_flight.get(flight_id)
            if keys is None:
                self._by_flight.put(flight_id, [key])
            elif key not in keys:
                keys.append(key)

    def drop_flight(self, flight_id: int) -> int:
        """Forget every cached route using this flight; returns how many. O(k) average."""
        keys = self._by_flight.get(flight_id)
        if not keys:
            return 0
        for key in keys:
            self._routes.put(key, ())
        self._by_flight.put(flight_id, [])
        return len(keys)

    def clear(self) -> None:
        """Forget everything. O(1)."""
        self._routes = Table()
        self._by_flight = Table()


# --------------------------------------------------------------------- service


class RebookingService:
    """Rebooks stranded passengers, most urgent first, without overbooking."""

    def __init__(
        self,
        network: RouteNetwork,
        *,
        algorithm: str = DEFAULT_ALGORITHM,
        min_connection: int | None = None,
        connection_penalty: int | None = None,
        use_cache: bool = True,
    ) -> None:
        """Set up the service over ``network``. O(F) for F flights.

        Raises:
            KeyError: if ``algorithm`` is not one of the searches on offer.
        """
        self.network = network
        self.ledger = SeatLedger(network)
        self.cache = RouteCache()
        self.use_cache = use_cache
        self._algorithm = ""
        self._search: Callable[[RebookingProblem], SearchResult] = get_algorithm(DEFAULT_ALGORITHM)
        self.set_algorithm(algorithm)
        self._min_connection = min_connection
        self._penalty = connection_penalty
        self._waiting: MinHeap[tuple[int, int], StrandedPassenger] = MinHeap()
        self._queued: Table[str, bool] = Table()  # pnr -> queued or already served
        self._served: Table[str, bool] = Table()
        self.waitlist: list[WaitlistEntry] = []
        self.recent: list[RouteSummary] = []
        self.cancelled: list[int] = []
        self._stats: list[AlgorithmStats] = []
        self._by_number: Table[str, list[int]] = Table()
        for flight in network.flights:
            ids = self._by_number.get(flight.number)
            if ids is None:
                self._by_number.put(flight.number, [flight.flight_id])
            else:
                ids.append(flight.flight_id)
        self._reaches: Table[int, list[bool]] = Table()

    # ------------------------------------------------------------- settings

    @property
    def algorithm(self) -> str:
        """Name of the search currently in use. O(1)."""
        return self._algorithm

    def set_algorithm(self, name: str) -> None:
        """Choose the search the Rebooking tab should use. O(1).

        Raises:
            KeyError: if no search has that name.
        """
        self._search = get_algorithm(name)
        self._algorithm = name.strip()

    def stats(self) -> tuple[AlgorithmStats, ...]:
        """Totals per algorithm used so far. O(number of algorithms used)."""
        return tuple(self._stats)

    # ------------------------------------------------------------- the queue

    def __len__(self) -> int:
        """How many passengers are waiting. O(1)."""
        return len(self._waiting)

    def enqueue(self, passenger: StrandedPassenger) -> bool:
        """Add a passenger to the waiting heap. O(log n).

        Returns False, changing nothing, if that booking is already queued or
        has already been served. This is the guard against booking anyone twice.
        """
        if self._queued.get(passenger.pnr) or self._served.get(passenger.pnr):
            return False
        if not 0 <= passenger.at_airport < len(self.network.airports):
            raise IndexError(f"airport {passenger.at_airport} out of range")
        if not 0 <= passenger.dest < len(self.network.airports):
            raise IndexError(f"airport {passenger.dest} out of range")
        self._queued.put(passenger.pnr, True)
        self._waiting.push(passenger.priority(), passenger)
        return True

    def peek(self) -> StrandedPassenger | None:
        """The passenger who would be served next, without serving them. O(1)."""
        return self._waiting.peek().item if self._waiting else None

    def waiting(self) -> tuple[tuple[str, int], ...]:
        """Everyone waiting, most urgent first, as ``(pnr, urgency)``. O(n log n)."""
        copy: MinHeap[tuple[int, int], StrandedPassenger] = MinHeap()
        for entry in self._heap_items():
            copy.push(entry.priority(), entry)
        order: list[tuple[str, int]] = []
        while copy:
            passenger = copy.pop().item
            order.append((passenger.pnr, passenger.urgency))
        return tuple(order)

    def _heap_items(self) -> list[StrandedPassenger]:
        """Everyone currently queued, in no particular order. O(n)."""
        drained: list[StrandedPassenger] = []
        while self._waiting:
            drained.append(self._waiting.pop().item)
        for passenger in drained:
            self._waiting.push(passenger.priority(), passenger)
        return drained

    # ------------------------------------------------------------ rebooking

    def cancel_flight(
        self, flight_number: str, now: int, passengers: list[StrandedPassenger]
    ) -> list[Event]:
        """Handle FLIGHT_CANCELLED: ban the flight, then rebook everyone on it.

        Bans every instance of ``flight_number`` departing on the same day as
        ``now``, so no search can route anyone back onto it, queues the
        passengers and serves them most urgent first.

        Returns one event per passenger: :class:`PaxRebooked` for each booking
        made, :class:`PaxWaitlisted` for anyone who could not be placed.

        Time O(P * (F log F + legs)) for P passengers.
        """
        self.ban_flight(flight_number, now)
        for passenger in passengers:
            self.enqueue(passenger)
        return self.run(now)

    def ban_flight(self, flight_number: str, now: int) -> list[int]:
        """Mark a flight unusable for the day containing ``now``. O(instances).

        Returns the flight ids banned, and clears any cached route through them.
        """
        ids = self._by_number.get(flight_number)
        if ids is None:
            raise KeyError(f"no flight numbered {flight_number!r}")
        day = now // MINUTES_PER_DAY
        banned: list[int] = []
        for flight_id in ids:
            if self.network.flights[flight_id].dep // MINUTES_PER_DAY != day:
                continue
            if flight_id not in self.cancelled:
                self.cancelled.append(flight_id)
            self.cache.drop_flight(flight_id)
            banned.append(flight_id)
        return banned

    def run(self, now: int) -> list[Event]:
        """Serve everyone waiting, most urgent first. O(n * search).

        Each passenger is served once: their seats are taken from the ledger
        before the next search runs, so nobody is given a seat twice.
        """
        events: list[Event] = []
        while self._waiting:
            events.append(self.serve_next(now))
        return events

    def serve_next(self, now: int) -> Event:
        """Rebook the most urgent waiting passenger. O(search + legs).

        Raises:
            IndexError: if nobody is waiting.
        """
        if not self._waiting:
            raise IndexError("nobody is waiting")
        passenger = self._waiting.pop().item
        self._served.put(passenger.pnr, True)
        route = self._find_route(passenger)
        if route is None:
            return self._waitlist(passenger, now, "no route found today")
        self._book(route, passenger.seats)
        flight_numbers = tuple(self.network.flights[i].number for i in route)
        arrival = self.network.flights[route[-1]].arr
        lateness = arrival - passenger.original_arrival
        cost = float((arrival - passenger.ready) + self._connection_penalty() * (len(route) - 1))
        self._remember(
            RouteSummary(
                passenger.pnr, self._algorithm, flight_numbers, arrival, lateness, cost, True
            )
        )
        return PaxRebooked(
            time=now,
            pnr=passenger.pnr,
            flight_numbers=flight_numbers,
            flight_ids=route,
            arrival=arrival,
            lateness=lateness,
            cost=cost,
            algorithm=self._algorithm,
        )

    def _find_route(self, passenger: StrandedPassenger) -> tuple[int, ...] | None:
        """A usable route for this passenger, from the cache or a fresh search."""
        key = (passenger.at_airport, passenger.dest, passenger.ready)
        if self.use_cache and passenger.seats == 1:
            cached = self.cache.get(key)
            if cached is not None and self._still_bookable(cached, passenger.seats):
                return cached
        result = self.search_for(passenger)
        if not result.found:
            return None
        route = tuple(f.flight_id for f in result.route)
        if self.use_cache and passenger.seats == 1:
            self.cache.put(key, route)
        return route

    def search_for(self, passenger: StrandedPassenger) -> SearchResult:
        """Run the selected search for one passenger and record its statistics.

        Does not book anything. Time O(F log F).
        """
        problem = self.problem_for(passenger)
        result = self._search(problem)
        self._record(result)
        return result

    def problem_for(self, passenger: StrandedPassenger) -> RebookingProblem:
        """The search problem for this passenger, starting where they are. O(F)."""
        request = RebookingRequest(
            pnr=passenger.pnr,
            origin=passenger.at_airport,
            dest=passenger.dest,
            ready=passenger.ready,
            original_arrival=passenger.original_arrival,
            seats=passenger.seats,
        )
        return RebookingProblem(
            self.network,
            request,
            min_connection=self._min_connection_minutes(),
            connection_penalty=self._connection_penalty(),
            cancelled=self.cancelled,
        )

    def _still_bookable(self, route: tuple[int, ...], seats: int) -> bool:
        """True if every flight on a cached route still has room. O(legs)."""
        return all(self.ledger.can_seat(i, seats) and i not in self.cancelled for i in route)

    def _book(self, route: tuple[int, ...], seats: int) -> None:
        """Take the seats, then forget cached routes through any flight now full."""
        for flight_id in route:
            if self.ledger.book(flight_id, seats) == 0:
                self.cache.drop_flight(flight_id)

    # ------------------------------------------------------------- waitlist

    def _waitlist(self, passenger: StrandedPassenger, now: int, reason: str) -> PaxWaitlisted:
        """Record a passenger with no route and flag the first flight tomorrow."""
        flight = self.first_flight_tomorrow(passenger, now)
        self.waitlist.append(
            WaitlistEntry(passenger, now, None if flight is None else flight.flight_id, reason)
        )
        self._remember(
            RouteSummary(passenger.pnr, self._algorithm, (), None, None, float("inf"), False)
        )
        return PaxWaitlisted(
            time=now,
            pnr=passenger.pnr,
            dest=passenger.dest,
            flagged_flight_id=None if flight is None else flight.flight_id,
            flagged_flight_number=None if flight is None else flight.number,
            reason=reason,
        )

    def first_flight_tomorrow(
        self, passenger: StrandedPassenger, now: int
    ) -> ScheduledFlight | None:
        """The first departure tomorrow that can still reach their destination.

        Seats are not checked: this is the flight the passenger is first in line
        for, not a booking. Reachability comes from a BFS on the route graph,
        computed once per airport and remembered.

        Time O(departures examined), plus O(A + R) the first time an airport is
        used as a starting point.
        """
        tomorrow = (now // MINUTES_PER_DAY + 1) * MINUTES_PER_DAY
        for flight in self.network.departures_from(passenger.at_airport, tomorrow):
            if flight.flight_id in self.cancelled:
                continue
            if flight.dest == passenger.dest or self._can_reach(flight.dest, passenger.dest):
                return flight
        return None

    def _can_reach(self, origin: int, dest: int) -> bool:
        """True if any sequence of routes joins the two airports. O(1) after the first call."""
        reach = self._reaches.get(origin)
        if reach is None:
            distances = self.network.graph.bfs(origin).dist
            reach = [d != -1 for d in distances]
            self._reaches.put(origin, reach)
        return reach[dest]

    # ------------------------------------------------------------- snapshot

    def snapshot(self, now: int) -> Snapshot:
        """A frozen view for the dashboard's Rebooking tab. O(n log n + F)."""
        return Snapshot(
            time=now,
            algorithm=self._algorithm,
            waiting=self.waiting(),
            waitlisted=tuple(entry.passenger.pnr for entry in self.waitlist),
            recent=tuple(self.recent),
            stats=self.stats(),
            cache_hits=self.cache.hits,
            cache_misses=self.cache.misses,
            seats_sold=self.ledger.total_sold(),
        )

    # ------------------------------------------------------------ internals

    def _min_connection_minutes(self) -> int:
        """Minimum connection time in force, the module default unless overridden. O(1)."""
        return DEFAULT_MIN_CONNECTION if self._min_connection is None else self._min_connection

    def _connection_penalty(self) -> int:
        """Cost added per extra connection, the module default unless overridden. O(1)."""
        return DEFAULT_CONNECTION_PENALTY if self._penalty is None else self._penalty

    def _record(self, result: SearchResult) -> None:
        """Fold a search result into this algorithm's totals. O(algorithms)."""
        for stats in self._stats:
            if stats.name == result.algorithm:
                stats.record(result)
                return
        fresh = AlgorithmStats(result.algorithm)
        fresh.record(result)
        self._stats.append(fresh)

    def _remember(self, summary: RouteSummary) -> None:
        """Keep the most recent results for the dashboard. O(1) amortised."""
        self.recent.append(summary)
        if len(self.recent) > RECENT_ROUTES:
            self.recent.pop(0)


# ------------------------------------------------- joining the home airport in


def join_home_departures(
    network: RouteNetwork, departures: list[ScheduledFlight], *, block_overhead: int = 35
) -> RouteNetwork:
    """Add the home airport's own departures to the route network.

    The simulated airport's flights carry live seat counts, so rebooking can put
    a passenger on one of them just like any regional flight. Any route they fly
    that the regional network does not already have is added, with its real
    great-circle distance and the flight's own duration as the block time.

    Flight ids are handed out afresh across the combined timetable, because a
    :class:`RouteNetwork` identifies a flight by its position.

    Time O(F + D) for F existing flights and D new departures.

    Raises:
        IndexError: if a departure names an airport the network does not have.
    """
    count = len(network.airports)
    flights = [
        ScheduledFlight(
            i, f.number, f.airline, f.origin, f.dest, f.dep, f.arr, f.capacity, f.seats_free
        )
        for i, f in enumerate(network.flights)
    ]
    routes = list(network.routes)
    for departure in departures:
        if not (0 <= departure.origin < count and 0 <= departure.dest < count):
            raise IndexError(f"flight {departure.number} names an unknown airport")
        if departure.origin == departure.dest:
            raise ValueError(f"flight {departure.number} starts and ends at the same airport")
        flights.append(
            ScheduledFlight(
                len(flights),
                departure.number,
                departure.airline,
                departure.origin,
                departure.dest,
                departure.dep,
                departure.arr,
                departure.capacity,
                departure.seats_free,
            )
        )
        if not any(r.origin == departure.origin and r.dest == departure.dest for r in routes):
            a, b = network.airports[departure.origin], network.airports[departure.dest]
            km = great_circle_km(a.lat, a.lon, b.lat, b.lon)
            block = max(departure.arr - departure.dep, block_overhead)
            routes.append(Route(departure.origin, departure.dest, km, block))
    return RouteNetwork(list(network.airports), routes, flights)
