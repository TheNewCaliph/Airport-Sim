"""Time-dependent rebooking search problem, with BFS and DFS (M3).

A passenger is stranded at an airport at some minute (their flight was
cancelled) and must reach their destination. The network is a timetable, so
a flight only exists at one moment: a passenger ready at 17:00 cannot take a
flight that left at 16:30.

The search problem
------------------
* **State:** ``(airport, ready)``: where the passenger is and the earliest
  minute they can board again.
* **Move:** any later flight from that airport with enough free seats that
  has not been cancelled. It leads to ``(flight.dest, flight.arr + MCT)``,
  where MCT is the minimum connection time.
* **Goal:** the passenger's final airport.
* **Cost:** the time from being ready to arriving, waiting included, plus a
  penalty for every extra connection. Compared with "minutes late against the
  original plan, plus the same penalty", this differs only by a constant per
  passenger (their original lateness baseline), so both rank routes
  identically; this form is additive and never negative, which uniform-cost
  search and A* need. :attr:`SearchResult.lateness` reports the version
  measured against the original plan.

Why a list can serve as the visited table
-----------------------------------------
After taking a flight, the state ``(airport, ready)`` and the cost so far are
fixed by that flight alone (the airport is its destination and the ready time
is its arrival plus MCT). A flight id therefore names a state, and visited
marking is a list of booleans indexed by flight id. The start state gets one
extra slot at the end.

Searches only read seat counts; reserving seats is a separate step.

No ``dict``, ``set``, ``heapq`` or built-in sort is used here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

from aom.core.heap import HeapEntry, MinHeap
from aom.core.queues import Queue
from aom.core.stack import Stack
from aom.modules.rebooking.heuristics import Heuristic, haversine_heuristic
from aom.modules.rebooking.network import RouteNetwork, ScheduledFlight, clock
from aom.modules.rebooking.table import Table

DEFAULT_MIN_CONNECTION = 45  # minutes needed to change planes
DEFAULT_CONNECTION_PENALTY = 30  # cost units per extra connection


# --------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class RebookingRequest:
    """One stranded booking that needs a new route."""

    pnr: str
    origin: int  # airport where the passenger is stranded
    dest: int  # final airport
    ready: int  # earliest minute they can board (the cancellation time)
    original_arrival: int  # when they were due to arrive; the lateness baseline
    seats: int = 1  # party size

    def __post_init__(self) -> None:
        if self.origin == self.dest:
            raise ValueError("origin and destination must differ")
        if self.seats < 1:
            raise ValueError("seats must be at least 1")


@dataclass(slots=True)
class SearchStats:
    """How much work a search did; used to compare algorithms.

    The clock starts when the object is created and is stopped by
    :meth:`RebookingProblem.result`, so every search reports its own run time.
    """

    expanded: int = 0  # nodes whose moves were examined
    generated: int = 0  # distinct states created
    max_frontier: int = 0  # largest frontier: queue, stack depth or heap size
    seconds: float = 0.0  # wall-clock time the search took
    _started: float = field(default_factory=time.perf_counter, repr=False, compare=False)

    def stop(self) -> None:
        """Record the elapsed time, unless it was already recorded. O(1)."""
        if self.seconds == 0.0:
            self.seconds = time.perf_counter() - self._started


@dataclass(slots=True)
class Node:
    """A search node: a state plus how it was reached."""

    airport: int
    ready: int  # earliest minute the passenger can board from here
    arrived: int  # actual arrival minute (equals ``ready`` at the start)
    legs: int
    cost: float
    flight: ScheduledFlight | None  # the flight that led here; None at the start
    parent: Node | None


@dataclass(slots=True)
class SearchResult:
    """The outcome of one search."""

    algorithm: str
    request: RebookingRequest
    route: list[ScheduledFlight]  # empty if no route was found
    cost: float  # math.inf if no route was found
    stats: SearchStats = field(default_factory=SearchStats)

    @property
    def found(self) -> bool:
        """True if a route to the destination exists. O(1)."""
        return len(self.route) > 0

    @property
    def legs(self) -> int:
        """Number of flights in the route. O(1)."""
        return len(self.route)

    @property
    def arrival(self) -> int | None:
        """Minute the passenger lands at the destination, or ``None``. O(1)."""
        return self.route[-1].arr if self.route else None

    @property
    def lateness(self) -> int | None:
        """Minutes after the original arrival time, or ``None``. O(1)."""
        arrival = self.arrival
        return None if arrival is None else arrival - self.request.original_arrival


# --------------------------------------------------------------------- problem


class RebookingProblem:
    """The rebooking search problem for one passenger on one timetable."""

    def __init__(
        self,
        network: RouteNetwork,
        request: RebookingRequest,
        *,
        min_connection: int = DEFAULT_MIN_CONNECTION,
        connection_penalty: int = DEFAULT_CONNECTION_PENALTY,
        cancelled: Iterable[int] = (),
    ) -> None:
        """Set up the problem. O(F) for F flights plus the cancelled ids.

        Args:
            cancelled: ids of flights that must not be used.

        Raises:
            IndexError: if an airport or cancelled flight id is out of range.
            ValueError: if ``min_connection`` or ``connection_penalty`` is negative.
        """
        count = len(network.airports)
        if not (0 <= request.origin < count and 0 <= request.dest < count):
            raise IndexError("request airport out of range")
        if min_connection < 0 or connection_penalty < 0:
            raise ValueError("min_connection and connection_penalty must be >= 0")
        self.network = network
        self.request = request
        self.min_connection = min_connection
        self.connection_penalty = connection_penalty
        self._banned = [False] * len(network.flights)
        for flight_id in cancelled:
            if not 0 <= flight_id < len(network.flights):
                raise IndexError(f"cancelled flight id {flight_id} out of range")
            self._banned[flight_id] = True

    def initial_node(self) -> Node:
        """The start: stranded at the origin, ready at the cancellation time. O(1)."""
        r = self.request
        return Node(r.origin, r.ready, r.ready, 0, 0.0, None, None)

    def is_goal(self, node: Node) -> bool:
        """True if the node is at the destination. O(1)."""
        return node.airport == self.request.dest

    def moves(self, node: Node) -> Iterator[ScheduledFlight]:
        """Usable flights from this node, earliest departure first.

        A flight is usable if it leaves at or after the node's ready time, has
        enough free seats and is not cancelled. O(log F_a) to start, then O(1)
        per flight examined.
        """
        seats = self.request.seats
        for flight in self.network.departures_from(node.airport, node.ready):
            if not self._banned[flight.flight_id] and flight.seats_free >= seats:
                yield flight

    def child(self, node: Node, flight: ScheduledFlight) -> Node:
        """The node reached by taking ``flight`` from ``node``. O(1).

        The step cost is the time from arriving at ``node`` to arriving at the
        flight's destination, plus the connection penalty if that destination
        is an intermediate stop rather than the goal.
        """
        at_goal = flight.dest == self.request.dest
        step = (flight.arr - node.arrived) + (0 if at_goal else self.connection_penalty)
        return Node(
            airport=flight.dest,
            ready=flight.arr + self.min_connection,
            arrived=flight.arr,
            legs=node.legs + 1,
            cost=node.cost + step,
            flight=flight,
            parent=node,
        )

    def successors(self, node: Node) -> Iterator[Node]:
        """Child nodes for every usable move, earliest departure first."""
        for flight in self.moves(node):
            yield self.child(node, flight)

    def new_visited(self) -> list[bool]:
        """A fresh visited table: one slot per flight plus one for the start. O(F)."""
        return [False] * (len(self.network.flights) + 1)

    def key(self, node: Node) -> int:
        """Index of this node's state in a visited table. O(1)."""
        if node.flight is None:
            return len(self.network.flights)
        return node.flight.flight_id

    def state_key(self, node: Node) -> tuple[int, int]:
        """The node's state as a hashable key: ``(airport, ready)``. O(1).

        Two nodes with the same key are the same situation, whichever flights
        led there, so the cheaper one always wins.
        """
        return (node.airport, node.ready)

    def route_to(self, node: Node) -> list[ScheduledFlight]:
        """Flights from the start to ``node``, in order. O(legs)."""
        flights: list[ScheduledFlight] = []
        cursor: Node | None = node
        while cursor is not None and cursor.flight is not None:
            flights.append(cursor.flight)
            cursor = cursor.parent
        flights.reverse()
        return flights

    def result(self, algorithm: str, goal: Node | None, stats: SearchStats) -> SearchResult:
        """Package a search outcome; ``goal=None`` means no route exists. O(legs)."""
        stats.stop()
        if goal is None:
            return SearchResult(algorithm, self.request, [], math.inf, stats)
        return SearchResult(algorithm, self.request, self.route_to(goal), goal.cost, stats)


# ------------------------------------------------------------------- searches


def bfs(problem: RebookingProblem) -> SearchResult:
    """Breadth-first search: the route with the fewest flights.

    Explores one leg at a time and stops as soon as a goal is generated, so it
    returns a fewest-legs route even if that route arrives much later than a
    route with more legs. Among equal-legs routes it returns the first found in
    earliest-departure order. Complete: it finds a route whenever one exists.

    Time O(F * F_a) in the worst case (F flights, F_a flights leaving one
    airport); space O(F).
    """
    stats = SearchStats()
    visited = problem.new_visited()
    root = problem.initial_node()
    visited[problem.key(root)] = True
    queue: Queue[Node] = Queue()  # our FIFO queue: the frontier, one leg at a time
    queue.enqueue(root)
    while not queue.is_empty():
        node = queue.dequeue()
        stats.expanded += 1
        for flight in problem.moves(node):
            if visited[flight.flight_id]:
                continue
            visited[flight.flight_id] = True
            stats.generated += 1
            child = problem.child(node, flight)
            if problem.is_goal(child):
                return problem.result("BFS", child, stats)
            queue.enqueue(child)
            stats.max_frontier = max(stats.max_frontier, len(queue))
    return problem.result("BFS", None, stats)


def dfs(problem: RebookingProblem) -> SearchResult:
    """Depth-first search: dives down one path and returns the first route found.

    Takes the earliest departure at every step, so it can wander through many
    airports and return a long, late route. It exists to show why BFS and the
    cost-aware searches are needed. Complete (each state is visited once), but
    not optimal. Iterative, so route length cannot hit Python's recursion limit.

    Time O(F * F_a) in the worst case; space O(F).
    """
    stats = SearchStats()
    visited = problem.new_visited()
    root = problem.initial_node()
    visited[problem.key(root)] = True
    nodes: Stack[Node] = Stack()  # our stack: the current path
    moves: Stack[Iterator[ScheduledFlight]] = Stack()  # one lazy iterator of moves per node
    nodes.push(root)
    moves.push(problem.moves(root))
    stats.expanded = 1
    stats.max_frontier = 1
    while not nodes.is_empty():
        flight = next(moves.peek(), None)
        if flight is None:  # this node is exhausted: back up one step
            nodes.pop()
            moves.pop()
            continue
        if visited[flight.flight_id]:
            continue
        visited[flight.flight_id] = True
        stats.generated += 1
        child = problem.child(nodes.peek(), flight)
        if problem.is_goal(child):
            return problem.result("DFS", child, stats)
        nodes.push(child)
        moves.push(problem.moves(child))
        stats.expanded += 1
        stats.max_frontier = max(stats.max_frontier, nodes.size())
    return problem.result("DFS", None, stats)


# ------------------------------------------------- informed and cost-aware searches

# One entry of the best-cost table: the cheapest cost seen for a state, and the
# heap handle of that state's node, so decrease_key can move it without a scan.
_Seen = tuple[float, HeapEntry[float, Node]]


def _best_first(
    problem: RebookingProblem, name: str, priority_of: Callable[[Node], float]
) -> SearchResult:
    """Shared engine for UCS, greedy best-first and A*.

    The frontier is our :class:`~aom.core.heap.MinHeap`, ordered by whatever
    ``priority_of`` returns, and the best cost seen for each state lives in our
    hash table. Finding a cheaper way to a state already queued calls
    ``decrease_key`` on its stored handle instead of queueing a duplicate.

    Goals are tested when a node is *popped*, not when it is made, so a cheaper
    route still waiting in the frontier is never overlooked.

    Time O(F log F) for F flights, with O(1) average hash-table lookups; space O(F).
    """
    stats = SearchStats()
    frontier: MinHeap[float, Node] = MinHeap()
    best: Table[tuple[int, int], _Seen] = Table()
    root = problem.initial_node()
    best.put(problem.state_key(root), (0.0, frontier.push(priority_of(root), root)))
    while frontier:
        node = frontier.pop().item
        if problem.is_goal(node):
            return problem.result(name, node, stats)
        stats.expanded += 1
        for child in problem.successors(node):
            key = problem.state_key(child)
            seen = best.get(key)
            if seen is None:
                best.put(key, (child.cost, frontier.push(priority_of(child), child)))
                stats.generated += 1
            elif child.cost < seen[0] and seen[1].in_heap:
                entry = seen[1]
                entry.item = child  # same state, cheaper way of reaching it
                frontier.decrease_key(entry, priority_of(child))
                best.put(key, (child.cost, entry))
        stats.max_frontier = max(stats.max_frontier, len(frontier))
    return problem.result(name, None, stats)


def ucs(problem: RebookingProblem) -> SearchResult:
    """Uniform-cost search: always expand the cheapest route so far.

    Returns the cheapest route by the problem's cost (minutes plus a penalty for
    every extra connection). It has no sense of direction, so it spreads out in
    every direction and expands far more states than A*.

    Time O(F log F); space O(F).
    """
    return _best_first(problem, "UCS", lambda node: node.cost)


def greedy(problem: RebookingProblem, heuristic: Heuristic | None = None) -> SearchResult:
    """Greedy best-first search: always expand whatever *looks* closest.

    Ordered by the heuristic alone, ignoring the cost already paid. Usually
    quick, but the route it returns can be worse than UCS's, so it is here for
    the comparison in the report rather than for production rebooking.

    Time O(F log F); space O(F).
    """
    h = (
        heuristic
        if heuristic is not None
        else haversine_heuristic(problem.network, problem.request.dest)
    )
    return _best_first(problem, "Greedy", lambda node: h(node.airport))


def astar(problem: RebookingProblem, heuristic: Heuristic | None = None) -> SearchResult:
    """A*: uniform-cost search plus a sense of direction.

    Orders the frontier by ``cost so far + estimated cost still to go``. With an
    admissible heuristic (see :mod:`aom.modules.rebooking.heuristics`) it returns
    a route of exactly the same cost as UCS, while expanding far fewer states,
    because a flight heading away from the destination gets a large estimate and
    is never expanded.

    Defaults to the haversine heuristic. Pass
    :func:`~aom.modules.rebooking.heuristics.zero_heuristic` to make it behave
    exactly like UCS.

    Time O(F log F); space O(F).
    """
    h = (
        heuristic
        if heuristic is not None
        else haversine_heuristic(problem.network, problem.request.dest)
    )
    return _best_first(problem, "A*", lambda node: node.cost + h(node.airport))


def ids(problem: RebookingProblem, max_depth: int | None = None) -> SearchResult:
    """Iterative deepening search: BFS's answer using DFS's memory.

    Runs a depth-limited DFS with the limit set to 1 leg, then 2, and so on,
    returning the first route found. That route has the fewest legs, like BFS,
    but only one path is ever held in memory instead of a whole level.

    A route that returns to an airport it has already visited can always be
    shortened (time only moves forward, so the later flights were available
    earlier too), so paths that revisit an airport are skipped and the limit
    never needs to exceed the number of airports.

    Time O(d * F * F_a) for a route of d legs; space O(d).
    """
    stats = SearchStats()
    cap = max_depth if max_depth is not None else len(problem.network.airports)
    for limit in range(1, max(1, cap) + 1):
        goal = _depth_limited(problem, limit, stats)
        if goal is not None:
            return problem.result("IDS", goal, stats)
    return problem.result("IDS", None, stats)


def _depth_limited(problem: RebookingProblem, limit: int, stats: SearchStats) -> Node | None:
    """One DFS pass that never goes deeper than ``limit`` legs. O(F * F_a)."""
    root = problem.initial_node()
    on_path = [False] * len(problem.network.airports)
    on_path[root.airport] = True
    nodes: Stack[Node] = Stack()  # our stack: the current path
    moves: Stack[Iterator[ScheduledFlight]] = Stack()
    nodes.push(root)
    moves.push(problem.moves(root))
    stats.expanded += 1
    stats.max_frontier = max(stats.max_frontier, 1)
    while not nodes.is_empty():
        node = nodes.peek()
        flight = next(moves.peek(), None)
        if flight is None:  # out of options here: step back
            on_path[node.airport] = False
            nodes.pop()
            moves.pop()
            continue
        if on_path[flight.dest]:
            continue
        child = problem.child(node, flight)
        stats.generated += 1
        if problem.is_goal(child):
            return child
        if child.legs >= limit:  # too deep to go on, but siblings may still fit
            continue
        on_path[child.airport] = True
        nodes.push(child)
        moves.push(problem.moves(child))
        stats.expanded += 1
        stats.max_frontier = max(stats.max_frontier, nodes.size())
    return None


# ------------------------------------------------------------ algorithm registry

#: Every search the Rebooking tab can offer, in the order they appear there.
#: Each one takes a problem and returns a result, so the UI can swap them freely.
ALGORITHMS: tuple[tuple[str, Callable[[RebookingProblem], SearchResult]], ...] = (
    ("BFS", bfs),
    ("DFS", dfs),
    ("IDS", ids),
    ("UCS", ucs),
    ("Greedy", greedy),
    ("A*", astar),
)


def algorithm_names() -> list[str]:
    """The names the Rebooking tab can offer, in display order. O(1)."""
    return [name for name, _ in ALGORITHMS]


def get_algorithm(name: str) -> Callable[[RebookingProblem], SearchResult]:
    """Look up a search by name, ignoring case. O(number of algorithms).

    Raises:
        KeyError: if no search has that name.
    """
    wanted = name.strip().lower()
    for label, function in ALGORITHMS:
        if label.lower() == wanted:
            return function
    raise KeyError(f"unknown algorithm {name!r}; try one of {algorithm_names()}")


def format_itinerary(network: RouteNetwork, result: SearchResult) -> str:
    """Readable multi-line description of a result, for the UI and logs. O(legs)."""
    r = result.request
    head = f"{result.algorithm} for {r.pnr}: "
    if not result.found:
        return head + "no route found"
    lines = [
        head + f"{result.legs} leg(s), cost {result.cost:g}, "
        f"arrives {clock(result.route[-1].arr)} ({result.lateness:+d} min vs original)"
    ]
    for f in result.route:
        lines.append(
            f"  {f.number} {network.airports[f.origin].code} {clock(f.dep)}"
            f" -> {network.airports[f.dest].code} {clock(f.arr)}"
        )
    return "\n".join(lines)
