"""Tests for the cost-aware and informed rebooking searches (Project Scope 5.3).

The four claims checked here, on hundreds of random networks:

* A* returns the same cost as uniform-cost search;
* BFS returns the fewest legs;
* IDS agrees with BFS;
* the heuristic never exceeds the true remaining cost at any node.

The oracle is independent of the search code. Because every step's cost is
``(arrival - previous arrival) + penalty``, the sum telescopes, so any
itinerary costs ``(final arrival - ready) + penalty * (legs - 1)``. For a fixed
last flight the arrival is fixed, so the cheapest itinerary ending with that
flight is simply the one with the fewest legs, which a small dynamic program
over flights in departure order works out directly.
"""

from __future__ import annotations

import ast
import itertools
import math
import random
from pathlib import Path

import pytest

from aom.modules.rebooking.heuristics import (
    Heuristic,
    haversine_heuristic,
    zero_heuristic,
)
from aom.modules.rebooking.network import (
    Airport,
    NetworkConfig,
    Route,
    RouteNetwork,
    ScheduledFlight,
    generate_network,
    great_circle_km,
)
from aom.modules.rebooking.search import (
    ALGORITHMS,
    DEFAULT_MIN_CONNECTION,
    RebookingProblem,
    RebookingRequest,
    SearchResult,
    algorithm_names,
    astar,
    bfs,
    dfs,
    get_algorithm,
    greedy,
    ids,
    ucs,
)

RANDOM_NETWORKS = 120  # "hundreds" once multiplied by the requests tried on each
MIN_BLOCK = 40
BLOCK_OVERHEAD = 35


# --------------------------------------------------------------- random worlds


def random_network(rng: random.Random) -> RouteNetwork:
    """A small network whose block times are consistent with its distances.

    Flight durations equal their route's block time and distances are true
    great-circle distances, which is what makes ``max_speed_kmh`` meaningful.
    """
    count = rng.randrange(3, 8)
    airports = [
        Airport(
            f"A{i:02d}",
            f"City{i}",
            "XX",
            rng.uniform(-60.0, 60.0),
            rng.uniform(-170.0, 170.0),
            "XX",
            False,
        )
        for i in range(count)
    ]
    routes: list[Route] = []
    flights: list[ScheduledFlight] = []
    pairs = [p for p in itertools.permutations(range(count), 2) if rng.random() >= 0.45]
    if not pairs:  # a network with no routes has no fastest speed, so keep one
        pairs = [(0, 1)]
    for a, b in pairs:
        km = great_circle_km(airports[a].lat, airports[a].lon, airports[b].lat, airports[b].lon)
        block = max(MIN_BLOCK, round(BLOCK_OVERHEAD + km / rng.uniform(700.0, 900.0) * 60))
        routes.append(Route(a, b, km, block))
        for _ in range(rng.randrange(1, 4)):
            dep = rng.randrange(0, 2200)
            seats = rng.choice((0, 1, 2, 90, 150))
            flights.append(
                ScheduledFlight(
                    len(flights), f"ZZ{len(flights)}", "ZZ", a, b, dep, dep + block, 200, seats
                )
            )
    return RouteNetwork(airports, routes, flights)


def random_problem(
    rng: random.Random, net: RouteNetwork
) -> tuple[RebookingProblem, list[int], int, int]:
    """A random request on ``net``; also returns the cancelled ids and settings."""
    origin, dest = rng.sample(range(len(net.airports)), 2)
    cancelled = [rng.randrange(len(net.flights)) for _ in range(rng.randrange(0, 4))]
    mct = rng.choice((0, 30, DEFAULT_MIN_CONNECTION))
    penalty = rng.choice((0, 30, 150))
    request = RebookingRequest(
        "TEST", origin, dest, rng.randrange(0, 1200), 0, seats=rng.choice((1, 1, 2))
    )
    problem = RebookingProblem(
        net, request, min_connection=mct, connection_penalty=penalty, cancelled=cancelled
    )
    return problem, cancelled, mct, penalty


# ---------------------------------------------------------------------- oracle


def oracle(
    net: RouteNetwork,
    request: RebookingRequest,
    cancelled: list[int],
    mct: int,
    penalty: int,
) -> tuple[float, int | None]:
    """Independent best cost and fewest legs: ``(cost, legs)``, ``(inf, None)`` if none.

    A plain dynamic program over flights in departure order, using ``dict``
    (allowed in tests, banned in the module) as the known-correct answer.
    """
    usable = [
        f
        for f in net.flights
        if f.flight_id not in set(cancelled) and f.seats_free >= request.seats
    ]
    usable.sort(key=lambda f: (f.dep, f.flight_id))
    fewest: dict[int, int] = {}  # flight id -> fewest legs of any route ending with it
    best_cost = math.inf
    best_legs: int | None = None
    for f in usable:
        legs: int | None = None
        if f.origin == request.origin and f.dep >= request.ready:
            legs = 1
        for g in usable:
            if g.flight_id not in fewest or g.dep >= f.dep:
                continue
            if (
                g.dest == f.origin
                and g.arr + mct <= f.dep
                and (legs is None or fewest[g.flight_id] + 1 < legs)
            ):
                legs = fewest[g.flight_id] + 1
        if legs is None:
            continue
        fewest[f.flight_id] = legs
        if f.dest == request.dest:
            cost = (f.arr - request.ready) + penalty * (legs - 1)
            best_cost = min(best_cost, cost)
            if best_legs is None or legs < best_legs:
                best_legs = legs
    return best_cost, best_legs


def valid_route(problem: RebookingProblem, result: SearchResult, cancelled: list[int]) -> bool:
    r = problem.request
    route = result.route
    if not route or route[0].origin != r.origin or route[-1].dest != r.dest:
        return False
    if route[0].dep < r.ready:
        return False
    for prev, nxt in itertools.pairwise(route):
        if nxt.origin != prev.dest or nxt.dep < prev.arr + problem.min_connection:
            return False
    return all(f.seats_free >= r.seats and f.flight_id not in set(cancelled) for f in route)


# ------------------------------------------------------- the four main claims


def test_astar_cost_equals_ucs_cost_on_random_networks() -> None:
    """A* must match UCS exactly: the Grand review 2 exit criterion."""
    cheaper_for_astar = 0
    for seed in range(RANDOM_NETWORKS):
        rng = random.Random(seed)
        net = random_network(rng)
        for _ in range(3):
            problem, cancelled, mct, penalty = random_problem(rng, net)
            expected, _ = oracle(net, problem.request, cancelled, mct, penalty)
            u, a = ucs(problem), astar(problem)
            assert u.found == a.found == (expected < math.inf)
            if not u.found:
                assert u.cost == a.cost == math.inf
                continue
            assert u.cost == pytest.approx(expected), "UCS is not optimal"
            assert a.cost == pytest.approx(u.cost), "A* disagrees with UCS"
            assert valid_route(problem, u, cancelled) and valid_route(problem, a, cancelled)
            cheaper_for_astar += u.stats.expanded - a.stats.expanded
    # The heuristic has to earn its keep: overall A* does strictly less work.
    assert cheaper_for_astar > 0


def test_bfs_finds_the_fewest_legs() -> None:
    for seed in range(RANDOM_NETWORKS):
        rng = random.Random(1000 + seed)
        net = random_network(rng)
        for _ in range(3):
            problem, cancelled, mct, penalty = random_problem(rng, net)
            _, expected = oracle(net, problem.request, cancelled, mct, penalty)
            result = bfs(problem)
            assert result.found == (expected is not None)
            if expected is not None:
                assert result.legs == expected
                assert valid_route(problem, result, cancelled)


def test_ids_agrees_with_bfs() -> None:
    """Same answer as BFS, found by repeated depth-limited DFS instead."""
    for seed in range(RANDOM_NETWORKS):
        rng = random.Random(2000 + seed)
        net = random_network(rng)
        for _ in range(3):
            problem, cancelled, _, _ = random_problem(rng, net)
            b, i = bfs(problem), ids(problem)
            assert b.found == i.found
            if b.found:
                assert i.legs == b.legs
                assert valid_route(problem, i, cancelled)


def test_heuristic_never_exceeds_the_true_remaining_cost() -> None:
    """Admissibility, checked against UCS run from the node itself."""
    for seed in range(40):
        rng = random.Random(3000 + seed)
        net = random_network(rng)
        dest = rng.randrange(len(net.airports))
        h = haversine_heuristic(net, dest)
        for airport in range(len(net.airports)):
            if airport == dest:
                continue
            for ready in (0, 300, 700, 1100):
                request = RebookingRequest("ADM", airport, dest, ready, 0)
                problem = RebookingProblem(net, request, min_connection=0, connection_penalty=0)
                true_cost = ucs(problem).cost  # inf when the destination is unreachable
                assert h(airport) <= true_cost + 1e-9, (
                    f"h overestimates at airport {airport}: {h(airport)} > {true_cost}"
                )


def test_heuristic_is_consistent_along_every_flight() -> None:
    """h(a) - h(b) never exceeds the step cost, so A* never reopens a state."""
    for seed in range(40):
        rng = random.Random(4000 + seed)
        net = random_network(rng)
        dest = rng.randrange(len(net.airports))
        h = haversine_heuristic(net, dest)
        for flight in net.flights:
            step = flight.arr - flight.dep  # the smallest a step cost can be
            assert h(flight.origin) - h(flight.dest) <= step + 1e-9
        assert h(dest) == 0.0


# ------------------------------------------------------------------ heuristics


def test_zero_heuristic_turns_astar_into_ucs() -> None:
    for seed in range(30):
        rng = random.Random(5000 + seed)
        net = random_network(rng)
        problem, _cancelled, _, _ = random_problem(rng, net)
        zero = zero_heuristic(net, problem.request.dest)
        plain, guided = ucs(problem), astar(problem, zero)
        assert plain.cost == guided.cost
        assert [f.flight_id for f in plain.route] == [f.flight_id for f in guided.route]
        assert plain.stats.expanded == guided.stats.expanded


def test_haversine_heuristic_is_in_minutes_and_zero_at_the_destination() -> None:
    net = generate_network()
    khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
    h = haversine_heuristic(net, lhr)
    km = great_circle_km(*_coords(net, khi), *_coords(net, lhr))
    assert h(lhr) == 0.0
    assert h(khi) == pytest.approx(km / net.max_speed_kmh * 60.0)
    assert 400 < h(khi) < 600  # about eight hours at airliner speed
    assert zero_heuristic(net, lhr)(khi) == 0.0


def _coords(net: RouteNetwork, airport: int) -> tuple[float, float]:
    a = net.airports[airport]
    return a.lat, a.lon


def test_heuristic_rejects_bad_input() -> None:
    net = generate_network()
    for bad in (-1, len(net.airports)):
        with pytest.raises(IndexError):
            haversine_heuristic(net, bad)
        with pytest.raises(IndexError):
            zero_heuristic(net, bad)
    empty = RouteNetwork([net.airports[0], net.airports[1]], [], [])
    with pytest.raises(ValueError, match="v_max"):
        haversine_heuristic(empty, 0)


# ------------------------------------------------- behaviour on the real network


def test_the_guide_worked_example() -> None:
    """KHI to LHR, cancelled at 14:30: A* never costs more than BFS, often less.

    On a generated network the fewest-legs route is sometimes also the cheapest,
    so the sooner-arrival claim is checked across seeds rather than on one.
    """
    sooner = 0
    for seed in range(10):
        net = generate_network(NetworkConfig(seed=seed, days=2))
        khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
        request = RebookingRequest("7KQ2LM", khi, lhr, 14 * 60 + 30, 24 * 60)
        problem = RebookingProblem(net, request)
        fewest, cheapest, plain = bfs(problem), astar(problem), ucs(problem)
        assert cheapest.found and fewest.found
        assert cheapest.cost == pytest.approx(plain.cost), "A* disagrees with UCS"
        assert cheapest.cost <= fewest.cost
        assert cheapest.stats.expanded <= plain.stats.expanded
        assert cheapest.arrival is not None and fewest.arrival is not None
        sooner += cheapest.arrival < fewest.arrival
    assert sooner > 0, "A* never beat BFS, so the comparison in the report proves nothing"


def test_greedy_is_never_cheaper_than_ucs() -> None:
    """Greedy can tie with UCS but never beats it, since UCS is optimal."""
    for seed in range(60):
        rng = random.Random(6000 + seed)
        net = random_network(rng)
        problem, cancelled, _, _ = random_problem(rng, net)
        g, u = greedy(problem), ucs(problem)
        assert g.found == u.found
        if g.found:
            assert valid_route(problem, g, cancelled)
            assert g.cost >= u.cost - 1e-9  # never better than optimal


def test_greedy_takes_the_bait_that_ucs_refuses() -> None:
    """One direct flight that lands late, against a two-leg route that lands early.

    Greedy jumps at the direct flight because it ends at the destination, where
    the estimate is zero. UCS and A* count the waiting and pick the quicker route.
    """
    net = _two_route_toy()
    request = RebookingRequest("BAIT", 0, 2, 0, 0)
    problem = RebookingProblem(net, request, min_connection=0, connection_penalty=30)
    quick, lazy = astar(problem), greedy(problem)
    assert [f.number for f in lazy.route] == ["SLOW"]
    assert [f.number for f in quick.route] == ["HOP1", "HOP2"]
    assert quick.cost < lazy.cost
    assert quick.cost == ucs(problem).cost


def _two_route_toy() -> RouteNetwork:
    """A -> C direct but late, or A -> B -> C arriving much sooner."""
    airports = [
        Airport("AAA", "A", "XX", 0.0, 0.0, "XX", False),
        Airport("BBB", "B", "XX", 0.0, 5.0, "XX", False),
        Airport("CCC", "C", "XX", 0.0, 10.0, "XX", False),
    ]

    def km(x: int, y: int) -> float:
        return great_circle_km(airports[x].lat, airports[x].lon, airports[y].lat, airports[y].lon)

    routes = [Route(0, 2, km(0, 2), 120), Route(0, 1, km(0, 1), 60), Route(1, 2, km(1, 2), 60)]
    flights = [
        ScheduledFlight(0, "SLOW", "XX", 0, 2, 600, 720, 100, 100),
        ScheduledFlight(1, "HOP1", "XX", 0, 1, 60, 120, 100, 100),
        ScheduledFlight(2, "HOP2", "XX", 1, 2, 150, 210, 100, 100),
    ]
    return RouteNetwork(airports, routes, flights)


def test_every_algorithm_reports_its_work_and_time() -> None:
    net = generate_network(NetworkConfig(seed=2))
    problem = RebookingProblem(
        net, RebookingRequest("T", net.airport_id("KHI"), net.airport_id("LHR"), 600, 1200)
    )
    for name, algorithm in ALGORITHMS:
        result = algorithm(problem)
        assert result.algorithm == name
        assert result.stats.expanded >= 1
        assert result.stats.generated >= result.legs
        assert result.stats.max_frontier >= 1
        assert result.stats.seconds > 0.0


def test_searches_leave_the_network_untouched() -> None:
    net = generate_network(NetworkConfig(seed=4))
    before = [f.seats_free for f in net.flights]
    problem = RebookingProblem(net, RebookingRequest("T", 0, 9, 500, 1200))
    for _, algorithm in ALGORITHMS:
        algorithm(problem)
    assert [f.seats_free for f in net.flights] == before


# ------------------------------------------------------------------- registry


def test_algorithm_registry() -> None:
    assert algorithm_names() == ["BFS", "DFS", "IDS", "UCS", "Greedy", "A*"]
    assert get_algorithm("a*") is astar
    assert get_algorithm("  ucs  ") is ucs
    assert get_algorithm("DFS") is dfs
    with pytest.raises(KeyError):
        get_algorithm("dijkstra")


def test_ids_depth_limit_can_be_capped() -> None:
    net = generate_network(NetworkConfig(seed=1))
    khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
    problem = RebookingProblem(net, RebookingRequest("T", khi, lhr, 14 * 60, 24 * 60))
    assert ids(problem).found
    assert ids(problem, max_depth=1).legs in (0, 1)  # one leg allowed, or nothing found


# ------------------------------------------------------------- project rules


@pytest.mark.parametrize("module", ["heuristics.py", "table.py", "search.py"])
def test_module_avoids_banned_builtins(module: str) -> None:
    """No dict, set, heapq or built-in sort anywhere in M3's own code."""
    src = Path(__file__).resolve().parents[3] / "aom" / "modules" / "rebooking" / module
    tree = ast.parse(src.read_text())
    banned_calls = {"dict", "set", "frozenset", "defaultdict", "deque", "Counter", "sorted"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"heapq", "collections", "queue"}, alias.name
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in banned_calls, node.func.id
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "sort"
        assert not isinstance(node, ast.Dict | ast.Set | ast.DictComp | ast.SetComp)


def test_the_frontier_is_our_heap_and_the_table_is_our_hash_table() -> None:
    """The cost-aware searches must use our own structures, not Python's."""
    source = (
        Path(__file__).resolve().parents[3] / "aom" / "modules" / "rebooking" / "search.py"
    ).read_text()
    assert "from aom.core.heap import" in source
    assert "MinHeap" in source and "decrease_key" in source
    assert "from aom.modules.rebooking.table import Table" in source
    table_source = (
        Path(__file__).resolve().parents[3] / "aom" / "modules" / "rebooking" / "table.py"
    ).read_text()
    assert "from aom.core.hash_table import HashTable" in table_source


def _unused(h: Heuristic) -> float:  # keeps the Heuristic protocol imported and checked
    return h(0)
