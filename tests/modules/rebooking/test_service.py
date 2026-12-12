"""Tests for the rebooking service: the waiting heap, seats, cache and events."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

from aom.modules.rebooking.network import (
    MINUTES_PER_DAY,
    Airport,
    NetworkConfig,
    Route,
    RouteNetwork,
    ScheduledFlight,
    generate_network,
    great_circle_km,
)
from aom.modules.rebooking.service import (
    PaxRebooked,
    PaxWaitlisted,
    RebookingService,
    RouteCache,
    SeatLedger,
    StrandedPassenger,
    join_home_departures,
)

# (number, origin, dest, departure, arrival, seats free)
Spec = tuple[str, str, str, int, int, int]


def toy(specs: list[Spec]) -> RouteNetwork:
    """A small network from flight specs; distances are real, block times match."""
    codes: list[str] = []
    for _, origin, dest, _, _, _ in specs:
        for code in (origin, dest):
            if code not in codes:
                codes.append(code)
    airports = [
        Airport(code, code, "XX", float(i) * 3.0, float(i) * 7.0, "XX", False)
        for i, code in enumerate(codes)
    ]
    routes: list[Route] = []
    flights: list[ScheduledFlight] = []
    for i, (number, origin, dest, dep, arr, free) in enumerate(specs):
        a, b = codes.index(origin), codes.index(dest)
        if not any(r.origin == a and r.dest == b for r in routes):
            km = great_circle_km(airports[a].lat, airports[a].lon, airports[b].lat, airports[b].lon)
            routes.append(Route(a, b, km, max(40, arr - dep)))
        flights.append(ScheduledFlight(i, number, number[:2], a, b, dep, arr, max(free, 1), free))
    return RouteNetwork(airports, routes, flights)


def passenger(
    pnr: str,
    net: RouteNetwork,
    origin: str,
    dest: str,
    *,
    ready: int = 0,
    original_departure: int = 0,
    original_arrival: int = 0,
    cabin: str = "economy",
    special_assistance: bool = False,
    connection_minutes: int | None = None,
    seats: int = 1,
) -> StrandedPassenger:
    """A stranded passenger named by airport code, for readable tests."""
    return StrandedPassenger(
        pnr=pnr,
        at_airport=net.airport_id(origin),
        dest=net.airport_id(dest),
        ready=ready,
        original_departure=original_departure,
        original_arrival=original_arrival,
        cabin=cabin,
        special_assistance=special_assistance,
        connection_minutes=connection_minutes,
        seats=seats,
    )


# --------------------------------------------------------- nobody booked twice


def test_the_same_booking_cannot_be_queued_twice() -> None:
    net = toy([("AA1", "AAA", "BBB", 100, 200, 50)])
    service = RebookingService(net)
    guest = passenger("ABC123", net, "AAA", "BBB")
    assert service.enqueue(guest) is True
    assert service.enqueue(guest) is False  # already waiting
    assert len(service) == 1
    service.run(0)
    assert service.enqueue(guest) is False  # already served
    assert len(service) == 0


def test_nobody_is_booked_twice_in_a_busy_cancellation() -> None:
    """Every passenger produces exactly one event and appears on one itinerary."""
    rng = random.Random(7)
    net = generate_network(NetworkConfig(seed=5, days=2))
    khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
    service = RebookingService(net)
    cancelled = next(f for f in net.flights_from(khi) if f.dest == lhr and f.dep < MINUTES_PER_DAY)
    people = [
        StrandedPassenger(
            f"PNR{i:03d}",
            khi,
            lhr,
            cancelled.dep,
            cancelled.dep,
            cancelled.arr,
            cabin=rng.choice(("economy", "business", "first")),
            special_assistance=rng.random() < 0.2,
            seats=rng.choice((1, 1, 1, 2)),
        )
        for i in range(60)
    ]
    events = service.cancel_flight(cancelled.number, cancelled.dep, people)
    assert len(events) == len(people)
    seen = [e.pnr for e in events]
    assert sorted(seen) == sorted(p.pnr for p in people)
    assert len(set(seen)) == len(seen)  # set is allowed in tests, banned in the module
    service.ledger.check()


def test_seats_sold_match_the_itineraries_handed_out() -> None:
    net = generate_network(NetworkConfig(seed=6, days=2))
    khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
    service = RebookingService(net)
    flight = next(f for f in net.flights_from(khi) if f.dest == lhr and f.dep < MINUTES_PER_DAY)
    people = [
        StrandedPassenger(f"P{i}", khi, lhr, flight.dep, flight.dep, flight.arr, seats=1 + i % 3)
        for i in range(25)
    ]
    events = service.cancel_flight(flight.number, flight.dep, people)
    expected = 0
    for event in events:
        if isinstance(event, PaxRebooked):
            seats = next(p.seats for p in people if p.pnr == event.pnr)
            expected += seats * len(event.flight_ids)
    assert service.ledger.total_sold() == expected
    service.ledger.check()


# ------------------------------------------------------- seats never negative


def test_seats_never_go_negative_when_demand_exceeds_supply() -> None:
    """Far more passengers than seats: some are placed, the rest are waitlisted."""
    net = toy(
        [
            ("XX1", "AAA", "CCC", 100, 300, 2),  # direct, two seats
            ("XX2", "AAA", "BBB", 100, 200, 3),  # the long way, three seats
            ("XX3", "BBB", "CCC", 260, 400, 3),
            ("XX9", "AAA", "CCC", 1500, 1700, 0),  # tomorrow, and already full
        ]
    )
    service = RebookingService(net, min_connection=0)
    people = [passenger(f"P{i:02d}", net, "AAA", "CCC") for i in range(12)]
    for person in people:
        service.enqueue(person)
    events = service.run(0)
    booked = [e for e in events if isinstance(e, PaxRebooked)]
    waited = [e for e in events if isinstance(e, PaxWaitlisted)]
    assert len(booked) == 5  # two on the direct, three via BBB
    assert len(waited) == 7
    assert all(e.flagged_flight_number == "XX9" for e in waited)  # first in line tomorrow
    for flight in net.flights:
        assert flight.seats_free >= 0
    assert net.flights[0].seats_free == 0 and net.flights[1].seats_free == 0
    service.ledger.check()
    assert service.ledger.total_sold() == 2 + 3 + 3


def test_booking_more_seats_than_exist_is_refused() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 2)])
    ledger = SeatLedger(net)
    assert ledger.book(0, 2) == 0
    with pytest.raises(ValueError, match="seats"):
        ledger.book(0, 1)
    with pytest.raises(ValueError, match="at least one seat"):
        ledger.book(0, 0)
    assert net.flights[0].seats_free == 0
    ledger.check()


def test_a_party_too_large_for_any_flight_is_waitlisted() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 2), ("XX2", "AAA", "BBB", 1500, 1600, 2)])
    service = RebookingService(net)
    service.enqueue(passenger("BIG", net, "AAA", "BBB", seats=5))
    (event,) = service.run(0)
    assert isinstance(event, PaxWaitlisted)
    assert net.flights[0].seats_free == 2  # nothing was taken
    service.ledger.check()


# ------------------------------- the only flight to a destination is cancelled


def test_cancelling_the_only_flight_to_a_destination() -> None:
    """Handled like any other cancellation: waitlisted, and flagged for tomorrow."""
    net = toy(
        [
            ("ZZ1", "AAA", "DDD", 600, 800, 90),  # today's only flight to DDD
            ("ZZ2", "AAA", "DDD", 1500, 1700, 0),  # the same service tomorrow, full
            ("ZZ3", "AAA", "BBB", 700, 800, 90),  # goes nowhere useful
        ]
    )
    service = RebookingService(net)
    before = [f.seats_free for f in net.flights]
    people = [passenger(f"P{i}", net, "AAA", "DDD", ready=600) for i in range(3)]
    events = service.cancel_flight("ZZ1", 600, people)

    assert len(events) == len(people)
    assert all(isinstance(e, PaxWaitlisted) for e in events)
    for event in events:
        assert isinstance(event, PaxWaitlisted)
        assert event.flagged_flight_number == "ZZ2"  # first flight tomorrow that still gets there
        assert event.reason == "no route found today"
    assert [entry.passenger.pnr for entry in service.waitlist] == ["P0", "P1", "P2"]
    assert service.ledger.total_sold() == 0
    assert [f.seats_free for f in net.flights] == before  # nothing was taken
    service.ledger.check()
    snapshot = service.snapshot(600)
    assert snapshot.waitlisted == ("P0", "P1", "P2")
    assert len(snapshot.recent) == 3


def test_a_cancelled_flight_is_never_used_again() -> None:
    net = toy([("ZZ1", "AAA", "DDD", 600, 800, 90), ("ZZ2", "AAA", "DDD", 900, 1100, 90)])
    service = RebookingService(net)
    banned = service.ban_flight("ZZ1", 600)
    assert banned == [0] and service.cancelled == [0]
    service.enqueue(passenger("P1", net, "AAA", "DDD", ready=0))
    (event,) = service.run(600)
    assert isinstance(event, PaxRebooked)
    assert event.flight_numbers == ("ZZ2",)  # the earlier flight is off the table
    with pytest.raises(KeyError):
        service.ban_flight("NOPE", 600)


def test_banning_only_touches_the_day_of_the_cancellation() -> None:
    net = generate_network(NetworkConfig(seed=0, days=3))
    service = RebookingService(net)
    number = net.flights[0].number
    same_number = [f for f in net.flights if f.number == number]
    assert len(same_number) == 3  # one instance per day
    banned = service.ban_flight(number, same_number[1].dep)
    assert banned == [same_number[1].flight_id]


# ---------------------------------------------------------------- priority


def test_the_most_urgent_passenger_is_served_first() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 90)])
    service = RebookingService(net)
    service.enqueue(passenger("ECON_LATE", net, "AAA", "BBB", original_departure=900))
    service.enqueue(passenger("ECON_EARLY", net, "AAA", "BBB", original_departure=100))
    service.enqueue(passenger("TIGHT", net, "AAA", "BBB", connection_minutes=20))
    service.enqueue(passenger("HELP", net, "AAA", "BBB", special_assistance=True))
    service.enqueue(passenger("BIZ", net, "AAA", "BBB", cabin="business"))
    service.enqueue(passenger("FIRST", net, "AAA", "BBB", cabin="FIRST"))
    assert [pnr for pnr, _ in service.waiting()] == [
        "FIRST",
        "BIZ",
        "HELP",
        "TIGHT",
        "ECON_EARLY",
        "ECON_LATE",
    ]
    next_up = service.peek()
    assert next_up is not None and next_up.pnr == "FIRST"
    order = [event.pnr for event in service.run(0)]
    assert order == ["FIRST", "BIZ", "HELP", "TIGHT", "ECON_EARLY", "ECON_LATE"]


def test_urgency_scoring() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 90)])
    assert passenger("A", net, "AAA", "BBB", cabin="business").urgency == 200
    assert passenger("B", net, "AAA", "BBB", special_assistance=True).urgency == 50
    assert passenger("C", net, "AAA", "BBB", connection_minutes=60).urgency == 25
    assert passenger("D", net, "AAA", "BBB", connection_minutes=61).urgency == 0
    assert passenger("E", net, "AAA", "BBB", cabin="nonsense").urgency == 0
    assert passenger("F", net, "AAA", "BBB").tight_connection is False
    with pytest.raises(ValueError, match="seats"):
        passenger("G", net, "AAA", "BBB", seats=0)


def test_serving_an_empty_queue_is_an_error() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 90)])
    service = RebookingService(net)
    with pytest.raises(IndexError):
        service.serve_next(0)
    assert service.peek() is None


# ------------------------------------------------------------- route cache


def test_the_cache_answers_a_repeated_request() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 90)])
    service = RebookingService(net)
    for i in range(4):
        service.enqueue(passenger(f"P{i}", net, "AAA", "BBB"))
    service.run(0)
    assert service.cache.misses == 1  # the first search
    assert service.cache.hits == 3
    assert service.stats()[0].runs == 1  # the other three never searched


def test_the_cache_forgets_a_route_when_a_flight_sells_out() -> None:
    net = toy(
        [
            ("XX1", "AAA", "BBB", 100, 200, 2),  # sells out after two bookings
            ("XX2", "AAA", "BBB", 300, 400, 90),
        ]
    )
    service = RebookingService(net)
    for i in range(4):
        service.enqueue(passenger(f"P{i}", net, "AAA", "BBB"))
    events = service.run(0)
    taken = [e.flight_numbers for e in events if isinstance(e, PaxRebooked)]
    assert taken == [("XX1",), ("XX1",), ("XX2",), ("XX2",)]
    assert net.flights[0].seats_free == 0
    service.ledger.check()


def test_cache_can_be_turned_off() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 90)])
    service = RebookingService(net, use_cache=False)
    for i in range(3):
        service.enqueue(passenger(f"P{i}", net, "AAA", "BBB"))
    service.run(0)
    assert service.cache.hits == 0
    assert service.stats()[0].runs == 3


def test_route_cache_directly() -> None:
    cache = RouteCache()
    assert cache.get((1, 2, 3)) is None and cache.misses == 1
    cache.put((1, 2, 3), (7, 8))
    cache.put((4, 5, 6), (8, 9))
    assert cache.get((1, 2, 3)) == (7, 8) and cache.hits == 1
    assert cache.drop_flight(8) == 2  # both routes used flight 8
    assert cache.get((1, 2, 3)) is None and cache.get((4, 5, 6)) is None
    assert cache.drop_flight(999) == 0
    cache.put((1, 2, 3), (7,))
    cache.clear()
    assert cache.get((1, 2, 3)) is None


# -------------------------------------------------- part-way through a journey


def test_a_passenger_mid_connection_starts_from_where_they_are() -> None:
    """Their first leg already flew; the search begins at the connecting airport."""
    net = toy(
        [
            ("LEG1", "AAA", "BBB", 100, 200, 90),  # already flown
            ("LEG2", "BBB", "CCC", 400, 500, 90),  # this one was cancelled
            ("ALT", "BBB", "CCC", 600, 700, 90),  # the replacement
            ("WRONG", "AAA", "CCC", 450, 650, 90),  # not reachable: they are at BBB
        ]
    )
    service = RebookingService(net)
    stuck = StrandedPassenger(
        pnr="MIDWAY",
        at_airport=net.airport_id("BBB"),
        dest=net.airport_id("CCC"),
        ready=250,  # landed at BBB and cleared the connection
        original_departure=100,
        original_arrival=500,
        connection_minutes=30,
    )
    (event,) = service.cancel_flight("LEG2", 400, [stuck])
    assert isinstance(event, PaxRebooked)
    assert event.flight_numbers == ("ALT",)
    assert event.lateness == 700 - 500
    assert stuck.tight_connection is True


# ------------------------------------------------ the home airport's departures


def test_home_departures_join_the_network_with_live_seats() -> None:
    net = toy([("REG1", "AAA", "BBB", 100, 200, 5)])
    home = [
        ScheduledFlight(0, "HOME1", "PK", 0, 1, 300, 420, 180, 4),  # live seat count
        ScheduledFlight(1, "HOME2", "PK", 1, 0, 500, 620, 180, 0),  # full
    ]
    joined = join_home_departures(net, home)
    assert len(joined.flights) == 3
    assert [f.flight_id for f in joined.flights] == [0, 1, 2]  # renumbered
    assert joined.route(0, 1) is not None and joined.route(1, 0) is not None
    service = RebookingService(joined)
    service.enqueue(passenger("P1", joined, "AAA", "BBB", ready=250))
    (event,) = service.run(0)
    assert isinstance(event, PaxRebooked)
    assert event.flight_numbers == ("HOME1",)
    assert joined.flights[1].seats_free == 3  # the live count, minus this booking
    service.ledger.check()


def test_home_departures_are_checked() -> None:
    net = toy([("REG1", "AAA", "BBB", 100, 200, 5)])
    with pytest.raises(IndexError):
        join_home_departures(net, [ScheduledFlight(0, "BAD", "PK", 0, 9, 1, 2, 1, 1)])
    with pytest.raises(ValueError, match="same airport"):
        join_home_departures(net, [ScheduledFlight(0, "LOOP", "PK", 0, 0, 1, 2, 1, 1)])


# ------------------------------------------------------- algorithms and stats


def test_the_algorithm_is_selectable() -> None:
    net = generate_network(NetworkConfig(seed=3, days=2))
    khi, lhr = net.airport_id("KHI"), net.airport_id("LHR")
    costs: list[float] = []
    for name in ("BFS", "UCS", "A*", "ids"):
        service = RebookingService(net, algorithm=name, use_cache=False)
        service.enqueue(StrandedPassenger("P", khi, lhr, 14 * 60, 14 * 60, 24 * 60))
        (event,) = service.run(14 * 60)
        assert isinstance(event, PaxRebooked)
        assert event.algorithm == name
        assert service.stats()[0].runs == 1 and service.stats()[0].found == 1
        assert service.stats()[0].seconds > 0.0
        costs.append(event.cost)
        for flight in net.flights:  # undo the booking before the next algorithm
            flight.seats_free = flight.capacity
    assert costs[1] == costs[2]  # UCS and A* agree
    assert costs[1] <= costs[0]  # and neither is beaten by BFS


def test_unknown_algorithms_are_rejected() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 9)])
    with pytest.raises(KeyError):
        RebookingService(net, algorithm="telepathy")
    service = RebookingService(net)
    assert service.algorithm == "A*"
    service.set_algorithm("ucs")
    assert service.algorithm == "ucs"
    with pytest.raises(KeyError):
        service.set_algorithm("telepathy")


def test_snapshot_reports_the_queue_and_the_work_done() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 1), ("XX2", "AAA", "BBB", 1500, 1600, 9)])
    service = RebookingService(net)
    service.enqueue(passenger("WAITER", net, "AAA", "BBB", cabin="business"))
    service.enqueue(passenger("OTHER", net, "AAA", "BBB"))
    mid = service.snapshot(0)
    assert mid.waiting == (("WAITER", 200), ("OTHER", 0))
    assert mid.algorithm == "A*" and mid.recent == () and mid.seats_sold == 0
    service.run(0)
    end = service.snapshot(10)
    assert end.waiting == ()
    assert end.seats_sold == 2  # one today, one on tomorrow's flight
    assert [r.pnr for r in end.recent] == ["WAITER", "OTHER"]
    assert end.recent[0].booked is True and end.recent[0].flight_numbers == ("XX1",)
    assert end.recent[1].booked is True  # OTHER goes on tomorrow's flight
    assert end.recent[1].flight_numbers == ("XX2",)
    assert end.stats[0].name == "A*" and end.stats[0].runs >= 1


def test_recent_routes_are_capped() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 900)])
    service = RebookingService(net)
    for i in range(30):
        service.enqueue(passenger(f"P{i:02d}", net, "AAA", "BBB"))
    service.run(0)
    assert len(service.snapshot(0).recent) == 20
    assert service.snapshot(0).recent[-1].pnr == "P29"


def test_airports_are_validated() -> None:
    net = toy([("XX1", "AAA", "BBB", 100, 200, 9)])
    service = RebookingService(net)
    for bad in (-1, 99):
        with pytest.raises(IndexError):
            service.enqueue(StrandedPassenger("X", bad, 0, 0, 0, 0))
        with pytest.raises(IndexError):
            service.enqueue(StrandedPassenger("Y", 0, bad, 0, 0, 0))


# ------------------------------------------------------------ project rules


def test_service_avoids_banned_builtins() -> None:
    src = Path(__file__).resolve().parents[3] / "aom" / "modules" / "rebooking" / "service.py"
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


def test_the_service_uses_our_own_structures() -> None:
    source = (
        Path(__file__).resolve().parents[3] / "aom" / "modules" / "rebooking" / "service.py"
    ).read_text()
    assert "from aom.core.heap import MinHeap" in source  # the waiting passengers
    assert "from aom.modules.rebooking.table import Table" in source  # seats and cache
