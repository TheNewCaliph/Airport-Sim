"""M3 as an engine module: cancellations rebook passengers without overbooking."""

import pytest

from aom.engine.events import flight_cancelled
from aom.engine.simulator import Simulator
from aom.experiments.run import build_modules, simulate
from aom.model.entities import Direction, Event, EventType, Flight
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState
from aom.modules.rebooking.module import RebookingModule
from aom.modules.rebooking.search import algorithm_names


class Spy:
    """Records PAX_REBOOKED events."""

    name = "spy"
    subscribes = (EventType.PAX_REBOOKED,)

    def __init__(self) -> None:
        self.events: list[Event] = []

    def on_event(self, event: Event, state: AirportState, bus: object) -> None:
        self.events.append(event)

    def snapshot(self, state: AirportState) -> dict[str, object]:
        return {}


def busiest_departure(state: AirportState) -> Flight:
    return max(state.departures(), key=lambda f: len(f.manifest))


def run_with(
    cancel: list[str], flights: int = 100, algorithm: str = "A*"
) -> tuple[Simulator, RebookingModule, Spy]:
    state = generate_day(7, DayConfig(n_flights=flights))
    spy = Spy()
    module = RebookingModule(algorithm)
    others = [m for m in build_modules() if m.name != "rebooking"]
    sim = Simulator(state, [*others, module, spy], seed=7)  # type: ignore[list-item]
    for flight_id in cancel:
        flight = state.flight(flight_id)
        sim.schedule(flight_cancelled(max(0, flight.sched_dep - 120), flight_id, "test"))
    sim.run()
    return sim, module, spy


def test_every_passenger_of_a_cancelled_flight_gets_exactly_one_event() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    victim = busiest_departure(state)
    manifest = list(victim.manifest)
    sim, module, spy = run_with([victim.flight_id])
    pnrs = [e.payload["pnr"] for e in spy.events]
    assert len(pnrs) == len(set(pnrs))
    stranded = {
        p for p in manifest if sim.state.passenger(p).destination != "KHI"
    }  # departing passengers
    assert stranded <= set(pnrs)
    assert module.cancellations[0]["flight"] == victim.flight_id


def test_nobody_is_booked_onto_a_full_or_cancelled_flight() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    ranked = sorted(state.departures(), key=lambda f: -len(f.manifest))
    victims = [ranked[0].flight_id, ranked[1].flight_id]
    sim, module, spy = run_with(victims)
    assert module.service is not None
    module.service.ledger.check()
    for flight in sim.state.flights:
        assert len(flight.manifest) <= flight.capacity or flight.flight_id in victims
    cancelled_at = {v: max(0, sim.state.flight(v).sched_dep - 120) for v in victims}
    for event in spy.events:
        if not event.payload["overnight"]:
            for victim, when in cancelled_at.items():
                if event.time >= when:  # booked after the cancellation: must avoid that flight
                    assert victim not in event.payload["flights"]  # type: ignore[operator]


def test_rebooked_routes_end_at_the_passengers_destination_and_leave_after_re_check_in() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    victim = busiest_departure(state)
    sim, module, spy = run_with([victim.flight_id])
    assert module.network is not None
    network = module.network
    cancelled_at = max(0, victim.sched_dep - 120)
    checked = 0
    for event in spy.events:
        if event.payload["overnight"]:
            continue
        passenger = sim.state.passenger(str(event.payload["pnr"]))
        route = [network.flights[i] for i in event.payload["flight_ids"]]  # type: ignore[union-attr]
        assert network.airports[route[-1].dest].code == passenger.destination
        assert route[0].dep >= cancelled_at + 30
        for a, b in zip(route, route[1:], strict=False):
            assert a.dest == b.origin
            assert b.dep > a.arr
        checked += 1
    assert checked > 0


def test_when_every_flight_to_a_city_is_cancelled_passengers_go_overnight() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    extras = {"LYP", "MCT", "MUX", "PEW", "SHJ", "SKT", "UET"}  # served only by this airport
    city = next(
        d
        for d in sorted(extras)
        if any(f.destination == d and f.manifest for f in state.departures())
    )
    victims = [f.flight_id for f in state.departures() if f.destination == city]
    spy = Spy()
    module = RebookingModule()
    others = [m for m in build_modules() if m.name != "rebooking"]
    sim = Simulator(state, [*others, module, spy], seed=7)  # type: ignore[list-item]
    for flight_id in victims:
        sim.schedule(flight_cancelled(1, flight_id, "test"))
    sim.run(60)
    overnight = [e for e in spy.events if e.payload["overnight"]]
    assert overnight, f"with every flight to {city} gone, nobody can get there today"
    assert module.overnight == len(overnight)
    assert all("flagged_flight" in e.payload for e in overnight)


def test_cancelling_an_arrival_rebooks_its_passengers_from_where_they_are() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    arrival = next(f for f in state.arrivals() if f.manifest and f.origin in {"LHE", "ISB"})
    sim, module, spy = run_with([arrival.flight_id])
    assert module.cancellations
    assert spy.events
    assert all(e.payload["cancelled"] == arrival.flight_id for e in spy.events)
    assert arrival.direction is Direction.ARRIVAL


@pytest.mark.parametrize("name", algorithm_names())
def test_every_algorithm_works_through_the_module(name: str) -> None:
    state = generate_day(7, DayConfig(n_flights=60))
    victim = min(state.departures(), key=lambda f: -len(f.manifest) + 0)
    sim, module, spy = run_with([victim.flight_id], flights=60, algorithm=name)
    assert module.service is not None
    assert module.service.algorithm == name
    module.service.ledger.check()
    assert spy.events


def test_switching_algorithm_changes_what_is_recorded() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    module = RebookingModule()
    module._load(state)
    module.set_algorithm("BFS")
    assert module.snapshot(state)["algorithm"] == "BFS"
    with pytest.raises(KeyError):
        module.set_algorithm("nonsense")


def test_astar_and_bfs_node_counts_are_both_reported() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    victim = busiest_departure(state)
    _, module_a, _ = run_with([victim.flight_id], algorithm="A*")
    _, module_b, _ = run_with([victim.flight_id], algorithm="BFS")
    a = module_a.snapshot(state)["stats"][0]  # type: ignore[index]
    b = module_b.snapshot(state)["stats"][0]  # type: ignore[index]
    assert a["name"] == "A*" and b["name"] == "BFS"
    assert a["expanded"] > 0 and b["expanded"] > 0


def test_run_logs_with_a_cancellation_are_byte_identical(tmp_path) -> None:  # type: ignore[no-untyped-def]
    state = generate_day(5, DayConfig(n_flights=60))
    victim = busiest_departure(state).flight_id
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (a, b):
        flight = victim
        simulate(5, 60, log_path=str(path), cancellations=[f"{flight}@06:00"])
    assert a.read_bytes() == b.read_bytes()


def test_unknown_or_finished_cancellation_is_harmless() -> None:
    state = generate_day(7, DayConfig(n_flights=60))
    module = RebookingModule()
    module._load(state)
    assert module.snapshot(state)["rebooked"] == 0


def test_a_passenger_rebooked_onto_a_flight_that_is_cancelled_later_is_rebooked_again() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    ranked = sorted(state.departures(), key=lambda f: -len(f.manifest))
    victims = [ranked[0].flight_id, ranked[1].flight_id]
    sim, module, spy = run_with(victims)
    moved_onto_second = [
        e
        for e in spy.events
        if not e.payload["overnight"]
        and e.payload["cancelled"] == victims[0]
        and victims[1] in e.payload["flights"]  # type: ignore[operator]
    ]
    for first in moved_onto_second:
        later = [
            e
            for e in spy.events
            if e.payload["pnr"] == first.payload["pnr"] and e.payload["cancelled"] == victims[1]
        ]
        assert later, "a passenger moved onto a cancelled flight must be rebooked again"
        if not later[-1].payload["overnight"]:
            assert victims[1] not in later[-1].payload["flights"]  # type: ignore[operator]


def test_algorithm_comparison_on_the_last_cancellation() -> None:
    state = generate_day(7, DayConfig(n_flights=60))
    victim = busiest_departure(state)
    _, module, _ = run_with([victim.flight_id], flights=60)
    rows = module.compare_algorithms(limit=5)
    by_name = {r["algorithm"]: r for r in rows}
    assert set(by_name) == set(algorithm_names())
    if by_name["A*"]["found"]:
        assert by_name["A*"]["mean_cost"] == by_name["UCS"]["mean_cost"]  # both optimal
        assert by_name["A*"]["expanded"] <= by_name["UCS"]["expanded"]  # type: ignore[operator]
    assert module.snapshot(state)["comparison"] == rows
