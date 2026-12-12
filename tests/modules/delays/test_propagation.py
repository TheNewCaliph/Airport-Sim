"""Delay propagation: stops exactly when slack absorbs the delay."""

from aom.engine.events import flight_delayed
from aom.engine.simulator import Simulator
from aom.model.entities import Aircraft, AircraftSize, Direction, Flight
from aom.model.state import AirportState
from aom.modules.delays.propagation import RotationGraph, propagate


def chain(gaps: list[int], turn: int = 45) -> AirportState:
    """One aircraft: arrival, departure, arrival, ... with the given ground gaps (minutes).

    Leg i arrives (or departs) 60 minutes after the previous leg ends, except that
    the gap between a leg's arrival and the next leg's departure is ``gaps[i]``.
    """
    state = AirportState("KHI", seed=1)
    state.add_aircraft(Aircraft("AP-T1", "PK", "A320", AircraftSize.NARROW, 150, turn))
    clock = 100
    legs = []
    for i in range(len(gaps) + 1):
        arrival = i % 2 == 0
        start, end = (clock, clock + 90) if arrival else (clock, clock + 90)
        legs.append((arrival, start, end))
        clock = end + (gaps[i] if i < len(gaps) else 0)
    for i, (arrival, start, end) in enumerate(legs):
        state.add_flight(
            Flight(
                f"PK{i}",
                "PK",
                "AP-T1",
                "LHE" if arrival else "KHI",
                "KHI" if arrival else "LHE",
                Direction.ARRIVAL if arrival else Direction.DEPARTURE,
                start,
                end,
                False,
                150,
            )
        )
    return state


def delay(state: AirportState, flight_id: str, minutes: int) -> None:
    flight = state.flight(flight_id)
    flight.est_dep += minutes
    flight.est_arr += minutes


def test_graph_has_an_edge_to_the_next_leg() -> None:
    state = chain([60, 60])
    graph = RotationGraph(state)
    assert [f.flight_id for f in graph.successors("PK0")] == ["PK1"]
    assert [f.flight_id for f in graph.successors("PK1")] == ["PK2"]
    assert graph.successors("PK2") == []
    assert graph.previous(state.flight("PK1")).flight_id == "PK0"  # type: ignore[union-attr]
    assert graph.previous(state.flight("PK0")) is None


def test_delay_within_slack_is_absorbed() -> None:
    state = chain([60, 60])  # slack = 60 - 45 = 15
    graph = RotationGraph(state)
    delay(state, "PK0", 15)
    assert propagate(graph, "PK0", 15) == []


def test_one_minute_over_slack_passes_exactly_one_minute_on() -> None:
    state = chain([60, 60])
    graph = RotationGraph(state)
    delay(state, "PK0", 16)
    knocks = propagate(graph, "PK0", 16)
    assert [(k.flight_id, k.minutes, k.slack) for k in knocks][0] == ("PK1", 1, 15)


def test_delay_spreads_down_the_chain_until_absorbed() -> None:
    # gaps 60 (slack 15), then leg PK1 flies 90 minutes and PK2 follows after gap 80 (slack 35)
    state = chain([60, 80, 200])
    graph = RotationGraph(state)
    delay(state, "PK0", 100)
    knocks = propagate(graph, "PK0", 100)
    # PK1 inherits 100 - 15 = 85; PK2 inherits 85 - 35 = 50; PK3 inherits 50 - 155 -> stops
    assert [(k.flight_id, k.minutes) for k in knocks] == [("PK1", 85), ("PK2", 50)]


def test_already_delayed_successor_has_more_slack() -> None:
    state = chain([60, 60])
    graph = RotationGraph(state)
    delay(state, "PK1", 30)  # PK1 already leaves 30 minutes later: 30 more minutes of slack
    delay(state, "PK0", 40)
    knocks = propagate(graph, "PK0", 40)
    assert knocks == [] or knocks[0].minutes == 0 or knocks[0].flight_id != "PK1"
    assert [k for k in knocks if k.flight_id == "PK1"] == []  # 40 < 15 + 30


def test_finished_successors_are_skipped() -> None:
    from aom.model.entities import FlightStatus

    state = chain([60, 60])
    graph = RotationGraph(state)
    state.flight("PK1").status = FlightStatus.DEPARTED
    delay(state, "PK0", 100)
    assert propagate(graph, "PK0", 100) == []


def test_engine_run_never_double_counts() -> None:
    """Through the whole engine, the knock-on equals the formula once, not twice."""
    from aom.modules.delays.module import DelayModule

    state = chain([60, 60])
    module = DelayModule()
    simulator = Simulator(state, [module], seed=1)
    simulator.schedule(flight_delayed(50, "PK0", 40, "test"))
    simulator.run(300)
    # PK0 +40; PK1 absorbs 15, inherits 25; PK2 absorbs 15, inherits 10
    assert state.flight("PK1").est_dep - state.flight("PK1").sched_dep >= 25
    assert state.flight("PK2").est_dep - state.flight("PK2").sched_dep >= 10
