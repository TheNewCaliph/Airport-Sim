"""The gate module: initial plan, delays, repair, holds, manual moves and undo."""

from hypothesis import given, settings
from hypothesis import strategies as st

from aom.engine.bus import FakeBus
from aom.engine.events import (
    flight_cancelled,
    flight_delayed,
    gate_change_requested,
    undo_gate_change,
)
from aom.engine.simulator import Simulator
from aom.experiments.run import simulate
from aom.model.entities import AircraftSize, Event, EventType
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState
from aom.modules.gates.module import GateModule
from aom.modules.schedule.module import ScheduleModule


def loaded(flights: int = 200, config: DayConfig | None = None) -> tuple[Simulator, GateModule]:
    state = generate_day(7, config or DayConfig(n_flights=flights))
    module = GateModule()
    simulator = Simulator(state, [ScheduleModule(), module])
    simulator.run(0)
    return simulator, module


def clashing_delay(simulator: Simulator, module: GateModule, at: int) -> str:
    """A flight whose 40-minute delay at ``at`` makes two turns overlap."""
    state = simulator.state
    for turn in module.turns:
        leg = turn.arrival
        if leg is None or turn.finished(at) or turn.locked(at) or leg.est_arr < at:
            continue
        leg.est_dep += 40
        leg.est_arr += 40
        clash = module._clashes(state)
        leg.est_dep -= 40
        leg.est_arr -= 40
        if clash:
            return leg.flight_id
    raise AssertionError("no clashing delay in this day")


def test_initial_plan_is_valid_and_every_flight_has_a_gate() -> None:
    simulator, module = loaded()
    assert module.violations(simulator.state) == []
    assert all(f.gate_id is not None for f in simulator.state.flights)
    assert module.stats["holds"] == 0
    remote = sum(1 for gate in module.assignment.values() if gate.startswith("R"))
    assert remote <= len(simulator.state.remote_stands()) * 3


def test_initial_events_assign_every_flight_once() -> None:
    state = generate_day(7, DayConfig(n_flights=60))
    out = GateModule().on_event(Event(0, EventType.SCHEDULE_LOADED), state, FakeBus())
    assigned = [e.subject for e in out if e.type is EventType.GATE_ASSIGNED]
    assert sorted(assigned) == sorted(f.flight_id for f in state.flights)


def test_delay_makes_a_conflict_and_repair_moves_as_little_as_possible() -> None:
    simulator, module = loaded()
    flight = clashing_delay(simulator, module, 840)
    simulator.run(839)
    before = dict(module.assignment)
    simulator.schedule(flight_delayed(840, flight, 40, "test"))
    simulator.run(840)
    assert module.violations(simulator.state) == []
    changed = {t for t, gate in module.assignment.items() if before.get(t) != gate}
    assert changed and changed == set(module.last_moved) and len(changed) <= 2
    assert module.stats["repairs"] == 1


def test_conflict_event_names_the_gate_and_flights() -> None:
    simulator, module = loaded()
    flight = clashing_delay(simulator, module, 840)
    simulator.run(839)
    delayed = simulator.state.flight(flight)
    delayed.est_dep += 40
    delayed.est_arr += 40
    out = module.on_event(Event(840, EventType.FLIGHT_DELAYED, flight), simulator.state, FakeBus())
    (conflict,) = [e for e in out if e.type is EventType.GATE_CONFLICT]
    assert conflict.payload["gate"] in module.assignment.values()
    assert flight in conflict.payload["flights"]  # type: ignore[operator]


def test_a_day_with_scripted_delays_stays_valid_every_half_hour() -> None:
    state = generate_day(7, DayConfig(n_flights=200))
    module = GateModule()
    simulator = Simulator(state, [ScheduleModule(), module])
    arrivals = [f for f in state.arrivals() if 700 < f.est_arr < 1200][:12]
    for i, flight in enumerate(arrivals):
        simulator.schedule(flight_delayed(flight.est_arr - 60, flight.flight_id, 30 + 5 * i))
    for minute in range(0, 1440, 30):
        simulator.run(minute)
        assert module.violations(state) == [], minute


def test_cancelled_flight_frees_its_interval_at_once() -> None:
    simulator, module = loaded()
    turn = next(t for t in module.turns if t.arrival and t.departure and not t.locked(0))
    assert turn.departure is not None
    full = turn.times()
    simulator.schedule(flight_cancelled(1, turn.departure.flight_id))
    simulator.run(1)
    assert turn.departure.gate_id is None
    assert turn.times() is not None and full is not None and turn.times()[1] < full[1]
    assert module.violations(simulator.state) == []


def free_gate_for(module: GateModule, state: AirportState, turn_id: str) -> str:
    turn = module._turn_by_id[turn_id]
    for gate in module.gates:
        if module._check_move(state, turn, gate.gate_id) == "":
            return gate.gate_id
    raise AssertionError("no free gate")


def movable(module: GateModule, state: AirportState) -> str:
    for turn in module.turns:
        if turn.arrival and not turn.locked(0) and turn.turn_id in module.assignment:
            try:
                free_gate_for(module, state, turn.turn_id)
            except AssertionError:
                continue
            return turn.turn_id
    raise AssertionError("nothing movable")


def test_valid_manual_move_is_applied_and_undo_restores_it() -> None:
    simulator, module = loaded()
    state = simulator.state
    turn_id = movable(module, state)
    turn = module._turn_by_id[turn_id]
    old = module.assignment[turn_id]
    target = free_gate_for(module, state, turn_id)
    assert turn.arrival is not None
    out = module.on_event(
        gate_change_requested(0, turn.arrival.flight_id, target), state, FakeBus()
    )
    assert {e.type for e in out} == {EventType.GATE_CHANGED}
    assert module.assignment[turn_id] == target and turn.arrival.gate_id == target
    assert module.undo_depth == 1 and module.violations(state) == []
    module.on_event(undo_gate_change(0), state, FakeBus())
    assert module.assignment[turn_id] == old and module.undo_depth == 0
    assert module.violations(state) == []


def test_rejected_manual_moves_leave_the_plan_untouched() -> None:
    simulator, module = loaded()
    state = simulator.state
    wide = next(
        t
        for t in module.turns
        if t.arrival and t.aircraft.size is AircraftSize.WIDE and not t.locked(0)
    )
    narrow_gate = next(g.gate_id for g in module.gates if not g.fits(AircraftSize.WIDE))
    busy = next(t for t in module.turns if t is not wide and t.turn_id in module.assignment)
    before = dict(module.assignment)
    assert wide.arrival is not None
    for flight, gate in (
        (wide.arrival.flight_id, narrow_gate),
        (wide.arrival.flight_id, "Z99"),
        ("NOPE1", "A1"),
        (wide.arrival.flight_id, module.assignment[busy.turn_id]),
    ):
        module.on_event(gate_change_requested(0, flight, gate), state, FakeBus())
    module.on_event(undo_gate_change(0), state, FakeBus())
    assert module.assignment == before
    assert module.stats["rejected"] == 5 and module.undo_depth == 0
    assert "does not fit" in " ".join(module.rejections)


def test_aircraft_already_on_its_gate_cannot_be_moved() -> None:
    simulator, module = loaded()
    simulator.run(700)
    turn = next(t for t in module.turns if t.locked(700) and not t.finished(700))
    reason = module._check_move(simulator.state, turn, "R1")
    assert "already on its gate" in reason


def test_delay_prediction_marks_turns_at_risk() -> None:
    simulator, module = loaded(60)
    flight = simulator.state.flights[0].flight_id
    event = Event(0, EventType.DELAY_PREDICTED, flight, payload={"probability": 0.8, "minutes": 40})
    module.on_event(event, simulator.state, FakeBus())
    snapshot = module.snapshot(simulator.state)
    flagged = [e for row in snapshot["plan"].values() for e in row if e["at_risk"]]  # type: ignore[attr-defined]
    assert len(flagged) == 1


def test_no_free_stand_means_the_aircraft_is_held() -> None:
    config = DayConfig(
        n_flights=40, gates_domestic=1, gates_international=1, gates_wide=1, remote_stands=0
    )
    state = generate_day(7, config)
    module = GateModule()
    out = module.on_event(Event(0, EventType.SCHEDULE_LOADED), state, FakeBus())
    holds = [e for e in out if e.type is EventType.FLIGHT_DELAYED]
    assert holds and all(e.detail == "gate hold" for e in holds)
    placed = [t for t in module.turns if t.turn_id in module.assignment]
    problems = [v for v in module.violations(state) if not v.startswith("missing")]
    assert placed and problems == []


def test_held_day_runs_to_the_end() -> None:
    config = DayConfig(
        n_flights=40, gates_domestic=2, gates_international=2, gates_wide=2, remote_stands=0
    )
    state = generate_day(7, config)
    module = GateModule()
    simulator = Simulator(state, [ScheduleModule(), module])
    simulator.run(1439)
    assert module.stats["holds"] > 0
    assert [v for v in module.violations(state) if not v.startswith("missing")] == []


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 500), flights=st.integers(10, 60))
def test_random_small_days_get_valid_plans(seed: int, flights: int) -> None:
    state = generate_day(seed, DayConfig(n_flights=flights))
    module = GateModule()
    Simulator(state, [ScheduleModule(), module]).run(0)
    assert module.violations(state) == []
    assert all(f.gate_id is not None for f in state.flights)


def test_same_seed_gives_identical_logs_with_gates(tmp_path) -> None:  # type: ignore[no-untyped-def]
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    state = generate_day(7, DayConfig(n_flights=40))
    flight = next(f for f in state.arrivals() if f.est_arr > 300).flight_id
    for path in paths:
        simulate(7, 40, 900, str(path), delays=[f"{flight}@04:00+90"])
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert b"gate_assigned" in paths[0].read_bytes()
