"""M6 as a module, over whole simulated days."""

import json

from aom.engine.events import flight_cancelled, weather_changed
from aom.engine.simulator import Simulator
from aom.model.entities import EventType
from aom.model.generator import DayConfig, generate_day
from aom.modules.gates.module import GateModule
from aom.modules.rebooking.module import RebookingModule
from aom.modules.schedule.module import ScheduleModule
from aom.modules.terminal.journey import BOARDED, LEFT, MISSED
from aom.modules.terminal.module import TerminalModule


def run(flights: int = 80, until: int = 1439, storm: int | None = None, cancel: bool = False):  # type: ignore[no-untyped-def]
    state = generate_day(7, DayConfig(n_flights=flights))
    terminal = TerminalModule(iterations=150)
    sim = Simulator(state, [ScheduleModule(), GateModule(), RebookingModule(), terminal], seed=7)
    if storm is not None:
        sim.schedule(weather_changed(storm * 60, storm, "storm", "world"))
    if cancel:
        victim = max(state.departures(), key=lambda f: len(f.manifest))
        sim.schedule(flight_cancelled(max(0, victim.sched_dep - 150), victim.flight_id, "test"))
    sim.run(until)
    return sim, terminal


def test_a_day_ends_with_departed_passengers_absorbed() -> None:
    sim, terminal = run()
    assert terminal.sim is not None
    for flight in sim.state.departures():
        if flight.status.value != "departed":
            continue
        for traveller in terminal.sim.travellers(flight.flight_id):
            assert traveller.state in (BOARDED, MISSED, LEFT)


def test_plans_are_within_bounds_and_snapshot_is_json() -> None:
    sim, terminal = run(until=600)
    snap = terminal.snapshot(sim.state)
    json.dumps(snap)
    assert len(snap["lane_plan"]) == 24  # type: ignore[arg-type]
    assert all(1 <= v <= 8 for v in snap["lane_plan"])  # type: ignore[union-attr]
    assert all(2 <= v <= 24 for v in snap["counter_plan"])  # type: ignore[union-attr]


def test_storm_delays_arrivals_and_replans_from_that_hour() -> None:
    _, calm = run(until=14 * 60)
    _, stormy = run(storm=14, until=14 * 60 + 1)
    assert stormy.storm_hours == [14]
    assert calm.lane_search is not None and stormy.lane_search is not None
    assert stormy.sim is not None and calm.sim is not None
    assert stormy.sim.lane_plan[:14] == calm.sim.lane_plan[:14]


def test_cancelled_passengers_leave_and_rebooked_ones_re_enter_at_security() -> None:
    sim, terminal = run(cancel=True, until=1439)
    assert terminal.sim is not None
    assert terminal.sim.counts[LEFT] > 0
    re_entered = [
        t
        for group in terminal.sim.by_flight.values()
        for t in group
        if t.start == 2 and not sim.state.passenger(t.pnr).is_connecting
    ]
    assert re_entered, "rebooked passengers must re-enter the terminal at security"


def test_manual_lane_change_sticks() -> None:
    sim, terminal = run(until=60)
    terminal.set_lanes(20, 7)
    assert terminal.sim is not None and terminal.sim.lane_plan[20] == 7


def test_gate_events_are_recorded() -> None:
    sim, terminal = run(until=5)
    flight = next(f for f in sim.state.departures() if f.gate_id)
    assert terminal.gates.get(flight.flight_id) == flight.gate_id
    assert EventType.GATE_ASSIGNED in terminal.subscribes
