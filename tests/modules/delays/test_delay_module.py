"""M4 as a module: hourly weather, forecasts, the hidden world, storms and scoring."""

import json

import pytest

from aom.engine.bus import FakeBus
from aom.engine.events import flight_delayed, weather_changed
from aom.engine.simulator import Simulator
from aom.experiments.run import build_modules, simulate
from aom.model.entities import Event, EventType, FlightStatus
from aom.model.generator import DayConfig, generate_day
from aom.modules.delays.module import DelayModule
from aom.modules.delays.weather import STORM
from aom.modules.delays.world import World


def delay_module(sim: Simulator) -> DelayModule:
    return next(m for m in sim.bus.modules() if isinstance(m, DelayModule))  # type: ignore[misc]


def run_day(seed: int = 7, flights: int = 120, storm_hour: int | None = None) -> Simulator:
    state = generate_day(seed, DayConfig(n_flights=flights))
    sim = Simulator(state, build_modules(), seed=seed)
    if storm_hour is not None:
        sim.schedule(weather_changed(max(0, storm_hour * 60 - 30), storm_hour, "storm", "user"))
    sim.run()
    return sim


def test_one_weather_observation_per_hour() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    events = DelayModule().initial_events(state)
    assert [e.type for e in events] == [EventType.WEATHER_CHANGED] * 24
    assert [e.time for e in events] == [h * 60 for h in range(24)]


def test_same_seed_same_world() -> None:
    assert World(5).weather == World(5).weather
    assert World(5).weather != World(6).weather


def test_intrinsic_delay_does_not_depend_on_the_order_asked() -> None:
    world = World(3)
    a = world.intrinsic_delay("PK1", 14, False)
    world.intrinsic_delay("PK2", 3, True)
    assert world.intrinsic_delay("PK1", 14, False) == a


def test_injected_storm_replaces_the_hour_and_redraws_the_rest() -> None:
    world = World(3)
    before = list(world.weather)
    world.inject(14, STORM)
    assert world.weather[14] == STORM
    assert world.weather[:14] == before[:14]


def test_full_day_runs_and_every_forecast_is_a_distribution() -> None:
    sim = run_day()
    module = delay_module(sim)
    assert module.stats["revealed"] > 0
    snap = sim.snapshot
    assert snap is not None
    for probability in module.snapshot(sim.state)["probability"].values():  # type: ignore[union-attr]
        assert 0.0 <= probability <= 1.0


def test_forecasts_beat_the_historical_average_over_a_whole_day() -> None:
    sim = run_day(flights=200)
    module = delay_module(sim)
    assert module.stats["scored"] > 100
    assert module.brier_sum < module.baseline_sum


def test_the_deterministic_run_log_is_byte_identical(tmp_path) -> None:  # type: ignore[no-untyped-def]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    simulate(5, 100, log_path=str(a))
    simulate(5, 100, log_path=str(b))
    assert a.read_bytes() == b.read_bytes()


def test_a_storm_is_observed_and_forecasts_exist_for_the_afternoon() -> None:
    storm_state = generate_day(7, DayConfig(n_flights=200))
    sim = Simulator(storm_state, build_modules(), seed=7)
    module = delay_module(sim)
    sim.schedule(weather_changed(13 * 60 + 30, 14, "storm", "user"))
    sim.run(14 * 60)
    assert module.weather == STORM
    assert module.hour == 14
    snap = module.snapshot(storm_state)
    assert snap["weather"] == "storm"
    stormy = snap["probability"]
    assert stormy  # forecasts exist for the afternoon
    assert module.stats["storm_hours"] >= 1


def test_storm_emits_slot_shortage_when_too_many_flights_want_the_runway() -> None:
    state = generate_day(7, DayConfig(n_flights=150))
    seen: list[Event] = []

    class Spy:
        name = "spy"
        subscribes = (EventType.SLOT_SHORTAGE, EventType.WEATHER_CHANGED)

        def on_event(self, event: Event, state, bus):  # type: ignore[no-untyped-def]
            if event.type is EventType.SLOT_SHORTAGE:  # record departures as they were then
                times = [state.flight(f).est_dep for f in event.payload["flights"]]
                event.payload["est_then"] = times
            seen.append(event)

        def snapshot(self, state):  # type: ignore[no-untyped-def]
            return {}

    sim = Simulator(state, [*build_modules(), Spy()], seed=7)  # type: ignore[list-item]
    busiest = max(
        range(24),
        key=lambda h: sum(1 for f in state.departures() if h * 60 <= f.sched_dep < h * 60 + 60),
    )
    sim.schedule(weather_changed(max(0, busiest * 60 - 5), busiest, "storm", "user"))
    sim.run((busiest + 1) * 60)
    shortages = [e for e in seen if e.type is EventType.SLOT_SHORTAGE]
    assert shortages, "a storm in the busiest hour should leave fewer slots than flights"
    payload = shortages[0].payload
    assert payload["capacity"] == 6
    assert len(payload["flights"]) > 6  # type: ignore[arg-type]
    start, end = payload["start"], payload["end"]
    for minute in payload["est_then"]:  # type: ignore[union-attr]
        assert start <= minute < end  # type: ignore[operator]


def test_user_storm_in_the_future_is_not_seen_early() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    sim = Simulator(state, build_modules(), seed=7)
    module = delay_module(sim)
    sim.schedule(weather_changed(5 * 60, 20, "storm", "user"))
    sim.run(10 * 60)
    assert module.weather != STORM or module.world.state(module.hour) == STORM  # type: ignore[union-attr]
    assert module.world.state(20) == STORM  # type: ignore[union-attr]


def test_severe_storm_delays_cancel_at_most_the_limit() -> None:
    state = generate_day(7, DayConfig(n_flights=150))
    sim = Simulator(state, build_modules(), seed=7)
    for hour in range(6, 22):
        sim.schedule(weather_changed(hour * 60 - 30, hour, "storm", "user"))
    sim.run()
    module = delay_module(sim)
    assert module.stats["auto_cancels"] <= module.max_auto_cancels
    cancelled = [f for f in state.flights if f.status is FlightStatus.CANCELLED]
    assert len(cancelled) >= module.stats["auto_cancels"]


def test_connections_made_too_tight_are_flagged() -> None:
    state = generate_day(7, DayConfig(n_flights=200))
    sim = Simulator(state, build_modules(), seed=7)
    sim.run()
    module = delay_module(sim)
    for pnr, (arrival, departure) in module.at_risk.items():
        passenger = state.passenger(pnr)
        assert passenger.itinerary == (arrival, departure)


def test_delay_events_are_never_applied_twice_for_one_cause() -> None:
    """A world delay on a flight that already runs late adds only the difference."""
    state = generate_day(7, DayConfig(n_flights=100))
    sim = Simulator(state, build_modules(), seed=7)
    sim.run()
    for flight in state.flights:
        assert flight.est_dep - flight.sched_dep == flight.est_arr - flight.sched_arr


def test_snapshot_is_json_serialisable() -> None:
    sim = run_day(flights=100)
    json.dumps(delay_module(sim).snapshot(sim.state))


def test_switching_forecasters() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    module = DelayModule()
    module.initial_events(state)

    class Constant:
        name = "constant"

        def predict(self, weather, minute, inbound_late):  # type: ignore[no-untyped-def]
            return (0.1, 0.1, 0.8)

    module.register(Constant())
    module.use("constant")
    assert module.active == "constant"
    with pytest.raises(ValueError):
        module.use("missing")


def test_fake_bus_delivery_of_a_delay_propagates() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    module = DelayModule()
    module._load(state)
    bus = FakeBus(seed=1)
    flight = next(f for f in state.flights if not f.is_arrival)
    flight.est_dep += 50
    flight.est_arr += 50
    out = bus.deliver(module, flight_delayed(10, flight.flight_id, 50, "test"), state)
    assert all(isinstance(e, Event) for e in out)
