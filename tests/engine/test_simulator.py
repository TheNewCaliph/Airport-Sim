"""Tests for the event loop, subscriptions, commands and the run log."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from aom.core.dynamic_array import DynamicArray
from aom.engine.bus import EventBus, FakeBus
from aom.engine.commands import CommandQueue
from aom.engine.events import flight_cancelled, flight_delayed
from aom.engine.runlog import RunLog
from aom.engine.simulator import Simulator
from aom.experiments.run import main, parse_clock, simulate
from aom.model.entities import Event, EventType, FlightStatus
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState


class Recorder:
    """Records every event it hears."""

    name = "recorder"
    subscribes = tuple(EventType)

    def __init__(self) -> None:
        self.heard: list[Event] = []

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> None:
        self.heard.append(event)

    def snapshot(self, state: AirportState) -> dict[str, object]:
        return {"heard": len(self.heard)}


def small_day() -> AirportState:
    return generate_day(7, DayConfig(n_flights=30))


def test_events_leave_in_time_priority_sequence_order() -> None:
    recorder = Recorder()
    Simulator(small_day(), [recorder]).run()
    keys = [e.sort_key for e in recorder.heard]
    assert keys == sorted(keys)
    assert sum(e.type is EventType.TICK for e in recorder.heard) == 1440


def test_every_flight_moves_once() -> None:
    state = small_day()
    simulator = Simulator(state)
    simulator.run()
    moved = sum(f.est_local_time < 1440 for f in state.flights)
    assert simulator.metrics["departed"] + simulator.metrics["arrived"] == moved


def test_event_in_the_past_is_rejected() -> None:
    simulator = Simulator(small_day())
    simulator.run(600)
    with pytest.raises(ValueError, match="before the clock"):
        simulator.schedule(Event(10, EventType.TICK))


def test_delayed_flight_moves_at_its_new_time_only() -> None:
    state = small_day()
    recorder = Recorder()
    simulator = Simulator(state, [recorder])
    flight = state.departures()[0]
    old = flight.sched_dep
    simulator.schedule(flight_delayed(old - 60, flight.flight_id, 40))
    simulator.run()
    moves = [
        e for e in recorder.heard if e.type is EventType.DEPARTURE and e.subject == flight.flight_id
    ]
    assert [e.time for e in moves] == [old + 40]
    assert flight.sched_dep == old
    assert flight.est_dep == old + 40


def test_cancelled_flight_never_moves() -> None:
    state = small_day()
    recorder = Recorder()
    simulator = Simulator(state, [recorder])
    flight = state.departures()[0]
    simulator.schedule(flight_cancelled(0, flight.flight_id))
    simulator.schedule(flight_cancelled(1, flight.flight_id))
    simulator.run()
    assert flight.status is FlightStatus.CANCELLED
    assert simulator.metrics["cancelled"] == 1
    assert simulator.metrics["ignored"] == 1
    assert not any(
        e.type is EventType.DEPARTURE and e.subject == flight.flight_id for e in recorder.heard
    )


def test_delay_needs_positive_minutes() -> None:
    state = small_day()
    simulator = Simulator(state)
    simulator.schedule(flight_delayed(0, state.flights[0].flight_id, 0))
    with pytest.raises(ValueError, match="positive"):
        simulator.run()


def test_command_lands_at_the_next_event_boundary() -> None:
    state = small_day()
    recorder = Recorder()
    simulator = Simulator(state, [recorder])
    simulator.run(200)
    flight = state.departures()[-1]
    simulator.commands.put(flight_cancelled(0, flight.flight_id))
    simulator.step()
    simulator.run(202)
    (cancel,) = [e for e in recorder.heard if e.type is EventType.FLIGHT_CANCELLED]
    assert cancel.time == 200


def test_pause_stops_processing() -> None:
    simulator = Simulator(small_day())
    simulator.pause()
    assert simulator.step() is None
    simulator.run()
    assert simulator.state.now == 0
    simulator.resume()
    snapshot = simulator.step_minute()
    assert snapshot is not None and snapshot.clock == 0


def test_command_queue_takes_commands_from_many_threads() -> None:
    queue = CommandQueue()
    threads = [
        threading.Thread(target=lambda: queue.put(Event(0, EventType.TICK))) for _ in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(queue.drain()) == 20
    assert queue.drain() == []


def test_duplicate_module_names_are_rejected() -> None:
    bus = EventBus()
    bus.register(Recorder())
    with pytest.raises(ValueError, match="duplicate"):
        bus.register(Recorder())


def test_fake_bus_returns_what_the_module_emits() -> None:
    assert FakeBus().deliver(Recorder(), Event(0, EventType.TICK), small_day()) == []


def test_snapshot_is_read_only() -> None:
    simulator = Simulator(small_day(), [Recorder()])
    snapshot = simulator.step_minute()
    assert snapshot is not None
    with pytest.raises(TypeError):
        snapshot.modules["recorder"]["heard"] = 0  # type: ignore[index]
    with pytest.raises(AttributeError):
        snapshot.clock = 5  # type: ignore[misc]


def test_same_seed_gives_identical_logs(tmp_path: Path) -> None:
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    flight = generate_day(7, DayConfig(n_flights=30)).departures()[0].flight_id
    for path in paths:
        simulate(7, 30, 720, str(path), delays=[f"{flight}@00:10+40"])
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert b"\r" not in paths[0].read_bytes()


def test_runner_writes_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    flight = generate_day(7, DayConfig(n_flights=30)).departures()[0].flight_id
    target = tmp_path / "out" / "m.csv"
    assert main(["--flights", "30", "--cancel", f"{flight}@00:05", "--csv", str(target)]) == 0
    assert "cancelled: 1" in capsys.readouterr().out
    assert target.read_text().startswith("seed,flights,events")


def test_parse_clock() -> None:
    assert parse_clock("14:05") == 845
    with pytest.raises(ValueError):
        parse_clock("24:00")


def test_ticks_stop_at_the_end_of_the_day() -> None:
    simulator = Simulator(small_day())
    simulator.run(10_000)
    assert simulator.snapshot is not None and simulator.snapshot.clock == 1439
    assert simulator.step_minute() is None


def test_speed_is_one_of_three() -> None:
    simulator = Simulator(small_day())
    simulator.set_speed(60)
    assert simulator.seconds_per_tick() == 1 / 60
    with pytest.raises(ValueError):
        simulator.set_speed(5)


def test_logs_match_across_processes(tmp_path: Path) -> None:
    flight = generate_day(7, DayConfig(n_flights=30)).departures()[0].flight_id
    outputs = []
    for hash_seed in ("1", "2"):
        path = tmp_path / f"{hash_seed}.jsonl"
        command = [sys.executable, "-m", "aom.experiments.run", "--flights", "30"]
        command += ["--until", "06:00", "--log", str(path), "--delay", f"{flight}@00:10+40"]
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        subprocess.run(command, check=True, env=env, capture_output=True)
        outputs.append(path.read_bytes())
    assert outputs[0] == outputs[1]


def test_log_rebuilds_every_flight_from_changes(tmp_path: Path) -> None:
    path = tmp_path / "day.jsonl"
    simulator = simulate(7, 30, 600, str(path))
    views: dict[str, object] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "snapshot":
            views.update({v["flight_id"]: v for v in record["flights_changed"]})
    assert simulator.snapshot is not None
    final = {v.flight_id: v.status for v in simulator.snapshot.flights}
    assert {k: v["status"] for k, v in views.items()} == final  # type: ignore[index]


def test_snapshot_accepts_our_dynamic_array(tmp_path: Path) -> None:
    class Lister(Recorder):
        name = "lister"

        def snapshot(self, state: AirportState) -> dict[str, object]:
            return {"ids": DynamicArray(["a", "b"])}

    log = RunLog(tmp_path / "l.jsonl")
    simulator = Simulator(small_day(), [Lister()], log=log)
    snapshot = simulator.step_minute()
    log.close()
    assert snapshot is not None and snapshot.modules["lister"]["ids"] == ("a", "b")  # type: ignore[index]
    assert '"ids":["a","b"]' in (tmp_path / "l.jsonl").read_text()


def test_calls_run_on_the_engine_thread_before_the_next_event() -> None:
    from aom.engine.simulator import Simulator
    from aom.model.generator import DayConfig, generate_day

    state = generate_day(3, DayConfig(n_flights=20))
    sim = Simulator(state, [], seed=3)
    seen: list[int] = []
    sim.call(lambda s: seen.append(s.now))
    sim.step()
    assert seen == [0]
    sim.step_minute()
    assert sim.metrics["queue"] > 0
