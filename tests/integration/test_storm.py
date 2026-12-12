"""Sprint 3 storm scenario, headless: a 14:00 storm runs through every module.

WEATHER_CHANGED (storm) -> SLOT_SHORTAGE (M4) -> SLOT_ALLOCATED (M7), with flights
delayed, and two runs with the same seed log the same day.
"""

from __future__ import annotations

import json
from pathlib import Path

from aom.engine.events import weather_changed
from aom.engine.runlog import RunLog
from aom.engine.simulator import Simulator
from aom.experiments.run import build_modules
from aom.model.generator import DayConfig, generate_day

STORM_HOUR = 14


def storm_day(path: Path, seed: int = 7, flights: int = 300) -> list[dict[str, object]]:
    state = generate_day(seed, DayConfig(n_flights=flights))
    with RunLog(path) as log:
        sim = Simulator(state, build_modules(), seed=seed, log=log)
        sim.schedule(weather_changed(STORM_HOUR * 60 - 30, STORM_HOUR, "storm", "user"))
        sim.run()
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    return [r for r in records if r["kind"] == "event"]


def first(events: list[dict[str, object]], kind: str, **match: object) -> int:
    for i, e in enumerate(events):
        if e["type"] == kind and all(e.get(k) == v for k, v in match.items()):
            return i
    raise AssertionError(f"no {kind} {match} in the log")


def test_storm_runs_through_m4_and_m7(tmp_path: Path) -> None:
    events = storm_day(tmp_path / "storm.jsonl")
    storm = first(events, "weather_changed", detail="storm")
    shortage = first(events[storm:], "slot_shortage") + storm
    allocated = first(events[shortage:], "slot_allocated") + shortage
    assert storm < shortage < allocated
    assert any(e["type"] == "flight_delayed" for e in events[shortage:])


def test_same_seed_storm_logs_identically(tmp_path: Path) -> None:
    a = storm_day(tmp_path / "a.jsonl", flights=150)
    b = storm_day(tmp_path / "b.jsonl", flights=150)
    assert a == b
