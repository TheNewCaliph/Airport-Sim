"""Run one simulated day without the dashboard.

python -m aom.experiments.run --seed 7 --flights 300 --no-ui
python -m aom.experiments.run --delay PK301@14:00+40 --cancel PK305@09:00
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from aom.engine.bus import Module
from aom.engine.events import flight_cancelled, flight_delayed
from aom.engine.runlog import RunLog
from aom.engine.simulator import Simulator
from aom.model.entities import MINUTES_PER_DAY, clock
from aom.model.generator import DayConfig, generate_day
from aom.modules.gates.module import GateModule
from aom.modules.rebooking.module import RebookingModule
from aom.modules.schedule.module import ScheduleModule
from aom.modules.slots.module import SlotModule
from aom.modules.terminal.module import TerminalModule


def parse_clock(text: str) -> int:
    """``14:05`` as minutes after midnight. O(1)."""
    hours, _, minutes = text.partition(":")
    value = int(hours) * 60 + int(minutes or 0)
    if not 0 <= value < MINUTES_PER_DAY:
        raise ValueError(f"time out of range: {text}")
    return value


def build_modules() -> list[Module]:
    """The decision modules wired into the engine, in dispatch order. O(m)."""
    return [
        ScheduleModule(),
        GateModule(),
        # M4's DelayModule joins here once aom/modules/delays/module.py is on main.
        RebookingModule(),
        TerminalModule(),
        SlotModule(),
    ]


def simulate(
    seed: int,
    flights: int,
    until: int = MINUTES_PER_DAY - 1,
    log_path: str | None = None,
    delays: list[str] | None = None,
    cancellations: list[str] | None = None,
) -> Simulator:
    """Generate a day, script any disruptions and run it. O(e log q) plus handlers."""
    state = generate_day(seed, DayConfig(n_flights=flights))
    log = RunLog(log_path) if log_path else None
    try:
        simulator = Simulator(state, build_modules(), seed=seed, log=log)
        for text in delays or []:
            flight_id, _, rest = text.partition("@")
            when, _, minutes = rest.partition("+")
            state.flight(flight_id)  # fail early on an unknown id
            simulator.schedule(flight_delayed(parse_clock(when), flight_id, int(minutes), "script"))
        for text in cancellations or []:
            flight_id, _, when = text.partition("@")
            state.flight(flight_id)
            simulator.schedule(flight_cancelled(parse_clock(when), flight_id, "script"))
        simulator.run(until)
    finally:
        if log is not None:
            log.close()
    return simulator


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the day and report. O(e log q) plus handlers."""
    parser = argparse.ArgumentParser(description="Run one AOM day headless.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--flights", type=int, default=200)
    parser.add_argument("--until", type=parse_clock, default=MINUTES_PER_DAY - 1)
    parser.add_argument("--no-ui", action="store_true", help="accepted; this runner is headless")
    parser.add_argument("--log", help="write a JSON-lines run log to this file")
    parser.add_argument("--csv", help="write the run's metrics to this CSV file")
    parser.add_argument("--delay", action="append", metavar="ID@HH:MM+MIN")
    parser.add_argument("--cancel", action="append", metavar="ID@HH:MM")
    args = parser.parse_args(argv)

    simulator = simulate(args.seed, args.flights, args.until, args.log, args.delay, args.cancel)
    print(simulator.state.summary())
    print(f"stopped at {clock(simulator.state.now)}")
    for name, value in simulator.metrics.items():
        print(f"  {name}: {value}")
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["seed", "flights", *simulator.metrics])
            writer.writerow([args.seed, args.flights, *simulator.metrics.values()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
