"""Measure the success criteria of Scope 10.3 on this machine.

python -m aom.experiments.targets
"""

from __future__ import annotations

import json
import time
from typing import Any

from aom.experiments.harness import RESULTS, SEEDS, mean_sd


def measure() -> dict[str, Any]:
    """Time each target over the five seeds. O(several simulated days)."""
    from aom.engine.events import flight_cancelled
    from aom.engine.simulator import Simulator
    from aom.experiments.run import build_modules
    from aom.model.generator import DayConfig, generate_day
    from aom.modules.delays.module import DelayModule
    from aom.modules.gates.module import GateModule
    from aom.modules.rebooking.module import RebookingModule
    from aom.modules.schedule.module import ScheduleModule
    from aom.modules.slots.game import SlotFlight, SlotGame
    from aom.modules.slots.search import Options, Searcher

    plan, repair, rebook, tick, slot, ml_day = [], [], [], [], [], []
    for seed in SEEDS:
        state = generate_day(seed, DayConfig(n_flights=200))
        gates = GateModule()
        sim = Simulator(state, [ScheduleModule(), gates], seed=seed)
        start = time.perf_counter()
        sim.run(0)
        plan.append(time.perf_counter() - start)
        assert not gates.violations(state)

        # repair: time the GATE_CONFLICT handling of every repair in a day with delays
        from aom.engine.events import flight_delayed

        arrivals = sorted(state.arrivals(), key=lambda f: f.sched_arr)
        for flight in arrivals[10:60:7]:
            sim.schedule(
                flight_delayed(max(0, flight.sched_arr - 90), flight.flight_id, 45, "test")
            )
        original = gates._reconcile

        def wrapped(*args: Any, _orig: Any = original) -> Any:
            begin = time.perf_counter()
            out = _orig(*args)
            repair.append(time.perf_counter() - begin)
            return out

        gates._reconcile = wrapped  # type: ignore[method-assign, assignment]
        sim.run(16 * 60)

        # rebooking a full wide-body: the fullest departure of the day
        state = generate_day(seed, DayConfig(n_flights=200))
        module = RebookingModule()
        module._load(state)
        victim = max(state.departures(), key=lambda f: len(f.manifest))
        start = time.perf_counter()
        module.on_event(flight_cancelled(60, victim.flight_id, "test"), state, None)  # type: ignore[arg-type]
        rebook.append((time.perf_counter() - start, len(victim.manifest)))

        # forecasting: the delay module's work per tick across a whole day
        state = generate_day(seed, DayConfig(n_flights=200))
        delays = DelayModule()
        sim = Simulator(state, [ScheduleModule(), GateModule(), delays], seed=seed)
        sim.run(0)
        spent = [0.0]
        original_event = delays.on_event

        def timed_event(*args: Any, _orig: Any = original_event) -> Any:
            begin = time.perf_counter()
            out = _orig(*args)
            spent[0] += time.perf_counter() - begin
            return out

        delays.on_event = timed_event  # type: ignore[method-assign, assignment]
        ticks = 0
        while sim.state.now < 23 * 60 and sim.step_minute() is not None:
            ticks += 1
        tick.append(spent[0] / max(1, ticks))

        flights = tuple(SlotFlight(f"F{i}", i % 2, 600, 60.0 + 17 * i) for i in range(16))
        game = SlotGame(tuple(600 + 5 * k for k in range(12)), flights, late=690, seed=seed)
        searcher = Searcher(game, Options(node_budget=None, time_budget=1.0))
        start = time.perf_counter()
        searcher.iterative_deepening(game.initial())
        slot.append(time.perf_counter() - start)

        if delays.forecasters.get("ml") is not None:
            forecaster = delays.forecasters["ml"]
            start = time.perf_counter()
            cases = [(f.local_time, False, delays.context(f)) for f in state.flights]
            forecaster.predict_many(cases)  # type: ignore[attr-defined]
            ml_day.append(time.perf_counter() - start)

    def stat(values: list[float]) -> dict[str, float]:
        m, s = mean_sd(values)
        return {"mean_s": round(m, 4), "sd_s": round(s, 4), "max_s": round(max(values), 4)}

    whole_day = []
    for seed in SEEDS[:2]:
        state = generate_day(seed, DayConfig(n_flights=200))
        sim = Simulator(state, build_modules(), seed=seed)
        start = time.perf_counter()
        sim.run()
        whole_day.append(time.perf_counter() - start)
    return {
        "initial gate plan, 200 flights (target < 2 s)": stat(plan),
        "gate repair after a delay (target < 1 s)": stat(repair),
        "rebooking the fullest flight (target < 2 s for 300 seats)": {
            **stat([t for t, _ in rebook]),
            "passengers": [p for _, p in rebook],
        },
        "delay forecasting per tick (target < 50 ms)": stat(tick),
        "slot game move (budget 1 s)": stat(slot),
        "ML model, a whole day's flights (target < 1 s)": stat(ml_day)
        if ml_day
        else "model not trained",
        "whole simulated day, all modules, headless": stat(whole_day),
    }


def main() -> int:
    """Measure and save."""
    results = measure()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "targets.json").write_text(json.dumps(results, indent=2))
    for name, value in results.items():
        print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
