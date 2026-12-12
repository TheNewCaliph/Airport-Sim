"""AI experiments (Scope 10.1): CSP techniques, search strategies, heuristic
strength, alpha-beta pruning, gate repair, staffing and delay prediction.

python -m aom.experiments.ai             # everything
python -m aom.experiments.ai --only csp  # one experiment
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

from aom.experiments.harness import SEEDS, figure, finish, mean_sd, save, summarise, timed
from aom.model.generator import DayConfig, generate_day

# --------------------------------------------------------------------- CSP


def csp(
    sizes: tuple[int, ...] = (50, 100, 200, 300, 400, 600),
    node_limit: int = 30_000,
    tight: bool = False,
) -> list[dict[str, Any]]:
    """Plain backtracking, then + forward checking, + MRV/LCV, + AC-3, on whole days.

    Normally bigger days get proportionally more gates. With ``tight`` the airport
    keeps its 28 stands while the day grows, which makes the problem hard.
    """
    from aom.modules.gates.csp import solve
    from aom.modules.gates.module import GateModule

    variants = {
        "plain backtracking": dict(forward_checking=False, mrv=False, lcv=False, use_ac3=False),
        "+ forward checking": dict(forward_checking=True, mrv=False, lcv=False, use_ac3=False),
        "+ MRV and LCV": dict(forward_checking=True, mrv=True, lcv=True, use_ac3=False),
        "+ AC-3": dict(forward_checking=True, mrv=True, lcv=True, use_ac3=True),
    }
    rows = []
    for seed in SEEDS:
        for n in sizes:
            scale = 1.0 if tight else max(n, 200) / 200  # bigger days get more gates
            config = DayConfig(
                n_flights=n,
                gates_domestic=max(2, round(8 * scale)),
                gates_international=max(2, round(8 * scale)),
                gates_wide=max(2, round(6 * scale)),
                remote_stands=max(2, round(6 * scale)),
            )
            state = generate_day(seed, config)
            module = GateModule()
            module._load(state)
            active, neighbors = module._problem(state)
            domains = [module._domain[t.turn_id] for t in active]
            cost = module._cost(active)
            for name, flags in variants.items():
                start = time.perf_counter()
                result = solve(domains, neighbors, cost=cost, node_limit=node_limit, **flags)
                seconds = time.perf_counter() - start
                rows.append(
                    {
                        "seed": seed,
                        "flights": n,
                        "turns": len(active),
                        "variant": name,
                        "nodes": result.nodes,
                        "backtracks": result.backtracks,
                        "pruned": result.pruned,
                        "solved": int(result.assignment is not None),
                        "hit_limit": int(result.hit_limit),
                        "seconds": seconds,
                    }
                )
    summary = summarise(
        rows, ["variant", "flights"], ["nodes", "backtracks", "solved", "hit_limit", "seconds"]
    )
    name = "csp_tight" if tight else "csp"
    save(name, rows, summary)
    fig, ax = figure(name)
    for variant in variants:
        points = [r for r in summary if r["variant"] == variant]
        ax.plot(
            [r["flights"] for r in points], [r["nodes"] for r in points], marker="o", label=variant
        )
    ax.axhline(node_limit, color="#999", linestyle="--", label="node limit")
    ax.set_yscale("log")
    ax.set_xlabel("flights in the day")
    ax.set_ylabel("assignments tried (nodes)")
    ax.set_title(
        "Gate CSP, 28 stands for every day size"
        if tight
        else "Gate CSP: each technique cuts the search"
    )
    ax.legend(fontsize=7)
    finish(fig, name)
    return summary


def csp_tight() -> list[dict[str, Any]]:
    """The CSP experiment on a fixed airport, where days get hard to fit."""
    return csp(sizes=(220, 240, 260, 280, 300), tight=True)


# ------------------------------------------------------------------ search


def _requests(seed: int, count: int) -> tuple[Any, list[Any]]:
    from aom.modules.rebooking.network import NetworkConfig, generate_network
    from aom.modules.rebooking.search import RebookingRequest

    network = generate_network(NetworkConfig(seed=seed))
    rng = random.Random(seed)
    requests = []
    n = len(network.airports)
    for i in range(count):
        origin, dest = rng.sample(range(n), 2)
        ready = rng.randrange(6 * 60, 18 * 60)
        requests.append(RebookingRequest(f"P{i}", origin, dest, ready, ready + 180))
    return network, requests


def search(count: int = 60) -> list[dict[str, Any]]:
    """Every rebooking search on the same random requests: expansions, memory, cost, legs."""
    from aom.modules.rebooking.search import RebookingProblem, algorithm_names, get_algorithm

    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        network, requests = _requests(seed, count)
        for name in algorithm_names():
            algorithm = get_algorithm(name)
            for request in requests:
                result = algorithm(RebookingProblem(network, request))
                rows.append(
                    {
                        "seed": seed,
                        "algorithm": name,
                        "found": int(result.found),
                        "expanded": result.stats.expanded,
                        "generated": result.stats.generated,
                        "max_frontier": result.stats.max_frontier,
                        "cost": result.cost if result.found else 0.0,
                        "legs": result.legs,
                        "ms": result.stats.seconds * 1000,
                    }
                )
    summary = summarise(
        rows,
        ["algorithm"],
        ["found", "expanded", "generated", "max_frontier", "cost", "legs", "ms"],
    )
    # optimality check across every request: A* never costs more than UCS
    by_key: dict[tuple[int, int, str], float] = {}
    worse = 0
    for index, row in enumerate(rows):
        if row["algorithm"] in ("UCS", "A*"):
            key = (int(row["seed"]), index % count, str(row["algorithm"]))
            by_key[key] = float(row["cost"])
    for (seed, i, name), cost in by_key.items():
        if name == "A*" and cost > by_key.get((seed, i, "UCS"), cost) + 1e-9:
            worse += 1
    summary.append({"algorithm": "check", "A* costlier than UCS (requests)": worse})
    save("search", rows, summary)
    fig, ax = figure("search")
    names = [r["algorithm"] for r in summary if r["algorithm"] != "check"]
    ax.bar(names, [r["expanded"] for r in summary if r["algorithm"] != "check"], color="#2563eb")
    ax.set_ylabel("nodes expanded per passenger (mean)")
    ax.set_title("Rebooking searches on the same requests")
    finish(fig, "search")
    return summary


def heuristic(count: int = 100) -> list[dict[str, Any]]:
    """A* with h = 0 (that is UCS) against the great-circle heuristic."""
    from aom.modules.rebooking.heuristics import haversine_heuristic, zero_heuristic
    from aom.modules.rebooking.search import RebookingProblem, astar

    rows = []
    for seed in SEEDS:
        network, requests = _requests(seed + 100, count)
        for request in requests:
            for name, make in (("h = 0", zero_heuristic), ("great-circle h", haversine_heuristic)):
                problem = RebookingProblem(network, request)
                result = astar(problem, make(network, request.dest))
                rows.append(
                    {
                        "seed": seed,
                        "heuristic": name,
                        "expanded": result.stats.expanded,
                        "cost": result.cost if result.found else 0.0,
                    }
                )
    summary = summarise(rows, ["heuristic"], ["expanded", "cost"])
    zero = next(r for r in summary if r["heuristic"] == "h = 0")["expanded"]
    real = next(r for r in summary if r["heuristic"] == "great-circle h")["expanded"]
    summary.append({"heuristic": "saving", "expansions_saved_share": round(1 - real / zero, 4)})
    save("heuristic", rows, summary)
    return summary


# ----------------------------------------------------------------- pruning


def pruning(slots: int = 12, per_side: int = 8, depth: int = 6) -> list[dict[str, Any]]:
    """Minimax; alpha-beta; + move ordering; + transposition table. Nodes at a fixed
    depth, and the depth each reaches in one second."""
    from aom.modules.slots.game import SlotFlight, SlotGame
    from aom.modules.slots.search import Options, Searcher

    variants = {
        "minimax": Options(pruning=False, table=False, ordering=False, node_budget=None),
        "alpha-beta": Options(table=False, ordering=False, node_budget=None),
        "+ move ordering": Options(table=False, node_budget=None),
        "+ transposition table": Options(node_budget=None),
    }
    rows = []
    for seed in SEEDS:
        rng = random.Random(seed)
        flights = tuple(
            SlotFlight(f"F{i}", i % 2, 600 + 5 * rng.randrange(0, 2), float(rng.randint(60, 320)))
            for i in range(2 * per_side)
        )
        game = SlotGame(
            tuple(600 + 5 * k for k in range(slots)), flights, late=600 + 5 * slots + 30, seed=seed
        )
        state = game.initial()
        for name, options in variants.items():
            searcher = Searcher(game, options)
            start = time.perf_counter()
            _, value = searcher.best_move(state, depth)
            seconds = time.perf_counter() - start
            timed_options = Options(
                pruning=options.pruning,
                table=options.table,
                ordering=options.ordering,
                node_budget=None,
                time_budget=1.0,
            )
            deepening = Searcher(game, timed_options)
            deepening.iterative_deepening(state)
            rows.append(
                {
                    "seed": seed,
                    "variant": name,
                    "nodes": searcher.stats.nodes,
                    "value": value,
                    "seconds": seconds,
                    "depth_in_1s": deepening.stats.depth,
                }
            )
    summary = summarise(rows, ["variant"], ["nodes", "seconds", "depth_in_1s"])
    values_agree = all(len({r["value"] for r in rows if r["seed"] == s}) == 1 for s in SEEDS)
    summary.append(
        {"variant": "check", "same value in every variant": values_agree, "depth": depth}
    )
    save("pruning", rows, summary)
    fig, ax = figure("pruning")
    names = list(variants)
    ax.bar(
        names,
        [next(r for r in summary if r["variant"] == n)["nodes"] for n in names],
        color="#7c3aed",
    )
    ax.set_yscale("log")
    ax.set_ylabel(f"nodes searched at depth {depth}")
    ax.set_title("Slot game: pruning, ordering and the table")
    ax.tick_params(axis="x", labelsize=7)
    finish(fig, "pruning")
    return summary


# ------------------------------------------------------------- gate repair


def gate_repair(delays_per_day: int = 6) -> list[dict[str, Any]]:
    """After a delay causes a clash: min-conflicts from the current plan vs solving afresh."""
    from aom.engine.simulator import Simulator
    from aom.modules.gates.csp import solve
    from aom.modules.gates.module import GateModule
    from aom.modules.gates.repair import count_conflicts, min_conflicts
    from aom.modules.schedule.module import ScheduleModule

    rows = []
    for seed in SEEDS:
        state = generate_day(seed, DayConfig(n_flights=200))
        module = GateModule()
        sim = Simulator(state, [ScheduleModule(), module], seed=seed)
        sim.run(6 * 60)
        rng = random.Random(seed)
        tried = 0
        candidates = [
            t for t in module.turns if t.arrival is not None and t.arrival.est_arr > state.now + 30
        ]
        rng.shuffle(candidates)
        for turn in candidates:
            if tried >= delays_per_day:
                break
            leg = turn.arrival
            assert leg is not None
            minutes = rng.randint(30, 90)
            leg.est_dep += minutes
            leg.est_arr += minutes
            active, neighbors = module._problem(state)
            before = [module._gate_index[module.assignment[t.turn_id]] for t in active]
            if count_conflicts(before, neighbors) == 0:
                leg.est_dep -= minutes
                leg.est_arr -= minutes
                continue
            tried += 1
            fixed = [t.locked(state.now) for t in active]
            cost = module._cost(active)
            domains = [
                [before[i]] if fixed[i] else module._domain[t.turn_id] for i, t in enumerate(active)
            ]
            repaired, repair_s = timed(
                lambda: min_conflicts(domains, neighbors, before, fixed, random.Random(seed), cost)
            )
            fresh, fresh_s = timed(lambda: solve(domains, neighbors, cost=cost, node_limit=200_000))
            moved_repair = sum(
                1 for a, b in zip(before, repaired.assignment, strict=True) if a != b
            )
            moved_fresh = (
                sum(1 for a, b in zip(before, fresh.assignment, strict=True) if a != b)
                if fresh.assignment is not None
                else len(active)
            )
            rows.append(
                {
                    "seed": seed,
                    "delay": minutes,
                    "turns": len(active),
                    "repair_ms": repair_s * 1000,
                    "repair_moved": moved_repair,
                    "repair_ok": int(repaired.conflicts_left == 0),
                    "fresh_ms": fresh_s * 1000,
                    "fresh_moved": moved_fresh,
                    "fresh_ok": int(fresh.assignment is not None),
                }
            )
            leg.est_dep -= minutes
            leg.est_arr -= minutes
    summary = summarise(
        [dict(r, all="all") for r in rows],
        ["all"],
        ["repair_ms", "repair_moved", "repair_ok", "fresh_ms", "fresh_moved", "fresh_ok", "turns"],
    )
    save("gate_repair", rows, summary)
    fig, ax = figure("gate_repair")
    s = summary[0]
    ax.bar(
        ["min-conflicts", "solve afresh"],
        [s["repair_moved"], s["fresh_moved"]],
        color=["#16a34a", "#94a3b8"],
    )
    ax.set_ylabel("flights moved to another gate (mean)")
    ax.set_title(f"Repairing one delay: {s['repair_ms']:.0f} ms vs {s['fresh_ms']:.0f} ms")
    finish(fig, "gate_repair")
    return summary


# ---------------------------------------------------------------- staffing


def staffing(iterations: int = 500) -> list[dict[str, Any]]:
    """Simulated annealing vs hill climbing with restarts vs the fixed demand rule."""
    from aom.modules.terminal.module import TerminalModule
    from aom.modules.terminal.staffing import anneal, hill_climb

    rows = []
    for seed in SEEDS:
        state = generate_day(seed, DayConfig(n_flights=200))
        module = TerminalModule(iterations=1)
        module._load(state)
        security, _ = module.problems()
        fixed = security.demand_plan()
        rng = random.Random(seed)
        results = {
            "fixed plan (demand rule)": (security.evaluate(fixed), 0.0),
            "hill climbing (5 restarts)": timed(
                lambda: (
                    hill_climb(
                        security, rng, restarts=5, iterations=iterations // 5, start=fixed
                    ).outcome
                )
            ),
            "simulated annealing": timed(lambda: anneal(security, fixed, rng, iterations).outcome),
            "all lanes open": (security.evaluate(tuple([8] * 24)), 0.0),
        }
        for name, (outcome, seconds) in results.items():
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "cost": outcome.cost,
                    "wait_min": outcome.wait,
                    "missed": outcome.missed,
                    "lane_hours": outcome.servers,
                    "seconds": seconds,
                }
            )
    summary = summarise(rows, ["method"], ["cost", "wait_min", "missed", "lane_hours", "seconds"])
    save("staffing", rows, summary)
    fig, ax = figure("staffing")
    ax.bar([r["method"] for r in summary], [r["cost"] for r in summary], color="#0ea5e9")
    ax.set_ylabel("total cost J (mean over 5 days)")
    ax.set_title("Security staffing plans")
    ax.tick_params(axis="x", labelsize=7)
    finish(fig, "staffing")
    return summary


# ------------------------------------------------------- delay prediction


def delays() -> list[dict[str, Any]]:
    """The Bayesian network over simulated history and over whole simulated days."""
    from aom.engine.simulator import Simulator
    from aom.experiments.run import build_modules
    from aom.modules.delays.module import DelayModule
    from aom.modules.delays.training import train

    rows = []
    for seed in SEEDS:
        _, report = train(seed)
        state = generate_day(seed, DayConfig(n_flights=200))
        modules = [m for m in build_modules() if m.name in ("schedule", "gates", "delays")]
        sim = Simulator(state, modules, seed=seed)
        sim.run()
        module = next(m for m in sim.bus.modules() if isinstance(m, DelayModule))
        scored = module.stats["scored"]
        rows.append(
            {
                "seed": seed,
                "held_out_prior": report.brier_prior,
                "held_out_learned": report.brier_learned,
                "held_out_baseline": report.brier_baseline,
                "held_out_accuracy": report.accuracy_learned,
                "day_brier": module.brier_sum / scored,
                "day_baseline": module.baseline_sum / scored,
                "day_accuracy": module.stats["correct"] / scored,
                "propagated": module.stats["propagated"],
            }
        )
    summary = summarise(
        [dict(r, all="all") for r in rows],
        ["all"],
        [k for k in rows[0] if k != "seed"],
    )
    save("delays", rows, summary)
    return summary


EXPERIMENTS = {
    "csp": csp,
    "csp_tight": csp_tight,
    "search": search,
    "heuristic": heuristic,
    "pruning": pruning,
    "gate_repair": gate_repair,
    "staffing": staffing,
    "delays": delays,
}


def main(argv: list[str] | None = None) -> int:
    """Run the AI experiments."""
    parser = argparse.ArgumentParser(description="AOM AI experiments")
    parser.add_argument("--only", choices=list(EXPERIMENTS))
    args = parser.parse_args(argv)
    for name, run in EXPERIMENTS.items():
        if args.only and name != args.only:
            continue
        start = time.perf_counter()
        run()
        print(f"{name}: {time.perf_counter() - start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["mean_sd"]
