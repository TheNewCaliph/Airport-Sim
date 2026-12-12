"""Staffing plans: cohort scoring, checkpoints, annealing and hill climbing."""

import random

import pytest

from aom.modules.terminal.staffing import StaffingProblem, anneal, hill_climb


def problem(seed: int = 1, people: int = 6000) -> StaffingProblem:
    rng = random.Random(seed)
    passengers = []
    for _ in range(people):
        peak = 8 * 60 if rng.random() < 0.5 else 18 * 60
        arrive = max(0.0, min(1430.0, rng.gauss(peak, 90)))
        passengers.append((arrive, int(arrive) + rng.randint(40, 170)))
    return StaffingProblem.from_passengers(passengers, rate=5.0)


def test_cohorts_keep_every_passenger() -> None:
    p = problem(people=1234)
    assert sum(c for minute in p.arrivals for _, c, _ in minute) == 1234


def test_scoring_from_a_checkpoint_equals_scoring_from_scratch() -> None:
    p = problem()
    plan = tuple([3] * 24)
    whole = p.evaluate(plan)
    changed = plan[:10] + (5,) + plan[11:]
    partial = p.evaluate_from(changed, 10, whole)
    fresh = p.evaluate(changed)
    assert partial.cost == pytest.approx(fresh.cost)
    assert partial.missed == pytest.approx(fresh.missed)
    assert len(partial.checkpoints) == 24


def test_more_servers_never_increase_waiting() -> None:
    p = problem()
    waits = [p.evaluate(tuple([s] * 24)).wait for s in range(1, 9)]
    assert all(a >= b - 1e-6 for a, b in zip(waits, waits[1:], strict=False))


def test_neighbour_changes_one_hour_by_one_within_bounds() -> None:
    p = problem()
    rng = random.Random(2)
    plan = tuple([1] * 12 + [8] * 12)
    for _ in range(200):
        nxt, hour = p.neighbour(plan, rng)
        diff = [i for i in range(24) if nxt[i] != plan[i]]
        assert diff == [hour]
        assert abs(nxt[hour] - plan[hour]) == 1
        assert all(p.low <= v <= p.high for v in nxt)


def test_annealing_never_returns_worse_than_its_start_and_beats_a_fixed_plan() -> None:
    p = problem()
    start = p.demand_plan()
    result = anneal(p, start, random.Random(3), iterations=300)
    assert result.outcome.cost <= p.evaluate(start).cost + 1e-6
    assert result.outcome.cost < p.evaluate(tuple([8] * 24)).cost
    assert len(result.history) == 300
    assert list(result.history) == sorted(result.history, reverse=True)


def test_annealing_leaves_past_hours_alone() -> None:
    p = problem()
    start = tuple([4] * 24)
    result = anneal(p, start, random.Random(4), iterations=200, from_hour=12)
    assert result.plan[:12] == start[:12]


def test_hill_climbing_finds_a_valid_plan() -> None:
    p = problem()
    result = hill_climb(p, random.Random(5), restarts=3, iterations=60)
    assert len(result.plan) == 24
    assert result.outcome.cost == pytest.approx(p.evaluate(result.plan).cost)


def test_missed_passengers_are_counted_when_capacity_is_far_too_low() -> None:
    p = problem()
    assert p.evaluate(tuple([1] * 24)).missed > 0
    assert p.evaluate(tuple([8] * 24)).missed == 0
