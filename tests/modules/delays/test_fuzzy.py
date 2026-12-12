"""Fuzzy delay alerts: memberships, rules and centroid defuzzification."""

import pytest

from aom.modules.delays.fuzzy import (
    ALERT_SETS,
    DELAY_SETS,
    LEVELS,
    fuzzify,
    infer,
    triangle,
)


def test_triangle_membership() -> None:
    shape = (0.0, 10.0, 20.0)
    assert triangle(10, shape) == 1.0
    assert triangle(5, shape) == 0.5
    assert triangle(15, shape) == 0.5
    assert triangle(0, shape) == 0.0 and triangle(25, shape) == 0.0


def test_a_value_can_belong_partly_to_two_sets() -> None:
    m = fuzzify(15.0, DELAY_SETS)
    assert 0 < m["on time"] < 1 and 0 < m["slightly late"] < 1
    assert m["very late"] == 0.0


@pytest.mark.parametrize(
    ("minutes", "probability", "level"),
    [(0, 0.05, "none"), (30, 0.5, "watch"), (90, 0.5, "warning"), (110, 0.95, "critical")],
)
def test_clear_cases(minutes: float, probability: float, level: str) -> None:
    assert infer(minutes, probability).level == level


def test_alert_grows_with_delay_and_probability() -> None:
    scores = [infer(m, 0.8).score for m in (0, 20, 40, 60, 90, 120)]
    assert scores == sorted(scores)
    scores = [infer(80, p).score for p in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert scores == sorted(scores)


def test_outputs_stay_on_the_scale() -> None:
    for m in range(0, 200, 7):
        for p in (0.0, 0.25, 0.5, 0.75, 1.0):
            alert = infer(m, p)
            assert 0.0 <= alert.score <= 100.0
            assert alert.level in LEVELS
    assert set(ALERT_SETS) == set(LEVELS)
