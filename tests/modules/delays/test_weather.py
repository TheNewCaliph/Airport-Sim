"""Markov weather: rows of P^k sum to 1 and converge to the stationary distribution."""

import random

import pytest

from aom.modules.delays.weather import (
    CLEAR,
    STORM,
    TRANSITIONS,
    check_matrix,
    forecast,
    matrix_power,
    point_mass,
    sample_day,
    stationary,
    step,
)


def test_matrix_is_valid() -> None:
    check_matrix(TRANSITIONS)


def test_bad_matrix_rejected() -> None:
    with pytest.raises(ValueError):
        check_matrix(((0.5, 0.4, 0.2), (0.3, 0.6, 0.1), (0.1, 0.4, 0.5)))
    with pytest.raises(ValueError):
        check_matrix(((0.5, 0.5), (0.3, 0.6, 0.1)))


@pytest.mark.parametrize("k", [0, 1, 2, 5, 24, 100])
def test_rows_of_power_sum_to_one(k: int) -> None:
    for row in matrix_power(TRANSITIONS, k):
        assert sum(row) == pytest.approx(1.0)


def test_power_zero_is_identity_and_one_is_the_matrix() -> None:
    assert matrix_power(TRANSITIONS, 0)[1] == (0.0, 1.0, 0.0)
    assert matrix_power(TRANSITIONS, 1) == TRANSITIONS


def test_one_hour_forecast_is_the_matrix_row() -> None:
    assert forecast(point_mass(STORM), 1) == pytest.approx(TRANSITIONS[STORM])


def test_forecast_by_squaring_equals_repeated_steps() -> None:
    dist = point_mass(CLEAR)
    for _ in range(7):
        dist = step(dist)
    assert forecast(point_mass(CLEAR), 7) == pytest.approx(dist)


def test_converges_to_the_stationary_distribution() -> None:
    pi = stationary()
    assert sum(pi) == pytest.approx(1.0)
    assert step(pi) == pytest.approx(pi)  # pi P = pi
    for start in range(3):
        far = forecast(point_mass(start), 200)
        assert far == pytest.approx(pi, abs=1e-9)


def test_sampled_day_has_the_right_shape() -> None:
    day = sample_day(random.Random(1), CLEAR, 24)
    assert len(day) == 24
    assert day[0] == CLEAR
    assert all(0 <= s <= 2 for s in day)


def test_sampling_matches_the_chain_in_the_long_run() -> None:
    rng = random.Random(5)
    counts = [0, 0, 0]
    for s in sample_day(rng, CLEAR, 40_000):
        counts[s] += 1
    pi = stationary()
    for k in range(3):
        assert counts[k] / 40_000 == pytest.approx(pi[k], abs=0.02)
