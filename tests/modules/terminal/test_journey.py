"""The journey Markov chain and the arrival profile."""

import random

import pytest

from aom.modules.terminal.journey import (
    ABSORBING,
    ARRIVED,
    BOARDED,
    CHECK_IN,
    GATE,
    SECURITY,
    JourneyConfig,
    arrival_offset,
    expected_screenings,
    next_state,
    transitions,
)


def test_every_state_s_outgoing_probabilities_sum_to_one() -> None:
    totals: dict[int, float] = {}
    for source, _, p in transitions(JourneyConfig()):
        totals[source] = totals.get(source, 0.0) + p
    assert totals == pytest.approx({ARRIVED: 1.0, CHECK_IN: 1.0, SECURITY: 1.0, GATE: 1.0})


def test_bad_configs_rejected() -> None:
    with pytest.raises(ValueError):
        JourneyConfig(p_check_in=1.5)
    with pytest.raises(ValueError):
        JourneyConfig(profile=((180, 120, 0.5), (120, 60, 0.4)))
    with pytest.raises(ValueError):
        JourneyConfig(profile=((60, 120, 1.0),))


def test_absorbing_states_stay_put() -> None:
    rng = random.Random(1)
    for state in ABSORBING:
        assert next_state(state, rng, JourneyConfig()) == state


def test_sampled_shares_match_the_chain() -> None:
    rng = random.Random(2)
    config = JourneyConfig()
    n = 20_000
    to_check_in = sum(next_state(ARRIVED, rng, config) == CHECK_IN for _ in range(n))
    rescreen = sum(next_state(SECURITY, rng, config) == SECURITY for _ in range(n))
    assert to_check_in / n == pytest.approx(0.60, abs=0.015)
    assert rescreen / n == pytest.approx(0.03, abs=0.005)
    assert next_state(GATE, rng, config) == BOARDED


def test_walks_always_end_absorbed_and_screenings_are_geometric() -> None:
    rng = random.Random(3)
    config = JourneyConfig()
    total_screenings = 0
    for _ in range(5000):
        state = ARRIVED
        while state not in ABSORBING:
            nxt = next_state(state, rng, config)
            if state == SECURITY:
                total_screenings += 1
            state = nxt
        assert state == BOARDED
    assert total_screenings / 5000 == pytest.approx(expected_screenings(config), abs=0.02)


def test_arrival_profile_bands_and_storm_shift() -> None:
    rng = random.Random(4)
    config = JourneyConfig()
    offsets = [arrival_offset(rng, config) for _ in range(20_000)]
    assert all(30 <= o <= 180 for o in offsets)
    early = sum(o >= 120 for o in offsets) / len(offsets)
    late = sum(o < 60 for o in offsets) / len(offsets)
    assert early == pytest.approx(0.30, abs=0.02)
    assert late == pytest.approx(0.20, abs=0.02)
    rng = random.Random(4)
    stormy = [arrival_offset(rng, config, storm=True) for _ in range(20_000)]
    assert sum(stormy) / len(stormy) < sum(offsets) / len(offsets) - 10
