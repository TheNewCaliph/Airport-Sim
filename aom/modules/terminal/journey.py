"""The passenger journey through the terminal as a Markov chain (Project Scope 5.6).

Each passenger moves between states with fixed probabilities until absorbed::

    arrived  -> check-in 0.60 | security 0.40 (checked in online)
    check-in -> security 1.00
    security -> gate     0.97 | security 0.03 (sent back for re-screening)
    gate     -> boarded  1.00

Two more absorbing states cover what can go wrong: ``missed`` (the flight left
first) and ``left`` (the flight was cancelled). Every passenger ends in exactly
one of the three absorbing states.

Arrival at the terminal follows a profile before each departure: about 30%
come 3 to 2 hours before, 50% 2 to 1 hours before and 20% in the last hour. A
storm shifts the profile later, because roads slow down.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

ARRIVED, CHECK_IN, SECURITY, GATE, BOARDED, MISSED, LEFT = range(7)
STATE_NAMES: tuple[str, ...] = (
    "arrived",
    "check-in",
    "security",
    "gate",
    "boarded",
    "missed",
    "left",
)
ABSORBING: tuple[int, ...] = (BOARDED, MISSED, LEFT)


@dataclass(frozen=True, slots=True)
class JourneyConfig:
    """The chain's probabilities and the arrival profile (illustrative; Scope 5.6)."""

    p_check_in: float = 0.60  # the rest checked in online and go straight to security
    p_rescreen: float = 0.03
    # (earliest, latest, share): minutes before departure that passengers reach the terminal
    profile: tuple[tuple[int, int, float], ...] = (
        (180, 120, 0.30),
        (120, 60, 0.50),
        (60, 30, 0.20),
    )
    storm_shift: int = 20  # minutes later that passengers arrive in a storm

    def __post_init__(self) -> None:
        for p in (self.p_check_in, self.p_rescreen):
            if not 0.0 <= p <= 1.0:
                raise ValueError("probabilities must lie in [0, 1]")
        total = 0.0
        for early, late, share in self.profile:
            if early <= late:
                raise ValueError("each profile band must run from earlier to later")
            total += share
        if abs(total - 1.0) > 1e-9:
            raise ValueError("arrival profile shares must sum to 1")


def transitions(config: JourneyConfig) -> tuple[tuple[int, int, float], ...]:
    """Every (from, to, probability) edge of the chain, for display and tests. O(1)."""
    return (
        (ARRIVED, CHECK_IN, config.p_check_in),
        (ARRIVED, SECURITY, 1.0 - config.p_check_in),
        (CHECK_IN, SECURITY, 1.0),
        (SECURITY, GATE, 1.0 - config.p_rescreen),
        (SECURITY, SECURITY, config.p_rescreen),
        (GATE, BOARDED, 1.0),
    )


def next_state(state: int, rng: random.Random, config: JourneyConfig) -> int:
    """Draw the state after ``state``. Absorbing states stay put. O(1)."""
    if state == ARRIVED:
        return CHECK_IN if rng.random() < config.p_check_in else SECURITY
    if state == CHECK_IN:
        return SECURITY
    if state == SECURITY:
        return SECURITY if rng.random() < config.p_rescreen else GATE
    if state == GATE:
        return BOARDED
    return state


def expected_screenings(config: JourneyConfig) -> float:
    """Mean number of passes through security: geometric, 1 / (1 - p_rescreen). O(1)."""
    return 1.0 / (1.0 - config.p_rescreen)


def arrival_offset(rng: random.Random, config: JourneyConfig, storm: bool = False) -> float:
    """Minutes before departure that one passenger reaches the terminal. O(bands)."""
    roll = rng.random()
    total = 0.0
    band = config.profile[-1]
    for candidate in config.profile:
        total += candidate[2]
        if roll < total:
            band = candidate
            break
    early, late, _ = band
    offset = rng.uniform(late, early)
    if storm:
        offset -= config.storm_shift
    return max(offset, 20.0)
