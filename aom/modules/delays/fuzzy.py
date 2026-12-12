"""Fuzzy-logic delay alerts (Project Scope 5.9; the course's final AI lecture).

Instead of hard thresholds ("alert if P > 0.5"), M4 turns a flight's expected
delay and delay probability into a graded alert: none, watch, warning or
critical.

1. **Fuzzify** with triangular membership functions: expected delay is
   on time / slightly late / very late; probability is unlikely / likely /
   almost certain. A value can belong partly to two sets.
2. **Mamdani rules**, AND = min, OR = max, e.g.
   "very late AND likely -> warning", "very late AND almost certain -> critical".
3. **Aggregate** each rule's clipped output set with max, and
4. **Defuzzify** by the centroid of the result on a 0-100 alert scale.
"""

from __future__ import annotations

from dataclasses import dataclass

Triangle = tuple[float, float, float]  # (left foot, peak, right foot)

DELAY_SETS: dict[str, Triangle] = {
    "on time": (-1.0, 0.0, 20.0),
    "slightly late": (10.0, 30.0, 60.0),
    "very late": (40.0, 90.0, 10_000.0),
}
PROBABILITY_SETS: dict[str, Triangle] = {
    "unlikely": (-1.0, 0.0, 0.4),
    "likely": (0.2, 0.5, 0.8),
    "almost certain": (0.6, 1.0, 2.0),
}
ALERT_SETS: dict[str, Triangle] = {
    "none": (-1.0, 0.0, 30.0),
    "watch": (20.0, 40.0, 60.0),
    "warning": (50.0, 70.0, 85.0),
    "critical": (75.0, 100.0, 200.0),
}
# (delay set, probability set, alert); None means "any" (an OR over that input).
RULES: tuple[tuple[str | None, str | None, str], ...] = (
    ("on time", None, "none"),
    (None, "unlikely", "none"),
    ("slightly late", "likely", "watch"),
    ("slightly late", "almost certain", "warning"),
    ("very late", "unlikely", "watch"),
    ("very late", "likely", "warning"),
    ("very late", "almost certain", "critical"),
)
LEVELS: tuple[str, ...] = ("none", "watch", "warning", "critical")


def triangle(x: float, shape: Triangle) -> float:
    """Membership of ``x`` in a triangular fuzzy set, in [0, 1]. O(1)."""
    left, peak, right = shape
    if x <= left or x >= right:
        return 0.0
    if x == peak:
        return 1.0
    if x < peak:
        return (x - left) / (peak - left)
    return (right - x) / (right - peak)


def fuzzify(value: float, sets: dict[str, Triangle]) -> dict[str, float]:
    """Membership of ``value`` in every set. O(sets)."""
    return {name: triangle(value, shape) for name, shape in sets.items()}


@dataclass(frozen=True, slots=True)
class Alert:
    """The crisp result and how it was reached."""

    score: float  # centroid on the 0-100 scale
    level: str
    strengths: dict[str, float]  # firing strength of each output set


def infer(expected_minutes: float, probability: float, steps: int = 101) -> Alert:
    """Mamdani inference with centroid defuzzification. O(rules * steps)."""
    delay = fuzzify(expected_minutes, DELAY_SETS)
    prob = fuzzify(probability, PROBABILITY_SETS)
    strength = {name: 0.0 for name in ALERT_SETS}
    for d, p, out in RULES:
        a = 1.0 if d is None else delay[d]
        b = 1.0 if p is None else prob[p]
        if d is None:
            fire = b
        elif p is None:
            fire = a
        else:
            fire = min(a, b)
        strength[out] = max(strength[out], fire)
    top = 0.0
    bottom = 0.0
    for k in range(steps):
        x = 100.0 * k / (steps - 1)
        mu = 0.0
        for name, shape in ALERT_SETS.items():
            mu = max(mu, min(strength[name], triangle(x, shape)))
        top += x * mu
        bottom += mu
    score = top / bottom if bottom > 0 else 0.0
    level = max(LEVELS, key=lambda name: triangle(score, ALERT_SETS[name]))
    return Alert(score, level, strength)
