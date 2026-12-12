"""Min-conflicts repair after delays (Project Scope 5.2).

Solving from scratch would reshuffle gates whose passengers have already been
told where to go. Min-conflicts instead starts from the current plan, picks a
turn that clashes with a neighbour and moves it to the gate with the fewest
clashes, preferring to stay put, then to stay where the plan was before the
repair began. It stops at zero conflicts or after 10,000 steps.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from aom.modules.gates.csp import Cost

MAX_STEPS = 10_000
WALK_CHANCE = 0.15  # on a plateau, sometimes take a random value to escape it


@dataclass(slots=True)
class RepairResult:
    """The repaired plan and how it got there."""

    assignment: list[int]
    steps: int
    moved: list[int]  # variables whose value differs from the plan before repair
    conflicts_left: int


def conflicts(value: int, assignment: Sequence[int], neighbors: Sequence[int]) -> int:
    """Neighbours already holding ``value``. O(degree)."""
    return sum(1 for u in neighbors if assignment[u] == value)


def count_conflicts(assignment: Sequence[int], neighbors: Sequence[Sequence[int]]) -> int:
    """Conflicting pairs in a whole plan. O(n * degree)."""
    total = 0
    for v, around in enumerate(neighbors):
        total += conflicts(assignment[v], assignment, around)
    return total // 2


def min_conflicts(
    domains: Sequence[Sequence[int]],
    neighbors: Sequence[Sequence[int]],
    start: Sequence[int],
    fixed: Sequence[bool],
    rng: random.Random,
    cost: Cost | None = None,
    max_steps: int = MAX_STEPS,
) -> RepairResult:
    """Repair ``start`` in place of a fresh solve. Each step costs O(d * degree).

    ``fixed[v]`` marks turns that cannot move (the aircraft is already on its
    gate). They still count as clashes for their neighbours.
    """
    assignment = list(start)
    n = len(assignment)

    def clashing(v: int) -> bool:
        return conflicts(assignment[v], assignment, neighbors[v]) > 0

    in_conflict = {v for v in range(n) if not fixed[v] and clashing(v)}
    steps = 0
    while in_conflict and steps < max_steps:
        steps += 1
        v = rng.choice(sorted(in_conflict))
        current = assignment[v]

        def key(value: int, v: int = v, current: int = current) -> tuple[int, int, int, int, int]:
            clash = conflicts(value, assignment, neighbors[v])
            soft = cost(v, value) if cost else 0
            return (clash, 0 if value == current else 1, int(value != start[v]), soft, value)

        best = min(domains[v], key=key)
        if best == current and rng.random() < WALK_CHANCE and len(domains[v]) > 1:
            best = rng.choice([value for value in domains[v] if value != current])
        assignment[v] = best
        for u in (v, *neighbors[v]):
            if not fixed[u] and clashing(u):
                in_conflict.add(u)
            else:
                in_conflict.discard(u)

    moved = [v for v in range(n) if assignment[v] != start[v]]
    return RepairResult(assignment, steps, moved, count_conflicts(assignment, neighbors))
