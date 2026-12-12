"""Min-conflicts repair (Project Scope 5.2)."""

import random

from aom.modules.gates.csp import neighbors_of
from aom.modules.gates.repair import count_conflicts, min_conflicts

PATH = neighbors_of([(0, 1), (1, 2), (2, 3)], 4)
DOMAINS = [[0, 1, 2]] * 4


def test_repair_reaches_zero_conflicts_and_moves_little() -> None:
    start = [0, 0, 1, 2]  # turns 0 and 1 clash
    result = min_conflicts(DOMAINS, PATH, start, [False] * 4, random.Random(1))
    assert result.conflicts_left == 0 and count_conflicts(result.assignment, PATH) == 0
    assert len(result.moved) == 1


def test_a_valid_plan_is_left_alone() -> None:
    result = min_conflicts(DOMAINS, PATH, [0, 1, 0, 1], [False] * 4, random.Random(1))
    assert result.steps == 0 and result.moved == []


def test_fixed_turns_never_move() -> None:
    result = min_conflicts(
        DOMAINS, PATH, [0, 0, 1, 2], [True, False, False, False], random.Random(2)
    )
    assert result.assignment[0] == 0 and 0 not in result.moved
    assert result.conflicts_left == 0 and result.assignment[1] != 0


def test_impossible_repair_stops_at_the_step_limit() -> None:
    result = min_conflicts(
        [[0], [0]], [[1], [0]], [0, 0], [False, False], random.Random(1), None, 50
    )
    assert result.conflicts_left == 1 and result.steps == 50


def test_same_seed_same_repair() -> None:
    runs = [
        min_conflicts(DOMAINS, PATH, [0, 0, 0, 0], [False] * 4, random.Random(5)).assignment
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
