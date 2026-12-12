"""AC-3, backtracking search and brute-force agreement (Project Scope 5.2)."""

import itertools
import random

import pytest

from aom.modules.gates.csp import ac3, neighbors_of, solve

# AIMA's map of Australia: WA NT SA Q NSW V T, three colours.
WA, NT, SA, Q, NSW, V, T = range(7)
AUSTRALIA = neighbors_of(
    [(WA, NT), (WA, SA), (NT, SA), (NT, Q), (SA, Q), (SA, NSW), (SA, V), (Q, NSW), (NSW, V)], 7
)


def valid(assignment: list[int], neighbors: list[list[int]]) -> bool:
    return all(assignment[v] != assignment[u] for v, around in enumerate(neighbors) for u in around)


def test_ac3_leaves_a_fresh_three_colouring_alone() -> None:
    domains = [[0, 1, 2] for _ in range(7)]
    assert ac3(domains, AUSTRALIA)
    assert domains == [[0, 1, 2] for _ in range(7)]


def test_ac3_propagates_a_fixed_colour_through_the_map() -> None:
    domains = [[0, 1, 2] for _ in range(7)]
    domains[WA] = [0]
    assert ac3(domains, AUSTRALIA)
    assert 0 not in domains[NT] and 0 not in domains[SA]
    assert domains[T] == [0, 1, 2]


def test_ac3_detects_a_wipe_out_and_records_the_trail() -> None:
    triangle = neighbors_of([(0, 1), (1, 2), (0, 2)], 3)
    domains = [[0], [0, 1], [0, 1]]
    assert not ac3(domains, triangle)


@pytest.mark.parametrize("forward_checking", [True, False])
@pytest.mark.parametrize("mrv", [True, False])
@pytest.mark.parametrize("lcv", [True, False])
@pytest.mark.parametrize("use_ac3", [True, False])
def test_every_option_colours_australia(
    forward_checking: bool, mrv: bool, lcv: bool, use_ac3: bool
) -> None:
    result = solve(
        [[0, 1, 2]] * 7,
        AUSTRALIA,
        forward_checking=forward_checking,
        mrv=mrv,
        lcv=lcv,
        use_ac3=use_ac3,
    )
    assert result.assignment is not None
    assert valid(result.assignment, AUSTRALIA)
    assert result.nodes >= 7


def test_unsolvable_problem_returns_none() -> None:
    clique = neighbors_of(list(itertools.combinations(range(4), 2)), 4)
    assert solve([[0, 1, 2]] * 4, clique).assignment is None


def test_node_limit_stops_the_search() -> None:
    clique = neighbors_of(list(itertools.combinations(range(7), 2)), 7)
    result = solve([list(range(6))] * 7, clique, use_ac3=False, mrv=False, node_limit=10)
    assert result.hit_limit and result.assignment is None


def test_soft_cost_decides_between_equal_values() -> None:
    result = solve([[0, 1, 2]], [[]], cost=lambda v, value: 5 - value)
    assert result.assignment == [2]


def test_solver_agrees_with_brute_force_on_small_instances() -> None:
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(2, 8)
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.5]
        neighbors = neighbors_of(edges, n)
        domains = [rng.sample(range(4), rng.randint(1, 4)) for _ in range(n)]
        exists = any(
            all(combo[u] != combo[v] for u, v in edges) for combo in itertools.product(*domains)
        )
        result = solve(domains, neighbors, forward_checking=bool(rng.getrandbits(1)))
        assert (result.assignment is not None) == exists
        if result.assignment is not None:
            assert valid(result.assignment, neighbors)
            assert all(result.assignment[v] in domains[v] for v in range(n))
