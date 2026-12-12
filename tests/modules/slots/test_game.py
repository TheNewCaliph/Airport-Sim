"""The slot game and its search: alpha-beta = minimax, table-neutral, Zobrist hashes."""

import random

import pytest

from aom.modules.slots.game import PASS, A, B, SlotFlight, SlotGame, fcfs
from aom.modules.slots.search import Options, Searcher, play


def random_game(seed: int, slots: int = 5, per_side: int = 3) -> SlotGame:
    rng = random.Random(seed)
    times = tuple(600 + 10 * k for k in range(slots))
    flights = []
    for player in (A, B):
        for k in range(per_side):
            flights.append(
                SlotFlight(
                    f"{'AB'[player]}{k}",
                    player,
                    600 + rng.randrange(0, 10 * slots),
                    rng.randint(50, 300),
                )
            )
    return SlotGame(times, tuple(flights), late=600 + 10 * slots + 30, seed=seed)


@pytest.mark.parametrize("seed", range(25))
def test_alphabeta_equals_minimax(seed: int) -> None:
    game = random_game(seed)
    state = game.initial()
    for depth in (1, 2, 3, 4):
        plain = Searcher(game, Options(table=False, node_budget=None)).minimax(state, depth)
        pruned = Searcher(game, Options(table=False, node_budget=None)).alphabeta(
            state, depth, float("-inf"), float("inf")
        )
        assert pruned == pytest.approx(plain)


@pytest.mark.parametrize("seed", range(15))
def test_transposition_table_does_not_change_the_value(seed: int) -> None:
    game = random_game(seed, slots=4, per_side=3)
    state = game.initial()
    depth = 2 * len(game.slots) + 2  # deep enough to reach every end
    with_table = Searcher(game, Options(node_budget=None)).alphabeta(state, depth, -1e18, 1e18)
    without = Searcher(game, Options(table=False, node_budget=None)).alphabeta(
        state, depth, -1e18, 1e18
    )
    assert with_table == pytest.approx(without)


@pytest.mark.parametrize("seed", range(10))
def test_incremental_zobrist_matches_the_hash_from_scratch(seed: int) -> None:
    game = random_game(seed)
    rng = random.Random(seed)
    seen: dict[tuple[object, ...], int] = {}
    for _ in range(30):
        state = game.initial()
        while not game.is_terminal(state):
            assert state.zobrist == game.full_hash(state)
            key = (state.assigned, state.next_slot, state.to_move, state.passed)
            assert seen.setdefault(key, state.zobrist) == state.zobrist  # same state, same hash
            state = game.apply(state, rng.choice(game.moves(state)))
        assert state.zobrist == game.full_hash(state)


def test_moves_and_passes() -> None:
    flights = (SlotFlight("a", A, 600, 100), SlotFlight("b", B, 600, 100))
    game = SlotGame((600, 610), flights, late=650)
    state = game.initial()
    assert game.moves(state) == [0, PASS]
    passed = game.apply(state, PASS)
    assert passed.to_move == B and passed.passed
    assert PASS not in game.moves(passed)  # no two passes in a row
    with pytest.raises(ValueError):
        game.apply(state, 1)  # A cannot place B's flight


def test_slots_no_one_can_use_are_skipped() -> None:
    flights = (SlotFlight("a", A, 625, 100), SlotFlight("b", B, 625, 100))
    game = SlotGame((600, 610, 620, 630), flights, late=670)
    assert game.initial().next_slot == 3


def test_utility_is_b_cost_minus_a_cost_and_unplaced_flights_go_late() -> None:
    flights = (SlotFlight("a", A, 600, 10), SlotFlight("b", B, 600, 20))
    game = SlotGame((610,), flights, late=700)
    end = game.apply(game.initial(), 0)  # A takes the only slot, 10 minutes late
    assert game.is_terminal(end)
    assert game.utility(end) == pytest.approx(20 * 100 - 10 * 10)


def test_fcfs_gives_slots_in_scheduled_order() -> None:
    flights = (
        SlotFlight("late", A, 615, 1),
        SlotFlight("early", B, 600, 1),
        SlotFlight("mid", A, 605, 1),
    )
    assert fcfs((600, 610, 620), flights) == [1, 2, 0]


@pytest.mark.parametrize("seed", range(8))
def test_played_games_are_legal(seed: int) -> None:
    game = random_game(seed, slots=6, per_side=4)
    result = play(game, Options(node_budget=5000))
    placed = [i for i in result.final.assigned if i >= 0]
    assert len(placed) == len(set(placed))
    for slot, index in enumerate(result.final.assigned):
        if index >= 0:
            assert game.flights[index].ready <= game.slots[slot]
    assert result.utility == pytest.approx(game.utility(result.final))


def test_pruning_and_ordering_cut_the_node_count() -> None:
    game = random_game(3, slots=7, per_side=5)
    state = game.initial()
    counts = {}
    for name, options in {
        "minimax": Options(pruning=False, table=False, ordering=False, node_budget=None),
        "alphabeta": Options(table=False, ordering=False, node_budget=None),
        "ordered": Options(table=False, node_budget=None),
    }.items():
        searcher = Searcher(game, options)
        searcher.best_move(state, 5)
        counts[name] = searcher.stats.nodes
    assert counts["alphabeta"] < counts["minimax"]
    assert counts["ordered"] <= counts["alphabeta"]


def test_node_budget_is_respected_and_results_are_reproducible() -> None:
    flights = tuple(SlotFlight(f"F{i}", i % 2, 600, 50 + 10 * i) for i in range(12))
    game = SlotGame(tuple(600 + 10 * k for k in range(10)), flights, late=730)
    a = Searcher(game, Options(node_budget=500))
    b = Searcher(game, Options(node_budget=500))
    assert a.iterative_deepening(game.initial()) == b.iterative_deepening(game.initial())
    assert a.stats.nodes <= 501
    assert a.stats.depth >= 1


def test_a_fixed_depth_search_has_no_time_limit() -> None:
    flights = tuple(SlotFlight(f"F{i}", i % 2, 600, 50 + 10 * i) for i in range(10))
    game = SlotGame(tuple(600 + 10 * k for k in range(8)), flights, late=700)
    searcher = Searcher(game, Options(table=False, node_budget=None))
    searcher.best_move(game.initial(), 5)  # far more than 256 nodes, no budget set
    assert searcher.stats.nodes > 256
