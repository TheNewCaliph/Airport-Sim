"""Minimax and alpha-beta with a transposition table and iterative deepening (Scope 5.7).

Values are always from airline A's point of view: A maximises, B minimises.

* **Alpha-beta** skips any branch the opponent would never allow. With good move
  ordering it looks at about O(b^(d/2)) nodes instead of minimax's O(b^d).
* **Move ordering**: moves are sorted with our merge sort by a greedy value
  (high-cost flights into early slots first), and the best move remembered for
  the position from the previous iteration goes first of all.
* **Transposition table**: our hash table keyed by the Zobrist hash. Because
  alpha-beta cut-offs return only bounds, each entry stores whether its value
  is exact, a lower bound or an upper bound, and the depth it was searched to.
* **Iterative deepening**: depth 1, 2, 3, ... until the budget runs out; the
  move from the deepest *completed* search is played. Inside the simulation the
  budget is a node count, so runs stay reproducible; experiments can use time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from aom.core.hash_table import HashTable
from aom.core.sorting import merge_sort
from aom.modules.slots.game import PASS, A, GameState, SlotGame

EXACT, LOWER, UPPER = 0, 1, 2
INF = float("inf")


@dataclass(slots=True)
class Stats:
    """What a search did."""

    nodes: int = 0
    cutoffs: int = 0
    tt_hits: int = 0
    depth: int = 0
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Entry:
    """A transposition-table record."""

    value: float
    depth: int
    flag: int
    move: int


@dataclass(slots=True)
class Options:
    """Switches for the experiments and the Slots tab."""

    pruning: bool = True
    table: bool = True
    ordering: bool = True
    node_budget: int | None = 20_000
    time_budget: float | None = None
    max_depth: int = 64


class OutOfBudgetError(Exception):
    """Raised inside a search when its node or time budget is spent."""


@dataclass(slots=True)
class Searcher:
    """One search: the game, its options, statistics and transposition table."""

    game: SlotGame
    options: Options = field(default_factory=Options)
    stats: Stats = field(default_factory=Stats)
    tt: HashTable[int, Entry] = field(default_factory=HashTable)
    _deadline: float = INF
    _limit: int = 0

    # ---------------------------------------------------------------- plain

    def minimax(self, state: GameState, depth: int) -> float:
        """Plain depth-limited minimax, the reference value. O(b^d)."""
        self.stats.nodes += 1
        if depth == 0 or self.game.is_terminal(state):
            return self.game.evaluate(state)
        values = [
            self.minimax(self.game.apply(state, m), depth - 1) for m in self.game.moves(state)
        ]
        return max(values) if state.to_move == A else min(values)

    # ------------------------------------------------------------ alpha-beta

    def alphabeta(self, state: GameState, depth: int, alpha: float, beta: float) -> float:
        """Depth-limited alpha-beta with the options' table and ordering. About O(b^(d/2))."""
        self._tick()
        game, options = self.game, self.options
        alpha0, beta0 = alpha, beta
        remembered = PASS - 1
        if options.table and state.zobrist in self.tt:
            hit = self.tt.get(state.zobrist)
            remembered = hit.move
            if hit.depth >= depth:
                self.stats.tt_hits += 1
                if hit.flag == EXACT:
                    return hit.value
                if hit.flag == LOWER:
                    alpha = max(alpha, hit.value)
                else:
                    beta = min(beta, hit.value)
                if alpha >= beta:
                    return hit.value
        if depth == 0 or game.is_terminal(state):
            return game.evaluate(state)
        maximizing = state.to_move == A
        value = -INF if maximizing else INF
        best = PASS
        for move in self.ordered(state, remembered):
            score = self.alphabeta(game.apply(state, move), depth - 1, alpha, beta)
            if (maximizing and score > value) or (not maximizing and score < value):
                value, best = score, move
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if options.pruning and alpha >= beta:
                self.stats.cutoffs += 1
                break  # prune: the opponent will never allow this line
        if options.table:
            if value <= alpha0:
                flag = UPPER
            elif value >= beta0:
                flag = LOWER
            else:
                flag = EXACT
            self.tt.put(state.zobrist, Entry(value, depth, flag, best))
        return value

    def ordered(self, state: GameState, first: int) -> list[int]:
        """Legal moves, best-looking first, with the remembered move at the front. O(m log m)."""
        moves = self.game.moves(state)
        if not self.options.ordering:
            return moves
        merge_sort(moves, key=lambda m: -self.game.greedy_value(state, m))
        if first in moves:
            moves.remove(first)
            moves.insert(0, first)
        return moves

    # ----------------------------------------------------------- root search

    def best_move(self, state: GameState, depth: int) -> tuple[int, float]:
        """The best move at a fixed depth, and its value. O(search)."""
        game = self.game
        maximizing = state.to_move == A
        best_move, best_value = PASS, -INF if maximizing else INF
        alpha, beta = -INF, INF
        remembered = self.tt.get(state.zobrist).move if state.zobrist in self.tt else PASS - 1
        for move in self.ordered(state, remembered):
            child = game.apply(state, move)
            if self.options.pruning:
                score = self.alphabeta(child, depth - 1, alpha, beta)
            else:
                score = self.alphabeta(child, depth - 1, -INF, INF)
            if (maximizing and score > best_value) or (not maximizing and score < best_value):
                best_move, best_value = move, score
                if maximizing:
                    alpha = max(alpha, score)
                else:
                    beta = min(beta, score)
        if self.options.table:
            self.tt.put(state.zobrist, Entry(best_value, depth, EXACT, best_move))
        return best_move, best_value

    def iterative_deepening(self, state: GameState) -> tuple[int, float]:
        """Deepen until the budget runs out; the deepest finished answer wins. O(budget)."""
        start = time.perf_counter()
        options = self.options
        self._deadline = start + options.time_budget if options.time_budget else INF
        self._limit = self.stats.nodes + options.node_budget if options.node_budget else 0
        moves = self.game.moves(state)
        if len(moves) == 1:
            return moves[0], self.game.evaluate(state)
        answer: tuple[int, float] = (moves[0], self.game.evaluate(state))
        remaining = len(self.game.slots) - state.next_slot
        deepest = min(options.max_depth, 2 * remaining + 1)
        for depth in range(1, deepest + 1):
            try:
                answer = self.best_move(state, depth)
            except OutOfBudgetError:
                break
            self.stats.depth = depth
        self.stats.seconds += time.perf_counter() - start
        return answer

    def _tick(self) -> None:
        self.stats.nodes += 1
        if self._limit and self.stats.nodes > self._limit:
            raise OutOfBudgetError
        checking = self._deadline != INF and self.stats.nodes % 256 == 0
        if checking and time.perf_counter() > self._deadline:
            raise OutOfBudgetError


@dataclass(frozen=True, slots=True)
class Turn:
    """One move of a played game, for stepping through it on the Slots tab."""

    player: int
    move: int  # flight index, or PASS
    slot: int  # slot index the move was about
    value: float  # the search's value for this position
    nodes: int  # nodes searched for this move
    depth: int  # deepest completed iteration


@dataclass(frozen=True, slots=True)
class PlayedGame:
    """A whole game played out by the two agents."""

    final: GameState
    turns: tuple[Turn, ...]
    nodes: int
    cutoffs: int
    tt_hits: int
    utility: float


def play(game: SlotGame, options: Options | None = None) -> PlayedGame:
    """Both airlines choose moves by iterative-deepening alpha-beta until the game ends.

    O(moves * budget).
    """
    searcher = Searcher(game, options or Options())
    state = game.initial()
    turns: list[Turn] = []
    while not game.is_terminal(state):
        before = searcher.stats.nodes
        move, value = searcher.iterative_deepening(state)
        turns.append(
            Turn(
                state.to_move,
                move,
                state.next_slot,
                value,
                searcher.stats.nodes - before,
                searcher.stats.depth,
            )
        )
        state = game.apply(state, move)
    stats = searcher.stats
    return PlayedGame(
        state, tuple(turns), stats.nodes, stats.cutoffs, stats.tt_hits, game.utility(state)
    )
