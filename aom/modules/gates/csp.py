"""The gate CSP: AC-3 and backtracking search (Project Scope 5.2).

The problem is generic: variables 0..n-1, a list of values for each, and an
"all different" constraint along every edge of a constraint graph. Colouring
Australia's map and assigning gates to turns are the same problem, which is
how the Scope links gate assignment to graph colouring.

Search uses forward checking, minimum-remaining-values (MRV) variable
ordering and least-constraining-value (LCV) value ordering, each switchable
for the experiments. Every domain value that forward checking or AC-3 deletes
is pushed on the trail, which is our Stack, so backtracking pops back to a
saved depth instead of copying domains.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from aom.core.queues import Queue
from aom.core.stack import Stack

Cost = Callable[[int, int], int]


class SearchLimitError(Exception):
    """The node budget ran out before the search finished."""


class Trail:
    """Deleted (variable, value) pairs, newest on top, with a depth counter."""

    def __init__(self) -> None:
        """Create an empty trail. O(1)."""
        self._stack: Stack[tuple[int, int]] = Stack()
        self.depth = 0

    def record(self, variable: int, value: int) -> None:
        """Remember that ``value`` was removed from ``variable``'s domain. O(1)."""
        self._stack.push((variable, value))
        self.depth += 1

    def undo_to(self, depth: int, domains: list[list[int]]) -> None:
        """Put back every value deleted since ``depth`` was saved. O(deleted)."""
        while self.depth > depth:
            variable, value = self._stack.pop()
            domains[variable].append(value)
            self.depth -= 1


@dataclass(slots=True)
class SolveResult:
    """What a search found and what it cost."""

    assignment: list[int] | None
    nodes: int = 0
    backtracks: int = 0
    pruned: int = 0
    revisions: int = 0
    hit_limit: bool = False


def neighbors_of(edges: Sequence[tuple[int, int]], n: int) -> list[list[int]]:
    """Adjacency lists for ``n`` variables from an edge list. O(n + e)."""
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    return neighbors


def ac3(
    domains: list[list[int]],
    neighbors: Sequence[Sequence[int]],
    trail: Trail | None = None,
    result: SolveResult | None = None,
) -> bool:
    """Make every arc consistent; False if some domain empties. O(e d^3) in general.

    Every arc (i, j) goes on our queue. A value of ``i`` is deleted when ``j``
    has no different value left to pair it with, which for "all different"
    happens only when ``j`` is down to that one value. When a domain shrinks,
    the arcs pointing into it are queued again.
    """
    queue: Queue[tuple[int, int]] = Queue()
    for i, around in enumerate(neighbors):
        for j in around:
            queue.enqueue((i, j))
    while not queue.is_empty():
        i, j = queue.dequeue()
        if result is not None:
            result.revisions += 1
        if len(domains[j]) == 1 and domains[j][0] in domains[i]:
            value = domains[j][0]
            domains[i].remove(value)
            if trail is not None:
                trail.record(i, value)
            if not domains[i]:
                return False
            for k in neighbors[i]:
                if k != j:
                    queue.enqueue((k, i))
    return True


def solve(
    domains: Sequence[Sequence[int]],
    neighbors: Sequence[Sequence[int]],
    *,
    forward_checking: bool = True,
    mrv: bool = True,
    lcv: bool = True,
    use_ac3: bool = True,
    cost: Cost | None = None,
    node_limit: int = 200_000,
) -> SolveResult:
    """Backtracking search for an assignment with no two neighbours equal.

    ``cost(variable, value)`` is a soft cost: among equally good choices the
    cheaper value is tried first, so remote stands come last. Worst case
    O(d^n); with MRV, LCV and forward checking a 150-turn day needs almost no
    backtracking. Stops with ``hit_limit`` if ``node_limit`` assignments are
    tried.
    """
    n = len(domains)
    live = [list(values) for values in domains]
    result = SolveResult(None)
    trail = Trail()
    if use_ac3 and not ac3(live, neighbors, None, result):
        return result
    if any(not values for values in live):
        return result

    assignment: list[int | None] = [None] * n
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * n + 1000))

    def choose() -> int | None:
        best: int | None = None
        best_key: tuple[int, int, int] = (0, 0, 0)
        for v in range(n):
            if assignment[v] is not None:
                continue
            if not mrv:
                return v
            key = (len(live[v]), -len(neighbors[v]), v)
            if best is None or key < best_key:
                best, best_key = v, key
        return best

    def ordered(v: int) -> list[int]:
        def key(value: int) -> tuple[int, int, int]:
            soft = cost(v, value) if cost else 0
            ruled_out = 0
            if lcv:
                ruled_out = sum(
                    1 for u in neighbors[v] if assignment[u] is None and value in live[u]
                )
            return (soft, ruled_out, value)

        return sorted(live[v], key=key)

    def search() -> bool:
        v = choose()
        if v is None:
            return True
        for value in ordered(v):
            result.nodes += 1
            if result.nodes > node_limit:
                raise SearchLimitError
            mark = trail.depth
            assignment[v] = value
            consistent = True
            if forward_checking:
                for u in neighbors[v]:
                    if assignment[u] is None and value in live[u]:
                        live[u].remove(value)
                        trail.record(u, value)
                        result.pruned += 1
                        if not live[u]:
                            consistent = False
                            break
            else:
                consistent = all(assignment[u] != value for u in neighbors[v])
            if consistent and search():
                return True
            trail.undo_to(mark, live)
            assignment[v] = None
            result.backtracks += 1
        return False

    try:
        if search():
            result.assignment = [value for value in assignment if value is not None]
    except SearchLimitError:
        result.hit_limit = True
    return result
