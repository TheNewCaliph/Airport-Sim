"""How many security lanes (or check-in counters) to open each hour (Project Scope 5.6).

The decision is a plan ``s``: one number per hour, the servers open in that
hour. A plan is scored by simulating the station for the whole day::

    J(s) = c * sum_h s_h  +  w * sum_p wait_p  +  M * missed

Simulated annealing searches the plans: a neighbour adds or removes one server
in one hour; a worse neighbour is still accepted with probability e^(-dJ/T),
and T falls geometrically (T <- 0.95 T). Hill climbing with random restarts is
the comparison.

Scoring must be fast, because annealing scores hundreds of plans. The station
is therefore simulated by *cohorts*: everyone reaching it in the same minute
for the same flight moves together, in our deque, with the same front-of-queue
rule for passengers whose flight closes soon. A neighbour only changes one
hour, so it is scored from that hour onward, starting from the queue saved at
the start of the hour ("checkpoints").
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.queues import Deque

HOURS = 24
MINUTES = HOURS * 60

Plan = tuple[int, ...]
Batch = tuple[float, int, float]  # (minute arrived, minute boarding closes, passengers)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """The station at the start of an hour: its queue and the totals so far."""

    queue: tuple[Batch, ...]
    wait: float
    missed: float


@dataclass(frozen=True, slots=True)
class Outcome:
    """A plan's score and the pieces it is made of."""

    cost: float
    wait: float  # passenger-minutes waited
    missed: float  # passengers who were still queuing when their flight closed
    servers: int  # server-hours paid for
    checkpoints: tuple[Checkpoint, ...]


@dataclass(frozen=True, slots=True)
class StaffingProblem:
    """One station: when passengers arrive, how fast a server works, and the costs."""

    # per minute: (close, passengers, their mean arrival minute)
    arrivals: tuple[tuple[tuple[int, float, float], ...], ...]
    rate: float  # passengers one server handles per minute
    low: int = 1
    high: int = 8
    server_cost: float = 300.0  # c: cost of one server for one hour
    wait_cost: float = 1.0  # w: cost of one passenger-minute of waiting
    miss_cost: float = 500.0  # M: cost of one missed flight
    urgent_minutes: int = 30

    @classmethod
    def from_passengers(
        cls,
        passengers: Iterable[tuple[float, int]],
        rate: float,
        resolution: int = 5,
        **costs: float,
    ) -> StaffingProblem:
        """Group (arrival minute, closing minute) pairs into cohorts. O(P + 1440).

        Passengers for the same flight arriving in the same ``resolution``-minute
        window form one cohort, which joins the queue at their mean arrival
        minute. Fewer, larger cohorts make each plan much cheaper to score.
        """
        groups: HashTable[tuple[int, int], list[float]] = HashTable()
        order: DynamicArray[tuple[int, int]] = DynamicArray()
        for arrive, close in passengers:
            key = (min(max(int(arrive), 0), MINUTES - 1) // resolution, close)
            if key not in groups:
                groups.put(key, [0.0, 0.0])
                order.append(key)
            total = groups.get(key)
            total[0] += arrive
            total[1] += 1.0
        buckets: list[list[tuple[int, float, float]]] = [[] for _ in range(MINUTES)]
        for key in order:
            total = groups.get(key)
            mean = total[0] / total[1]
            minute = min(max(int(mean), 0), MINUTES - 1)
            buckets[minute].append((key[1], total[1], mean))
        return cls(tuple(tuple(b) for b in buckets), rate, **costs)  # type: ignore[arg-type]

    # ----------------------------------------------------------------- scoring

    def evaluate(self, plan: Plan) -> Outcome:
        """Simulate the whole day under ``plan``. O(1440 + cohorts)."""
        start = Checkpoint((), 0.0, 0.0)
        return self._run(plan, 0, start, ())

    def evaluate_from(self, plan: Plan, hour: int, before: Outcome) -> Outcome:
        """Re-score ``plan`` from ``hour`` on, reusing ``before``'s earlier hours. O(rest of day).

        ``before`` must come from a plan identical to ``plan`` before ``hour``.
        """
        return self._run(plan, hour, before.checkpoints[hour], before.checkpoints[:hour])

    def _run(
        self, plan: Plan, hour: int, start: Checkpoint, kept: tuple[Checkpoint, ...]
    ) -> Outcome:
        queue: Deque[list[float]] = Deque()
        for arrive, close, count in start.queue:
            queue.push_back([arrive, float(close), count])
        wait, missed = start.wait, start.missed
        checkpoints = list(kept)
        urgent = self.urgent_minutes
        arrivals = self.arrivals
        push_front, push_back = queue.push_front, queue.push_back
        pop_front, peek_front = queue.pop_front, queue.peek_front
        for h in range(hour, HOURS):
            checkpoints.append(
                Checkpoint(tuple((b[0], int(b[1]), b[2]) for b in queue), wait, missed)
            )
            capacity_per_minute = plan[h] * self.rate
            for minute in range(h * 60, h * 60 + 60):
                for close, count, mean in arrivals[minute]:
                    if close - minute <= urgent:
                        push_front([mean, float(close), count])
                    else:
                        push_back([mean, float(close), count])
                capacity = capacity_per_minute
                size = len(queue)
                while capacity > 1e-9 and size:
                    batch = peek_front()
                    if batch[1] < minute:  # their flight has closed
                        missed += batch[2]
                        pop_front()
                        size -= 1
                        continue
                    take = batch[2] if batch[2] < capacity else capacity
                    if minute > batch[0]:
                        wait += take * (minute - batch[0])
                    batch[2] -= take
                    capacity -= take
                    if batch[2] <= 1e-9:
                        pop_front()
                        size -= 1
        for batch in queue:
            missed += batch[2]
        servers = 0
        for s in plan:
            servers += s
        cost = self.server_cost * servers + self.wait_cost * wait + self.miss_cost * missed
        return Outcome(cost, wait, missed, servers, tuple(checkpoints))

    # --------------------------------------------------------------- neighbours

    def neighbour(self, plan: Plan, rng: random.Random) -> tuple[Plan, int]:
        """Add or remove one server in one random hour, within [low, high]. O(24)."""
        while True:
            hour = rng.randrange(HOURS)
            step = 1 if rng.random() < 0.5 else -1
            value = plan[hour] + step
            if self.low <= value <= self.high:
                return plan[:hour] + (value,) + plan[hour + 1 :], hour

    def random_plan(self, rng: random.Random) -> Plan:
        """A uniformly random plan, for restarts. O(24)."""
        return tuple(rng.randint(self.low, self.high) for _ in range(HOURS))

    def demand_plan(self) -> Plan:
        """Enough servers each hour for that hour's arrivals, rounded up: a fixed rule. O(1440)."""
        plan = []
        for h in range(HOURS):
            people = 0.0
            for minute in range(h * 60, h * 60 + 60):
                for _, count, _ in self.arrivals[minute]:
                    people += count
            need = math.ceil(people / (60 * self.rate)) if people else self.low
            plan.append(min(self.high, max(self.low, need)))
        return tuple(plan)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """The best plan a search found, and how the search went."""

    plan: Plan
    outcome: Outcome
    iterations: int
    accepted_worse: int
    history: tuple[float, ...]  # best cost after each iteration


def anneal(
    problem: StaffingProblem,
    start: Plan,
    rng: random.Random,
    iterations: int = 500,
    temperature: float | None = None,
    cooling: float = 0.95,
    from_hour: int = 0,
) -> SearchResult:
    """Simulated annealing from ``start``; hours before ``from_hour`` are left alone.

    O(iterations * (1440 + cohorts)) in the worst case, much less because each
    neighbour is scored only from the hour it changes.
    """
    current = start
    current_outcome = problem.evaluate(current)
    best, best_outcome = current, current_outcome
    t = temperature if temperature is not None else max(1.0, current_outcome.cost * 0.01)
    worse = 0
    history: DynamicArray[float] = DynamicArray()
    for _ in range(iterations):
        candidate, hour = problem.neighbour(current, rng)
        if hour < from_hour:
            history.append(best_outcome.cost)
            continue
        outcome = problem.evaluate_from(candidate, hour, current_outcome)
        delta = outcome.cost - current_outcome.cost
        if delta <= 0 or rng.random() < math.exp(-delta / t):
            if delta > 0:
                worse += 1
            current, current_outcome = candidate, outcome
            if outcome.cost < best_outcome.cost:
                best, best_outcome = candidate, outcome
        t *= cooling
        t = max(t, 1e-6)
        history.append(best_outcome.cost)
    return SearchResult(best, best_outcome, iterations, worse, tuple(history))


def hill_climb(
    problem: StaffingProblem,
    rng: random.Random,
    restarts: int = 5,
    iterations: int = 100,
    start: Plan | None = None,
) -> SearchResult:
    """First-improvement hill climbing with random restarts (same total budget as annealing).

    O(restarts * iterations * (1440 + cohorts)).
    """
    best: Plan | None = None
    best_outcome: Outcome | None = None
    history: DynamicArray[float] = DynamicArray()
    for r in range(restarts):
        current = start if (r == 0 and start is not None) else problem.random_plan(rng)
        outcome = problem.evaluate(current)
        for _ in range(iterations):
            candidate, hour = problem.neighbour(current, rng)
            trial = problem.evaluate_from(candidate, hour, outcome)
            if trial.cost < outcome.cost:
                current, outcome = candidate, trial
            if best_outcome is None or outcome.cost < best_outcome.cost:
                best, best_outcome = current, outcome
            history.append(best_outcome.cost)
    assert best is not None and best_outcome is not None
    return SearchResult(best, best_outcome, restarts * iterations, 0, tuple(history))
