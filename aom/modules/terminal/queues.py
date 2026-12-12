"""Check-in, security and boarding queues, passenger by passenger (Project Scope 5.6).

Structures:

* **Check-in counters**: one circular queue per counter, with a fixed capacity
  matching the physical queue area. When every open counter is full, passengers
  wait in an overflow queue and move up as space frees.
* **Security lanes**: a deque per lane. A passenger whose flight closes within
  30 minutes is pushed to the *front* of the deque, the way staff pull late
  passengers forward. Business class has its own priority lane.
* **Service completions**: a binary heap of "server k finishes at minute m", so
  the next thing to happen is always found in O(log n). Future arrivals wait in
  a second heap keyed by arrival time.

A passenger who leaves early (flight cancelled) or runs out of time stays in
whatever queue they were in but is marked as finished, and is skipped when they
reach the front ("lazy deletion"): removing from the middle of a queue would
cost O(n).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from aom.core.dynamic_array import DynamicArray
from aom.core.hash_table import HashTable
from aom.core.heap import HeapEntry, MinHeap
from aom.core.queues import CircularQueue, Deque, Queue
from aom.modules.terminal.journey import (
    ABSORBING,
    ARRIVED,
    BOARDED,
    CHECK_IN,
    GATE,
    LEFT,
    MISSED,
    SECURITY,
    JourneyConfig,
    next_state,
)

COUNTER, LANE, PRIORITY_LANE = 0, 1, 2
HOURS = 24


@dataclass(frozen=True, slots=True)
class TerminalConfig:
    """Sizes and service times of the terminal."""

    max_counters: int = 24
    max_lanes: int = 8
    counter_queue: int = 15  # places in front of each counter
    check_in_minutes: tuple[float, float] = (0.6, 1.2)  # bag drop; service time drawn uniformly
    security_minutes: tuple[float, float] = (0.15, 0.25)  # a lane with two scanners
    urgent_minutes: int = 30  # closing within this long: pushed to the front of a lane
    closes_before: int = 15  # boarding closes this long before departure
    journey: JourneyConfig = field(default_factory=JourneyConfig)


@dataclass(slots=True)
class Traveller:
    """One passenger's trip through the terminal."""

    pnr: str
    flight_id: str
    close: int  # minute boarding closes
    business: bool
    arrive: float  # minute they reach the terminal (or security, for transfers)
    start: int = ARRIVED
    state: int = ARRIVED
    entered: float = 0.0  # when they joined their current queue
    wait_check_in: float = 0.0
    wait_security: float = 0.0
    screenings: int = 0
    inside: bool = False  # inside the security station (queue or lane)
    pending: HeapEntry[tuple[float, int], Traveller] | None = None

    @property
    def done(self) -> bool:
        """True once the passenger is in an absorbing state. O(1)."""
        return self.state in ABSORBING


class TerminalSim:
    """The queues of one day, advanced minute by minute by the module."""

    def __init__(self, config: TerminalConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng
        self.counters: DynamicArray[CircularQueue[Traveller]] = DynamicArray(
            CircularQueue(config.counter_queue) for _ in range(config.max_counters)
        )
        self.overflow: Queue[Traveller] = Queue()
        self.lanes: DynamicArray[Deque[Traveller]] = DynamicArray(
            Deque() for _ in range(config.max_lanes)
        )
        self.priority: Deque[Traveller] = Deque()
        self.busy_counter: list[Traveller | None] = [None] * config.max_counters
        self.busy_lane: list[Traveller | None] = [None] * config.max_lanes
        self.busy_priority: Traveller | None = None
        self.completions: MinHeap[tuple[float, int, int], int] = MinHeap()
        self.arrivals: MinHeap[tuple[float, int], Traveller] = MinHeap()
        self.gates: HashTable[str, Queue[Traveller]] = HashTable()
        self.by_flight: HashTable[str, DynamicArray[Traveller]] = HashTable()
        self.counter_plan: list[int] = [8] * HOURS
        self.lane_plan: list[int] = [4] * HOURS
        self.now = 0.0
        self._seq = 0
        self.counts = [0] * 7  # passengers currently in each journey state
        self.total = 0
        self.served_check_in = 0
        self.served_security = 0
        self.sum_wait_check_in = 0.0
        self.sum_wait_security = 0.0
        # Little's law bookkeeping for the security station (queue + service).
        self.in_security = 0
        self.security_area = 0.0
        self.security_entries = 0
        self.security_time = 0.0
        self._last_change = 0.0

    # --------------------------------------------------------------- set-up

    def add(self, traveller: Traveller) -> None:
        """Schedule a passenger's arrival at ``traveller.arrive``. O(log n)."""
        self.total += 1
        self.counts[traveller.state] += 1
        traveller.pending = self.arrivals.push((traveller.arrive, self._next()), traveller)
        group = self._group(traveller.flight_id)
        group.append(traveller)

    def reschedule(self, traveller: Traveller, arrive: float) -> None:
        """Move a passenger's not-yet-happened arrival to ``arrive``. O(log n)."""
        entry = traveller.pending
        if entry is None or not self.arrivals.contains(entry):
            return
        self.arrivals.remove(entry)
        traveller.arrive = arrive
        traveller.pending = self.arrivals.push((arrive, self._next()), traveller)

    def travellers(self, flight_id: str) -> DynamicArray[Traveller]:
        """Every passenger heading for this flight. O(1) average."""
        return self._group(flight_id)

    # -------------------------------------------------------------- running

    def open_counters(self, minute: float) -> int:
        """Counters open at ``minute``. O(1)."""
        return self.counter_plan[min(int(minute) // 60, HOURS - 1)]

    def open_lanes(self, minute: float) -> int:
        """Security lanes open at ``minute``. O(1)."""
        return self.lane_plan[min(int(minute) // 60, HOURS - 1)]

    def advance(self, until: float) -> None:
        """Process every arrival and service completion before ``until``. O(k log n)."""
        while True:
            next_arrival = self.arrivals.peek().priority[0] if self.arrivals else None
            next_done = self.completions.peek().priority[0] if self.completions else None
            if next_arrival is None and next_done is None:
                break
            if next_done is not None and (next_arrival is None or next_done <= next_arrival):
                if next_done >= until:
                    break
                entry = self.completions.pop()
                self._clock(entry.priority[0])
                self._complete(entry.priority[1], entry.priority[2])
            else:
                assert next_arrival is not None
                if next_arrival >= until:
                    break
                traveller = self.arrivals.pop().item
                traveller.pending = None
                self._clock(next_arrival)
                self._arrive(traveller)
        self._clock(max(self.now, until))
        self._start_idle_servers()

    def depart(self, flight_id: str) -> None:
        """The flight leaves: everyone at its gate boards, everyone else has missed it. O(p)."""
        for traveller in self._group(flight_id):
            if traveller.done:
                continue
            self._set(traveller, BOARDED if traveller.state == GATE else MISSED)
        gate = self.gates.get(flight_id) if flight_id in self.gates else None
        if gate is not None:
            while not gate.is_empty():
                gate.dequeue()

    def cancel(self, flight_id: str) -> None:
        """The flight is cancelled: its passengers leave the terminal. O(p)."""
        for traveller in self._group(flight_id):
            if not traveller.done:
                self._set(traveller, LEFT)

    def delay(self, flight_id: str, close: int) -> None:
        """Boarding of this flight now closes at ``close``. O(p)."""
        for traveller in self._group(flight_id):
            traveller.close = close

    # ------------------------------------------------------------ internals

    def _next(self) -> int:
        self._seq += 1
        return self._seq

    def _group(self, flight_id: str) -> DynamicArray[Traveller]:
        if flight_id not in self.by_flight:
            self.by_flight.put(flight_id, DynamicArray())
        return self.by_flight.get(flight_id)

    def _clock(self, minute: float) -> None:
        """Advance time, adding the security population's area for Little's law."""
        if minute > self._last_change:
            self.security_area += self.in_security * (minute - self._last_change)
            self._last_change = minute
        self.now = max(self.now, minute)

    def _set(self, traveller: Traveller, state: int) -> None:
        if traveller.inside and state != SECURITY:
            self._leave_security(traveller)
        self.counts[traveller.state] -= 1
        self.counts[state] += 1
        traveller.state = state

    def _leave_security(self, traveller: Traveller) -> None:
        traveller.inside = False
        self.in_security -= 1
        self.security_time += self.now - traveller.entered

    def _arrive(self, traveller: Traveller) -> None:
        if traveller.done:
            return
        if traveller.state == ARRIVED:
            state = next_state(ARRIVED, self.rng, self.config.journey)
        else:
            state = traveller.state  # transfer or rebooked passenger: starts at security
            self.counts[state] -= 1
            self.counts[ARRIVED] += 1
            traveller.state = ARRIVED
        if state == CHECK_IN:
            self._set(traveller, CHECK_IN)
            self._join_check_in(traveller)
        else:
            self._enter_security(traveller)

    def _join_check_in(self, traveller: Traveller) -> None:
        traveller.entered = self.now
        best = -1
        for k in range(self.open_counters(self.now)):
            queue = self.counters[k]
            if queue.is_full():
                continue
            if best == -1 or len(queue) < len(self.counters[best]):
                best = k
        if best == -1:
            self.overflow.enqueue(traveller)
            return
        self.counters[best].enqueue(traveller)
        self._start_counter(best)

    def _enter_security(self, traveller: Traveller) -> None:
        self._set(traveller, SECURITY)
        traveller.inside = True
        self.in_security += 1
        self.security_entries += 1
        traveller.entered = self.now
        self._join_lane(traveller)

    def _join_lane(self, traveller: Traveller) -> None:
        urgent = traveller.close - self.now <= self.config.urgent_minutes
        if traveller.business:
            if urgent:
                self.priority.push_front(traveller)
            else:
                self.priority.push_back(traveller)
            self._start_priority()
            return
        best = 0
        for k in range(1, self.open_lanes(self.now)):
            if len(self.lanes[k]) < len(self.lanes[best]):
                best = k
        if urgent:
            self.lanes[best].push_front(traveller)
        else:
            self.lanes[best].push_back(traveller)
        self._start_lane(best)

    def _draw(self, bounds: tuple[float, float]) -> float:
        return self.rng.uniform(bounds[0], bounds[1])

    def _start_counter(self, k: int) -> None:
        if self.busy_counter[k] is not None:
            return
        queue = self.counters[k]
        while not queue.is_empty():
            traveller = queue.dequeue()
            self._refill(k)
            if traveller.done:
                continue
            wait = self.now - traveller.entered
            traveller.wait_check_in += wait
            self.sum_wait_check_in += wait
            self.served_check_in += 1
            self.busy_counter[k] = traveller
            finish = self.now + self._draw(self.config.check_in_minutes)
            self.completions.push((finish, COUNTER, k), k)
            return

    def _refill(self, k: int) -> None:
        """Move passengers from the overflow into counter ``k``'s queue while it has room."""
        if k >= self.open_counters(self.now):
            return
        queue = self.counters[k]
        while not queue.is_full() and not self.overflow.is_empty():
            queue.enqueue(self.overflow.dequeue())

    def _start_lane(self, k: int) -> None:
        if self.busy_lane[k] is not None:
            return
        lane = self.lanes[k]
        while not lane.is_empty():
            traveller = lane.pop_front()
            if traveller.done:
                continue
            self._begin_screening(traveller)
            self.busy_lane[k] = traveller
            finish = self.now + self._draw(self.config.security_minutes)
            self.completions.push((finish, LANE, k), k)
            return

    def _start_priority(self) -> None:
        if self.busy_priority is not None:
            return
        while not self.priority.is_empty():
            traveller = self.priority.pop_front()
            if traveller.done:
                continue
            self._begin_screening(traveller)
            self.busy_priority = traveller
            finish = self.now + self._draw(self.config.security_minutes)
            self.completions.push((finish, PRIORITY_LANE, 0), 0)
            return

    def _begin_screening(self, traveller: Traveller) -> None:
        if traveller.screenings == 0:
            wait = self.now - traveller.entered
            traveller.wait_security += wait
            self.sum_wait_security += wait
            self.served_security += 1
        traveller.screenings += 1

    def _complete(self, kind: int, k: int) -> None:
        if kind == COUNTER:
            traveller = self.busy_counter[k]
            self.busy_counter[k] = None
            if traveller is not None and not traveller.done:
                self._enter_security(traveller)
            self._refill(k)
            self._start_counter(k)
            return
        if kind == LANE:
            traveller = self.busy_lane[k]
            self.busy_lane[k] = None
        else:
            traveller = self.busy_priority
            self.busy_priority = None
        if traveller is not None and not traveller.done:
            if next_state(SECURITY, self.rng, self.config.journey) == SECURITY:
                self._rescreen(traveller, kind, k)
            else:
                self._set(traveller, GATE)
                self._gate(traveller.flight_id).enqueue(traveller)
        if kind == LANE:
            self._start_lane(k)
        else:
            self._start_priority()

    def _rescreen(self, traveller: Traveller, kind: int, k: int) -> None:
        if kind == LANE:
            self.lanes[k].push_back(traveller)
        else:
            self.priority.push_back(traveller)

    def _gate(self, flight_id: str) -> Queue[Traveller]:
        if flight_id not in self.gates:
            self.gates.put(flight_id, Queue())
        return self.gates.get(flight_id)

    def _start_idle_servers(self) -> None:
        """After a plan change, newly opened servers pick up waiting passengers."""
        for k in range(self.open_counters(self.now)):
            self._refill(k)
            self._start_counter(k)
        for k in range(self.config.max_lanes):
            self._start_lane(k)
        self._start_priority()

    # ------------------------------------------------------------ reporting

    def queue_lengths(self) -> tuple[list[int], list[int], int, int]:
        """(per counter, per lane, priority lane, overflow) lengths. O(servers)."""
        return (
            [len(q) for q in self.counters],
            [len(q) for q in self.lanes],
            len(self.priority),
            len(self.overflow),
        )

    def at_risk(self, minute: float, margin: float = 20.0) -> list[Traveller]:
        """Passengers still queuing whose boarding closes within ``margin`` minutes.

        Only the queues and servers are scanned, not every passenger of the day.
        O(people in the terminal's queues).
        """
        out: list[Traveller] = []

        everyone: list[Traveller | None] = [self.busy_priority]
        for queue in self.counters:
            everyone.extend(queue)
        everyone.extend(self.overflow)
        for lane in self.lanes:
            everyone.extend(lane)
        everyone.extend(self.priority)
        everyone.extend(self.busy_counter)
        everyone.extend(self.busy_lane)
        for traveller in everyone:
            if (
                traveller is not None
                and not traveller.done
                and traveller.state != GATE
                and traveller.close - minute <= margin
            ):
                out.append(traveller)
        return out

    def little(self) -> tuple[float, float, float]:
        """(L, lambda, W) for the security station since minute 0. O(1).

        L is the time-average number in security, lambda the entry rate and W
        the mean time spent there. Little's law says L = lambda * W.
        """
        span = self._last_change if self._last_change > 0 else 1.0
        finished = self.security_entries - self.in_security
        length = self.security_area / span
        rate = self.security_entries / span
        wait = self.security_time / finished if finished else 0.0
        return length, rate, wait


__all__ = [
    "BOARDED",
    "CHECK_IN",
    "GATE",
    "LEFT",
    "MISSED",
    "SECURITY",
    "TerminalConfig",
    "TerminalSim",
    "Traveller",
]
