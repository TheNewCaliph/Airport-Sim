"""The terminal's queues: circular counters, lane deques, priority, Little's law."""

import collections
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aom.core.queues import CircularQueue, Deque
from aom.modules.terminal.journey import (
    BOARDED,
    CHECK_IN,
    GATE,
    LEFT,
    MISSED,
    SECURITY,
    JourneyConfig,
)
from aom.modules.terminal.queues import TerminalConfig, TerminalSim, Traveller

ALWAYS_ONLINE = JourneyConfig(p_check_in=0.0, p_rescreen=0.0)
ALWAYS_COUNTER = JourneyConfig(p_check_in=1.0, p_rescreen=0.0)


def sim(config: TerminalConfig | None = None, lanes: int = 2, counters: int = 2) -> TerminalSim:
    s = TerminalSim(config or TerminalConfig(journey=ALWAYS_ONLINE), random.Random(1))
    s.lane_plan = [lanes] * 24
    s.counter_plan = [counters] * 24
    return s


def traveller(i: int, arrive: float, close: int = 600, flight: str = "F1", business: bool = False):  # type: ignore[no-untyped-def]
    return Traveller(f"P{i}", flight, close, business, arrive)


def test_circular_queue_wraps_around_at_capacity() -> None:
    q: CircularQueue[int] = CircularQueue(3)
    for round_ in range(5):
        for k in range(3):
            q.enqueue(round_ * 10 + k)
        assert q.is_full()
        assert [q.dequeue() for _ in range(3)] == [round_ * 10, round_ * 10 + 1, round_ * 10 + 2]
    with pytest.raises(OverflowError):
        q.enqueue(1)
        q.enqueue(2)
        q.enqueue(3)
        q.enqueue(4)


@given(st.lists(st.tuples(st.sampled_from(["pb", "pf", "ob", "of"]), st.integers()), max_size=200))
def test_lane_deque_matches_collections_deque(ops: list[tuple[str, int]]) -> None:
    ours: Deque[int] = Deque()
    oracle: collections.deque[int] = collections.deque()
    for op, value in ops:
        if op == "pb":
            ours.push_back(value)
            oracle.append(value)
        elif op == "pf":
            ours.push_front(value)
            oracle.appendleft(value)
        elif oracle:
            if op == "ob":
                assert ours.pop_back() == oracle.pop()
            else:
                assert ours.pop_front() == oracle.popleft()
        assert list(ours) == list(oracle)


def test_late_passenger_is_pushed_to_the_front_of_the_lane() -> None:
    s = sim(lanes=1)
    for i in range(5):
        s.add(traveller(i, 10.0, close=600))
    s.add(traveller(99, 10.5, close=30, flight="LATE"))
    s.advance(10.6)
    lane = list(s.lanes[0])
    assert lane[0].pnr == "P99"  # ahead of everyone already waiting


def test_business_passengers_use_the_priority_lane() -> None:
    s = sim(lanes=1)
    for i in range(4):
        s.add(traveller(i, 1.0))
    s.add(traveller(50, 1.0, business=True))
    s.advance(1.01)
    assert s.busy_priority is not None and s.busy_priority.pnr == "P50"


def test_overflow_when_every_counter_is_full() -> None:
    config = TerminalConfig(counter_queue=2, journey=ALWAYS_COUNTER)
    s = sim(config, counters=2)
    for i in range(10):
        s.add(traveller(i, 5.0))
    s.advance(5.001)
    lengths, _, _, overflow = s.queue_lengths()
    assert lengths[0] <= 2 and lengths[1] <= 2
    assert overflow > 0
    s.advance(200)
    assert s.counts[CHECK_IN] == 0
    assert s.counts[GATE] == 10


def test_everyone_ends_in_exactly_one_absorbing_state() -> None:
    s = TerminalSim(TerminalConfig(), random.Random(5))
    s.lane_plan = [1] * 24
    s.counter_plan = [2] * 24
    people = []
    for i in range(400):
        flight = f"F{i % 4}"
        t = traveller(i, float(i % 120), close=100 + 20 * (i % 4), flight=flight)
        people.append(t)
        s.add(t)
    s.advance(110)
    s.cancel("F3")
    for flight, minute in (("F0", 115), ("F1", 135), ("F2", 155)):
        s.advance(minute)
        s.depart(flight)
    finals = collections.Counter(t.state for t in people)
    assert set(finals) <= {BOARDED, MISSED, LEFT}
    assert sum(finals.values()) == 400
    assert finals[LEFT] == 100
    assert s.counts[BOARDED] == finals[BOARDED]
    assert s.counts[SECURITY] == 0


def test_littles_law_in_steady_state() -> None:
    s = TerminalSim(TerminalConfig(journey=JourneyConfig(p_check_in=0.0)), random.Random(9))
    s.lane_plan = [3] * 24
    rng = random.Random(10)
    minute = 0.0
    i = 0
    while minute < 600:
        minute += rng.expovariate(10.0)  # about 10 passengers a minute
        s.add(Traveller(f"P{i}", "F", 10_000, False, minute))
        i += 1
    s.advance(700)  # everyone through: the station starts and ends empty
    length, rate, wait = s.little()
    assert s.in_security == 0
    assert length == pytest.approx(rate * wait, rel=0.05)


def test_delay_moves_closing_time_and_reschedule_moves_arrival() -> None:
    s = sim()
    t = traveller(1, 50.0, close=100)
    s.add(t)
    s.delay("F1", 160)
    assert t.close == 160
    s.reschedule(t, 70.0)
    s.advance(60)
    assert t.state not in (SECURITY, GATE)
    s.advance(80)
    assert t.state == GATE
