"""M7 as a module: storm windows are shared out by the slot game."""

from aom.engine.events import slot_shortage, weather_changed
from aom.engine.simulator import Simulator
from aom.experiments.run import build_modules
from aom.model.entities import Event, EventType
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState
from aom.modules.slots.module import SlotModule


class Spy:
    name = "spy"
    subscribes = (EventType.SLOT_ALLOCATED, EventType.FLIGHT_DELAYED)

    def __init__(self) -> None:
        self.events: list[Event] = []

    def on_event(self, event: Event, state: AirportState, bus: object) -> None:
        self.events.append(event)

    def snapshot(self, state: AirportState) -> dict[str, object]:
        return {}


def storm_day() -> tuple[Simulator, SlotModule, Spy]:
    state = generate_day(7, DayConfig(n_flights=200))
    spy = Spy()
    sim = Simulator(state, [*build_modules(), spy], seed=7)  # type: ignore[list-item]
    slots = next(m for m in sim.bus.modules() if isinstance(m, SlotModule))
    sim.schedule(weather_changed(8 * 60 - 30, 8, "storm", "user"))
    sim.run(9 * 60)
    return sim, slots, spy  # type: ignore[return-value]


def test_storm_at_a_peak_allocates_slots_without_double_booking() -> None:
    sim, slots, spy = storm_day()
    allocated = [e for e in spy.events if e.type is EventType.SLOT_ALLOCATED]
    assert allocated
    for event in allocated:
        start, end = event.payload["window"]  # type: ignore[misc]
        used = [t for _, _, t in event.payload["allocation"] if t < end]  # type: ignore[union-attr]
        assert len(used) == len(set(used))  # one flight per slot
        assert len(used) <= event.payload["capacity"]  # type: ignore[operator]
    slot_delays = [
        e for e in spy.events if e.type is EventType.FLIGHT_DELAYED and e.detail == "slot"
    ]
    assert slot_delays
    assert slots.snapshot(sim.state)["games"]


def test_flights_never_leave_before_their_slot_time() -> None:
    sim, slots, _ = storm_day()
    for game in slots.games:
        for flight_id, _, minute in game["allocation"]:  # type: ignore[union-attr]
            assert sim.state.flight(flight_id).est_dep >= minute or minute > sim.state.now


def test_one_airline_alone_takes_slots_in_order_without_search() -> None:
    state = generate_day(7, DayConfig(n_flights=100))
    pk = sorted((f for f in state.departures() if f.airline == "PK"), key=lambda f: f.sched_dep)[:3]
    module = SlotModule()
    start = pk[0].sched_dep
    event = slot_shortage(start, start, start + 60, 2, [f.flight_id for f in pk])
    out = module.on_event(event, state, None)  # type: ignore[arg-type]
    assert out[0].type is EventType.SLOT_ALLOCATED
    assert module.games[-1]["searched"] is False


def test_comparison_values_agree_and_pruning_saves_nodes() -> None:
    _, slots, _ = storm_day()
    result = slots.compare()
    if result is None:
        return
    values = {v["value"] for k, v in result.items() if k != "depth"}  # type: ignore[union-attr]
    assert len(values) == 1
    assert (
        result["alpha-beta + table + ordering"]["nodes"]  # type: ignore[index]
        <= result["minimax (no pruning)"]["nodes"]  # type: ignore[index]
    )
