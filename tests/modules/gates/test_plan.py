"""Turns and the validator (Project Scope 5.2)."""

from aom.model.entities import Aircraft, AircraftSize, Direction, Flight, FlightStatus, Gate
from aom.model.generator import DayConfig, generate_day
from aom.modules.gates.plan import GateTurn, build_turns, validate_plan


def make_turn(
    turn_id: str,
    arrive: int | None,
    depart: int | None,
    size: AircraftSize = AircraftSize.NARROW,
    international: bool = False,
) -> GateTurn:
    aircraft = Aircraft(turn_id, "PK", "A320", size, 174, 35)
    arrival = departure = None
    if arrive is not None:
        arrival = Flight(
            f"{turn_id}A", "PK", turn_id, "LHE", "KHI", Direction.ARRIVAL,
            arrive - 90, arrive, international, 174,
        )  # fmt: skip
    if depart is not None:
        departure = Flight(
            f"{turn_id}D", "PK", turn_id, "KHI", "LHE", Direction.DEPARTURE,
            depart, depart + 90, international, 174,
        )  # fmt: skip
    return GateTurn(turn_id, aircraft, arrival, departure)


GATES = [
    Gate("A1", "A", False, False),
    Gate("B1", "B", False, True),
    Gate("C1", "C", True, True),
    Gate("R1", "R", True, True, remote=True),
]


def kinds(turns: list[GateTurn], plan: dict[str, str]) -> list[str]:
    return sorted(v.kind for v in validate_plan(turns, plan, GATES))


def test_every_flight_belongs_to_exactly_one_turn() -> None:
    day = generate_day(7, DayConfig(n_flights=80))
    turns = build_turns(day)
    seen = [leg.flight_id for t in turns for leg in (t.arrival, t.departure) if leg]
    assert sorted(seen) == sorted(f.flight_id for f in day.flights)
    assert any(t.arrival is None for t in turns) and any(t.departure is None for t in turns)


def test_times_cover_two_flight_and_one_flight_turns() -> None:
    assert make_turn("X", 600, 700).times() == (600, 700)
    assert make_turn("X", None, 700).times() == (665, 700)  # parked min_turn before departure
    assert make_turn("X", 600, None).times() == (600, 635)


def test_departure_cannot_precede_minimum_turn_after_a_late_arrival() -> None:
    turn = make_turn("X", 600, 700)
    assert turn.arrival is not None
    turn.arrival.est_arr = 690
    assert turn.times() == (690, 725)


def test_cancelled_leg_shrinks_the_turn() -> None:
    turn = make_turn("X", 600, 700)
    assert turn.departure is not None
    turn.departure.status = FlightStatus.CANCELLED
    assert turn.times() == (600, 635)
    assert turn.arrival is not None
    turn.arrival.status = FlightStatus.CANCELLED
    assert turn.times() is None and turn.finished(0)


def test_locked_and_finished_follow_the_flights() -> None:
    turn = make_turn("X", 600, 700)
    assert not turn.locked(620) and not turn.finished(620)
    assert turn.arrival is not None and turn.departure is not None
    turn.arrival.status = FlightStatus.ARRIVED
    assert turn.locked(620)
    turn.departure.status = FlightStatus.DEPARTED
    assert turn.finished(720)


def test_valid_plan_has_no_violations() -> None:
    turns = [make_turn("X", 600, 700), make_turn("Y", 650, 750)]
    assert kinds(turns, {"X": "A1", "Y": "B1"}) == []


def test_overlap_is_reported_but_touching_endpoints_are_not() -> None:
    first = make_turn("X", 600, 700)  # buffered 590..710
    touching = make_turn("Y", 720, 800)  # buffered 710..810
    overlapping = make_turn("Z", 719, 800)  # buffered 709..810
    assert kinds([first, touching], {"X": "A1", "Y": "A1"}) == []
    assert kinds([first, overlapping], {"X": "A1", "Z": "A1"}) == ["overlap"]


def test_size_customs_missing_and_unknown_gate() -> None:
    wide = make_turn("W", 600, 700, AircraftSize.WIDE)
    international = make_turn("I", 900, 1000, international=True)
    gone = make_turn("G", 600, 700)
    lost = make_turn("L", 600, 700)
    plan = {"W": "A1", "I": "A1", "L": "Q9"}
    assert kinds([wide, international, gone, lost], plan) == [
        "customs",
        "missing",
        "size",
        "unknown_gate",
    ]


def test_mid_size_does_not_fit_a_narrow_gate() -> None:
    mid = make_turn("M", 600, 700, AircraftSize.MID)
    gates = [Gate("N", "A", False, False, max_size=AircraftSize.NARROW)]
    assert [v.kind for v in validate_plan([mid], {"M": "N"}, gates)] == ["size"]


def test_remote_stand_shared_by_two_turns_counts_against_the_limit() -> None:
    turns = [make_turn("X", 600, 700), make_turn("Y", 620, 720)]
    assert kinds(turns, {"X": "R1", "Y": "R1"}) == ["overlap", "remote"]
