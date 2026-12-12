"""Static gate compatibility domains derived with forward-chaining rules.

A turn is an aircraft's visit to a gate: an arrival and its next departure, or
a single flight at the start or end of the day. The rules below say which
gates a turn may use (size and customs) and which it would rather use
(terminal preference). Nothing here depends on the time of day; overlaps
between turns are the constraint graph's job.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from aom.model.entities import Aircraft, AircraftSize, Direction, Flight, Gate
from aom.modules.gates.rules import Fact, ForwardChainer, HornRule, Variable
from aom.modules.gates.turn import Turn

# Soft goal (Project Scope 5.2): each airline likes certain terminals. Home
# carriers prefer the narrow-body terminals so the wide-body terminal stays
# free; foreign carriers prefer the international and wide-body terminals.
AIRLINE_TERMINALS: tuple[tuple[str, str], ...] = (
    ("PK", "A"),
    ("PK", "B"),
    ("PA", "A"),
    ("PA", "B"),
    ("9P", "A"),
    ("9P", "B"),
    ("ER", "A"),
    ("ER", "B"),
    ("EK", "C"),
    ("QR", "C"),
    ("QR", "B"),
    ("FZ", "B"),
    ("G9", "B"),
    ("TK", "C"),
)


@dataclass(frozen=True, slots=True)
class TurnContext:
    """Associate a temporal turn with its aircraft and its flights.

    A turn has an arrival, a departure or both. A one-flight turn is the first
    departure or the last arrival of an aircraft's day.
    """

    turn_id: str
    turn: Turn
    aircraft: Aircraft
    arrival: Flight | None
    departure: Flight | None

    def __post_init__(self) -> None:
        if not self.turn_id:
            raise ValueError("turn_id must not be empty")
        if self.arrival is None and self.departure is None:
            raise ValueError("a turn needs an arrival or a departure flight")
        if self.arrival is not None:
            if self.arrival.direction is not Direction.ARRIVAL:
                raise ValueError("arrival flight must have Direction.ARRIVAL")
            if self.arrival.tail != self.aircraft.tail:
                raise ValueError("arrival flight tail must match aircraft tail")
        if self.departure is not None:
            if self.departure.direction is not Direction.DEPARTURE:
                raise ValueError("departure flight must have Direction.DEPARTURE")
            if self.departure.tail != self.aircraft.tail:
                raise ValueError("departure flight tail must match aircraft tail")


@dataclass(frozen=True, slots=True)
class TurnGateDomain:
    """The gates statically compatible with one turn, and the preferred ones."""

    context: TurnContext
    gates: tuple[Gate, ...]
    preferred: tuple[Gate, ...] = ()


def derive_gate_domains(
    contexts: Iterable[TurnContext], gates: Iterable[Gate]
) -> tuple[TurnGateDomain, ...]:
    """Derive static gate domains without applying temporal overlap constraints.

    Runs the Horn rules to a fixed point, so cost is that of forward chaining
    over about O(turns * gates) facts, roughly linear in that count.
    """
    turn_contexts = tuple(contexts)
    gate_list = tuple(gates)

    turn_ids: set[str] = set()
    for context in turn_contexts:
        if context.turn_id in turn_ids:
            raise ValueError(f"duplicate turn_id {context.turn_id!r}")
        turn_ids.add(context.turn_id)

    facts: list[Fact] = []
    for context in turn_contexts:
        turn_id = context.turn_id
        facts.append(Fact("turn", (turn_id,)))
        size = context.aircraft.size
        if size is AircraftSize.WIDE:
            facts.append(Fact("turn_wide", (turn_id,)))
        elif size is AircraftSize.MID:
            facts.append(Fact("turn_mid", (turn_id,)))
        else:
            facts.append(Fact("turn_narrow", (turn_id,)))
        facts.append(Fact("turn_airline", (turn_id, context.aircraft.airline)))

        legs = []
        if context.arrival is not None:
            facts.append(Fact("turn_arrival", (turn_id, context.arrival.flight_id)))
            legs.append(context.arrival)
        if context.departure is not None:
            facts.append(Fact("turn_departure", (turn_id, context.departure.flight_id)))
            legs.append(context.departure)
        for flight in legs:
            predicate = "flight_international" if flight.international else "flight_domestic"
            facts.append(Fact(predicate, (turn_id, flight.flight_id)))
        if not any(flight.international for flight in legs):
            facts.append(Fact("turn_all_domestic", (turn_id,)))

    gate_keys: list[tuple[str, Gate]] = []
    for index, gate in enumerate(gate_list):
        gate_key = f"gate-{index}"
        gate_keys.append((gate_key, gate))
        facts.append(Fact("gate", (gate_key,)))
        facts.append(Fact("gate_terminal", (gate_key, gate.terminal)))
        facts.append(Fact("gate_accepts_narrow", (gate_key,)))
        if gate.fits(AircraftSize.MID):
            facts.append(Fact("gate_accepts_mid", (gate_key,)))
        if gate.wide_body:
            facts.append(Fact("gate_accepts_wide", (gate_key,)))
        facts.append(Fact("gate_has_customs" if gate.customs else "gate_no_customs", (gate_key,)))
    for airline, terminal in AIRLINE_TERMINALS:
        facts.append(Fact("airline_prefers", (airline, terminal)))

    inferred = set(ForwardChainer(facts, _gate_rules()).run())

    domains: list[TurnGateDomain] = []
    for context in turn_contexts:
        compatible_gates = tuple(
            gate
            for gate_key, gate in gate_keys
            if Fact("compatible", (context.turn_id, gate_key)) in inferred
        )
        preferred_gates = tuple(
            gate
            for gate_key, gate in gate_keys
            if Fact("preferred", (context.turn_id, gate_key)) in inferred
        )
        domains.append(TurnGateDomain(context, compatible_gates, preferred_gates))
    return tuple(domains)


def _gate_rules() -> tuple[HornRule, ...]:
    """Return the positive Horn clauses for aircraft size, customs and preference."""
    turn = Variable("turn")
    flight = Variable("flight")
    gate = Variable("gate")
    airline = Variable("airline")
    terminal = Variable("terminal")

    return (
        HornRule(
            Fact("turn_requires_customs", (turn,)),
            (
                Fact("turn_arrival", (turn, flight)),
                Fact("flight_international", (turn, flight)),
            ),
        ),
        HornRule(
            Fact("turn_requires_customs", (turn,)),
            (
                Fact("turn_departure", (turn, flight)),
                Fact("flight_international", (turn, flight)),
            ),
        ),
        HornRule(
            Fact("turn_customs_optional", (turn,)),
            (Fact("turn_all_domestic", (turn,)),),
        ),
        HornRule(
            Fact("size_compatible", (turn, gate)),
            (Fact("turn_wide", (turn,)), Fact("gate_accepts_wide", (gate,))),
        ),
        HornRule(
            Fact("size_compatible", (turn, gate)),
            (Fact("turn_mid", (turn,)), Fact("gate_accepts_mid", (gate,))),
        ),
        HornRule(
            Fact("size_compatible", (turn, gate)),
            (Fact("turn_narrow", (turn,)), Fact("gate_accepts_narrow", (gate,))),
        ),
        HornRule(
            Fact("customs_compatible", (turn, gate)),
            (Fact("turn_requires_customs", (turn,)), Fact("gate_has_customs", (gate,))),
        ),
        HornRule(
            Fact("customs_compatible", (turn, gate)),
            (Fact("turn_customs_optional", (turn,)), Fact("gate_has_customs", (gate,))),
        ),
        HornRule(
            Fact("customs_compatible", (turn, gate)),
            (Fact("turn_customs_optional", (turn,)), Fact("gate_no_customs", (gate,))),
        ),
        HornRule(
            Fact("compatible", (turn, gate)),
            (
                Fact("turn", (turn,)),
                Fact("gate", (gate,)),
                Fact("size_compatible", (turn, gate)),
                Fact("customs_compatible", (turn, gate)),
            ),
        ),
        HornRule(
            Fact("preferred", (turn, gate)),
            (
                Fact("compatible", (turn, gate)),
                Fact("turn_airline", (turn, airline)),
                Fact("airline_prefers", (airline, terminal)),
                Fact("gate_terminal", (gate, terminal)),
            ),
        ),
    )
