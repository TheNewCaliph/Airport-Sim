"""Delay forecasters: the Bayesian network, and a slot for M8's learned models.

A forecaster turns *evidence* into probabilities for the three delay classes.
It never sees the hidden world. Anything with a ``name`` and a ``predict``
method can be plugged in, so M8's trained classifiers use the same interface
and the Delays tab can switch between them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from aom.modules.delays.bayes import BayesNet, time_of_day


@dataclass(frozen=True, slots=True)
class FlightContext:
    """What a learned model needs to know about a flight beyond the network's evidence."""

    airline: str = "other"
    origin: str = "other"
    dest: str = "other"
    distance_miles: float = 500.0
    congestion: int = 10  # departures scheduled in the same hour at the origin
    inbound_delay: float | None = None  # minutes, if the inbound aircraft has landed
    day_of_week: int = 1
    month: int = 12


class Forecaster(Protocol):
    """Anything that can forecast a flight's delay class."""

    name: str

    def predict(
        self,
        weather: Sequence[float],
        minute: int,
        inbound_late: bool | None,
        context: FlightContext | None = None,
    ) -> tuple[float, float, float]:
        """P(none), P(moderate), P(severe) for a flight at ``minute``.

        ``weather`` is the forecast distribution over clear/rain/storm for the
        flight's hour; ``inbound_late`` is None when the inbound aircraft's
        status is not known yet. O(1) for the network, O(trees) for learned models.
        """
        ...


class BayesForecaster:
    """Exact inference by enumeration in a :class:`BayesNet`."""

    def __init__(self, net: BayesNet, name: str = "bayes") -> None:
        self.net = net
        self.name = name

    def predict(
        self,
        weather: Sequence[float],
        minute: int,
        inbound_late: bool | None,
        context: FlightContext | None = None,
    ) -> tuple[float, float, float]:
        """P(D | evidence), with the Markov forecast as the weather prior. O(108).

        ``context`` is ignored: the network uses only weather, time and inbound.
        """
        inbound = None if inbound_late is None else (1 if inbound_late else 0)
        return self.net.delay_distribution(
            time=time_of_day(minute), inbound=inbound, weather_prior=weather
        )
