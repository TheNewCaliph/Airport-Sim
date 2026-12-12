"""The trained M8 model as an M4 forecaster, so the Delays tab can switch to it.

Each simulated flight is mapped onto the same features the model learned from:
hour, day of week and month, airline, origin and destination, distance (from
airport coordinates, in miles like the BTS data), congestion counted from the
simulated schedule, and the inbound aircraft's delay from its rotation.

The simulated airport and most of its airlines are not in the US data, so
their categories fall into "other". The model still reacts to the hour,
congestion and inbound delay, which carry most of the signal; the report
states this limitation plainly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from aom.modules.delays.forecast import FlightContext


class MLForecaster:
    """Wraps a saved model (``models/delay_model.joblib``) in M4's interface."""

    def __init__(self, bundle: dict[str, object], name: str = "ml") -> None:
        self.name = name
        self.model = bundle["model"]
        self.encoder = bundle["encoder"]
        self.features = list(bundle["features"])  # type: ignore[call-overload]

    def predict(
        self,
        weather: Sequence[float],
        minute: int,
        inbound_late: bool | None,
        context: FlightContext | None = None,
    ) -> tuple[float, float, float]:
        """P(none), P(moderate), P(severe) from the trained model. O(model)."""
        frame = pd.DataFrame([self.row(minute, inbound_late, context)])
        probs = self.model.predict_proba(self.encoder.transform(frame))[0]  # type: ignore[attr-defined]
        return (float(probs[0]), float(probs[1]), float(probs[2]))

    def predict_many(
        self, cases: Sequence[tuple[int, bool | None, FlightContext | None]]
    ) -> list[tuple[float, float, float]]:
        """Forecast many flights in one call: (minute, inbound late, context) each.

        Building one table and calling the model once is far faster than one
        call per flight. O(n * model).
        """
        if not cases:
            return []
        frame = pd.DataFrame([self.row(m, late, ctx) for m, late, ctx in cases])
        probs = self.model.predict_proba(self.encoder.transform(frame))  # type: ignore[attr-defined]
        return [(float(p[0]), float(p[1]), float(p[2])) for p in probs]

    @staticmethod
    def row(
        minute: int, inbound_late: bool | None, context: FlightContext | None
    ) -> dict[str, object]:
        """One flight's feature row. O(1)."""
        ctx = context or FlightContext()
        if ctx.inbound_delay is not None:
            prev, has = float(ctx.inbound_delay), 1
        elif inbound_late is not None:
            prev, has = (30.0 if inbound_late else 0.0), 1
        else:
            prev, has = 0.0, 0
        return {
            "hour": (minute // 60) % 24,
            "day_of_week": ctx.day_of_week,
            "month": ctx.month,
            "distance": ctx.distance_miles,
            "congestion": ctx.congestion,
            "prev_delay": prev,
            "has_prev": has,
            "tail_missing": 0,
            "airline": ctx.airline,
            "origin": ctx.origin,
            "dest": ctx.dest,
        }


def load_forecaster(path: str | Path) -> MLForecaster | None:
    """The saved model as a forecaster, or None if there is no model file. O(load)."""
    target = Path(path)
    if not target.exists():
        return None
    from joblib import load

    return MLForecaster(load(target))
