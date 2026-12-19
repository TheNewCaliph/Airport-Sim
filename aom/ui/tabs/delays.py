"""Delays tab: weather strip, delay forecasts per flight, the network's evidence (Scope 8.2).

The strip shows each past hour's observed weather and the Markov forecast for
the next six hours (a stacked bar of clear, rain and storm). Click an hour to
set its weather. Flights are ranked by expected delay; selecting one shows the
evidence and the posterior that produced its forecast, and its fuzzy alert.
The forecaster can be switched between the Bayesian network and M8's trained
model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QVBoxLayout,
    QWidget,
)

from aom.engine.snapshot import Snapshot
from aom.modules.delays.bayes import time_of_day
from aom.modules.delays.fuzzy import infer
from aom.ui import theme
from aom.ui.widgets import BarChart, fill, module_part, table

STATES = ("clear", "rain", "storm")


class WeatherStrip(QWidget):
    """24 hourly cells; click one to set its weather."""

    weather_set = Signal(int, str)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(66)
        self.observed: Sequence[str | None] = [None] * 24
        self.forecast: Sequence[Sequence[float]] = []
        self.hour = 0

    def set_data(
        self, observed: Sequence[str | None], forecast: Sequence[Sequence[float]], hour: int
    ) -> None:
        """New observations and forecast. O(24)."""
        self.observed, self.forecast, self.hour = observed, forecast, hour
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        p = QPainter(self)
        w = self.width() / 24
        h = self.height() - 26  # room for the hour labels and the key
        font = QFont()
        font.setPointSizeF(7)
        p.setFont(font)
        for hour in range(24):
            x = hour * w
            ahead = hour - self.hour
            if 0 <= ahead < len(self.forecast) and ahead > 0:
                y = 0.0
                for k, share in enumerate(self.forecast[ahead]):
                    p.fillRect(
                        QRectF(x + 1, y, w - 2, h * share), theme.colour(theme.WEATHER[STATES[k]])
                    )
                    y += h * share
            elif self.observed[hour] is not None:
                p.fillRect(
                    QRectF(x + 1, 0, w - 2, h),
                    theme.colour(theme.WEATHER[str(self.observed[hour])]),
                )
            else:
                p.fillRect(QRectF(x + 1, 0, w - 2, h), theme.colour(theme.LINE))
            if hour == self.hour:
                p.setPen(theme.colour(theme.BAD))
                p.drawRect(QRectF(x + 1, 0, w - 3, h - 1))
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QRectF(x, h, w, 12), Qt.AlignmentFlag.AlignCenter, f"{hour:02d}")
        cursor = 4.0  # a key, so the two colours are not a guess
        for state in STATES:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.colour(theme.WEATHER[state]))
            p.drawRect(QRectF(cursor, h + 15, 8, 8))
            p.setPen(theme.colour(theme.MUTED))
            advance = p.fontMetrics().horizontalAdvance(state)
            p.drawText(
                QRectF(cursor + 11, h + 13, advance + 6, 12),
                Qt.AlignmentFlag.AlignLeft,
                state,
            )
            cursor += 19 + advance
        p.end()

    def hour_at(self, x: float) -> int:
        """The hour under a point on the strip, always 0..23. O(1)."""
        return max(0, min(23, int(x // (max(1, self.width()) / 24))))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        hour = self.hour_at(event.position().x())
        menu = QMenu(self)
        for state in STATES:
            action = menu.addAction(f"Set {hour:02d}:00 to {state}")
            action.triggered.connect(lambda _=False, s=state: self.weather_set.emit(hour, s))
        menu.exec(self.mapToGlobal(QPoint(int(event.position().x()), int(event.position().y()))))


class DelaysTab(QWidget):
    """Forecasts, evidence and accuracy."""

    weather_set = Signal(int, str)
    forecaster_selected = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.strip = WeatherStrip()
        self.strip.weather_set.connect(self.weather_set)
        self.model = QComboBox()
        self.model.activated.connect(
            lambda _: self.forecaster_selected.emit(self.model.currentText())
        )
        self.flights = table(
            ["flight", "time", "expected min", "P(late)", "none", "15-60", ">60", "alert"]
        )
        self.flights.itemSelectionChanged.connect(self._selected)
        self.posterior = BarChart("P(delay class | evidence)")
        self.evidence = QLabel("Select a flight.")
        self.evidence.setWordWrap(True)
        self.accuracy = QLabel("-")
        self.accuracy.setWordWrap(True)
        self.snapshot: Snapshot | None = None

        top = QHBoxLayout()
        strip_box = QGroupBox("Weather by hour (observed, then the Markov forecast)")
        QVBoxLayout(strip_box).addWidget(self.strip)
        top.addWidget(strip_box, 4)
        model_box = QGroupBox("Forecaster")
        model_layout = QVBoxLayout(model_box)
        model_layout.addWidget(self.model)
        hint = QLabel("bayes = M4's network; ml = M8's trained model")
        hint.setObjectName("muted")
        model_layout.addWidget(hint)
        top.addWidget(model_box, 1)

        detail = QGroupBox("Selected flight")
        detail_layout = QVBoxLayout(detail)
        detail_layout.addWidget(self.evidence)
        detail_layout.addWidget(self.posterior)
        score = QGroupBox("Accuracy")
        QVBoxLayout(score).addWidget(self.accuracy)
        right = QVBoxLayout()
        right.addWidget(detail, 2)
        right.addWidget(score, 1)
        holder = QWidget()
        holder.setLayout(right)
        holder.setMaximumWidth(360)
        bottom = QHBoxLayout()
        bottom.addWidget(self.flights, 3)
        bottom.addWidget(holder, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(bottom, 1)

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Refresh from a new minute. O(forecast flights log forecast flights)."""
        self.snapshot = snapshot
        part = module_part(snapshot, "delays")
        assert isinstance(part, Mapping)
        self.strip.set_data(
            part.get("observed", [None] * 24), part.get("forecast", []), int(part.get("hour", 0))
        )
        models = list(part.get("models", ()))
        if [self.model.itemText(i) for i in range(self.model.count())] != models:
            self.model.clear()
            self.model.addItems(models)
        self.model.setCurrentText(str(part.get("model", "bayes")))
        expected: Mapping[str, float] = part.get("expected", {})
        distribution: Mapping[str, Sequence[float]] = part.get("distribution", {})
        probability: Mapping[str, float] = part.get("probability", {})
        alerts: Mapping[str, str] = part.get("alerts", {})
        times = {f.flight_id: f.estimated for f in snapshot.flights}
        ranked = sorted(expected, key=lambda fid: (-expected[fid], fid))
        rows = []
        for fid in ranked[:150]:
            d = distribution.get(fid, (0.0, 0.0, 0.0))
            rows.append(
                [
                    fid,
                    theme.clock(times.get(fid, 0)),
                    expected[fid],
                    f"{probability.get(fid, 0):.0%}",
                    f"{d[0]:.0%}",
                    f"{d[1]:.0%}",
                    f"{d[2]:.0%}",
                    alerts.get(fid, ""),
                ]
            )
        fill(self.flights, rows)
        stats = part.get("stats", {})
        training = part.get("training") or {}
        assert isinstance(stats, Mapping) and isinstance(training, Mapping)
        live = (
            f"Today so far: Brier {part.get('brier')} vs historical average "
            f"{part.get('brier_baseline')}, "
            f"accuracy {part.get('accuracy')} on {stats.get('scored', 0)} flights."
            if part.get("brier") is not None
            else "Today: no flight has left yet."
        )
        self.accuracy.setText(
            f"Network tables learned from {training.get('train_samples', 0):,} simulated past "
            "flights; "
            f"held-out Brier {training.get('brier_learned')} (prior estimates "
            f"{training.get('brier_prior')}, "
            "average "
            f"{training.get('brier_baseline')}).<br>{live}<br>"
            f"Delays propagated: {stats.get('propagated', 0)}, storm hours "
            f"{stats.get('storm_hours', 0)}, "
            f"slot shortages {stats.get('slot_shortages', 0)}, automatic cancellations "
            f"{stats.get('auto_cancels', 0)}, connections at risk "
            f"{part.get('connections_at_risk', 0)}."
        )
        self._selected()

    def _selected(self) -> None:
        if self.snapshot is None:
            return
        row = self.flights.currentRow()
        cell = self.flights.item(row, 0) if row >= 0 else None
        if cell is None:
            return
        fid = cell.text()
        part = module_part(self.snapshot, "delays")
        assert isinstance(part, Mapping)
        dist = part.get("distribution", {}).get(fid)
        if dist is None:
            return
        flight = next((f for f in self.snapshot.flights if f.flight_id == fid), None)
        if flight is None:
            return
        hour = flight.estimated // 60
        ahead = max(0, min(6, hour - int(part.get("hour", 0))))
        forecast = part.get("forecast", [])
        weather = forecast[ahead] if ahead < len(forecast) else (1.0, 0.0, 0.0)
        expected = float(part.get("expected", {}).get(fid, 0.0))
        late = float(part.get("probability", {}).get(fid, 0.0))
        alert = infer(expected, late)
        band = ("morning", "midday", "evening")[time_of_day(flight.estimated)]
        self.evidence.setText(
            f"<b>{fid}</b> {flight.origin} to {flight.destination}, "
            f"{theme.clock(flight.estimated)}<br>"
            f"Weather at {hour:02d}:00 (forecast {ahead} h ahead): clear {weather[0]:.0%}, "
            f"rain {weather[1]:.0%}, storm {weather[2]:.0%}<br>"
            f"Time of day: {band}. Delay so far: {flight.delay} min.<br>"
            f"Expected delay {expected:.0f} min, P(15+ min) {late:.0%}.<br>"
            f"Fuzzy alert: <b>{alert.level}</b> (score {alert.score:.0f}/100)"
        )
        self.posterior.set_data(list(dist), ["none (<15)", "moderate", "severe (>60)"])
