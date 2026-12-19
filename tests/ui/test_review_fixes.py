"""Edge cases from the UI review: end of day, the last hour of the strip, dragging off the chart."""

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QAction, QMouseEvent
from PySide6.QtWidgets import QApplication, QStatusBar

from aom.ui import theme
from aom.ui.app import MainWindow
from aom.ui.tabs.delays import WeatherStrip
from aom.ui.tabs.operations import ROW, GateChart


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def mouse(kind: QEvent.Type, point: QPointF) -> QMouseEvent:
    return QMouseEvent(
        kind,
        point,
        point,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )


def test_the_play_button_resets_when_the_day_ends(app: QApplication) -> None:
    """The engine stops itself at midnight; the button must offer Play again, not Pause."""
    bar = QStatusBar()
    window = SimpleNamespace(running=True, play_action=QAction("Pause"), statusBar=lambda: bar)
    MainWindow._status(window, "End of day.")  # type: ignore[arg-type]
    assert window.running is False
    assert window.play_action.text() == "Play"
    assert bar.currentMessage() == "End of day."
    MainWindow._status(window, "Ready. Press Play.")  # type: ignore[arg-type]
    assert window.play_action.text() == "Play"


def test_every_pixel_of_the_weather_strip_is_an_hour_of_the_day(app: QApplication) -> None:
    """The last pixel used to ask about hour 24, which does not exist."""
    strip = WeatherStrip()
    strip.resize(480, 60)
    assert strip.hour_at(0.0) == 0
    assert strip.hour_at(19.9) == 0 and strip.hour_at(20.0) == 1
    assert strip.hour_at(479.0) == 23 and strip.hour_at(480.0) == 23
    assert strip.hour_at(-3.0) == 0


def test_dragging_below_the_last_gate_moves_nothing(app: QApplication) -> None:
    chart = GateChart()
    chart.resize(800, 200)
    chart.gates = ["A1", "A2"]
    chart._bars = [(chart.rect().toRectF().adjusted(60, ROW + 2, 0, -(200 - 2 * ROW)), "PK1", "A1")]
    moves: list[tuple[str, str]] = []
    chart.move_requested.connect(lambda flight, gate: moves.append((flight, gate)))
    start = QPointF(100.0, ROW + 6)
    app.sendEvent(chart, mouse(QEvent.Type.MouseButtonPress, start))
    chart._drag_y = 190.0  # far below the last row
    bars = list(chart._bars)
    assert not chart.grab().isNull()  # painting rebuilds the bars from the (empty) plan
    chart._bars = bars
    app.sendEvent(chart, mouse(QEvent.Type.MouseButtonRelease, QPointF(100.0, 190.0)))
    assert moves == []
    app.sendEvent(chart, mouse(QEvent.Type.MouseButtonPress, start))
    app.sendEvent(chart, mouse(QEvent.Type.MouseButtonRelease, QPointF(100.0, 2 * ROW + 6)))
    assert moves == [("PK1", "A2")]
