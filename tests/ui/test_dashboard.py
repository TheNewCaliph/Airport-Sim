"""The dashboard builds, runs a few simulated minutes and draws every tab (offscreen)."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtWidgets import QApplication

from aom.engine.events import flight_cancelled
from aom.ui import theme
from aom.ui.airport_view import AirportView, along
from aom.ui.app import MainWindow


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def pump(app: QApplication, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def test_along_walks_a_polyline() -> None:
    (x, y), heading = along([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)], 0.75)
    assert (x, y) == pytest.approx((10.0, 5.0))
    assert heading == pytest.approx(3.14159 / 2, abs=1e-3)


def test_every_tab_draws_and_commands_reach_the_engine(app: QApplication) -> None:
    window = MainWindow(seed=5, flights=60)
    window.show()
    deadline = time.time() + 120
    while window.snapshot is None and time.time() < deadline:
        pump(app, 0.2)
    assert window.snapshot is not None
    victim = next(f.flight_id for f in window.snapshot.flights if not f.arrival)
    window._command(flight_cancelled(0, victim, "test"))
    pump(app, 1.0)
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        pump(app, 0.2)
        assert not window.grab().isNull()
    statuses = {f.flight_id: f.status for f in window.snapshot.flights}
    assert statuses[victim] == "cancelled"
    window.close()
    pump(app, 0.3)


def test_airport_view_places_every_gate(app: QApplication) -> None:
    view = AirportView()
    view.set_gates(["A1", "A2", "B1", "C1", "R1"])
    assert set(view.stands) == {"A1", "A2", "B1", "C1", "R1"}
    assert view.stands["A1"][0] < view.stands["B1"][0] < view.stands["C1"][0] < view.stands["R1"][0]
