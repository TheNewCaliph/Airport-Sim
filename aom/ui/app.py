"""The AOM dashboard: one window, the airport view above six tabs (Project Scope 8).

python -m aom.ui                       # seed 7, 200 flights
python -m aom.ui --seed 3 --flights 300

The toolbar (on every tab) has the clock, play and pause, the speed (1x, 10x,
60x simulated minutes per second) and three scenario buttons: inject a storm,
cancel a flight, reset the day. The status line shows the seed, so any run can
be reproduced.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QInputDialog,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QToolBar,
    QWidget,
)

from aom.engine.events import (
    flight_cancelled,
    gate_change_requested,
    undo_gate_change,
    weather_changed,
)
from aom.engine.snapshot import Snapshot
from aom.model.entities import Event
from aom.model.state import AirportState
from aom.ui import theme
from aom.ui.airport_view import AirportView
from aom.ui.tabs.delays import DelaysTab
from aom.ui.tabs.inspector import InspectorTab
from aom.ui.tabs.operations import OperationsTab
from aom.ui.tabs.rebooking import RebookingTab
from aom.ui.tabs.slots import SlotsTab
from aom.ui.tabs.terminal import TerminalTab
from aom.ui.worker import EngineWorker

SPEEDS = ("1x", "10x", "60x")
TAB_REFRESH_MS = 200  # the visible tab is redrawn at most five times a second


class MainWindow(QMainWindow):
    """Toolbar, airport view and tabs; talks to the engine only through signals."""

    play_requested = Signal()
    pause_requested = Signal()
    speed_requested = Signal(int)
    reset_requested = Signal(int, int)
    command_requested = Signal(object)
    call_requested = Signal(object)

    def __init__(self, seed: int = 7, flights: int = 200) -> None:
        super().__init__()
        self.setWindowTitle("Airport Operations Manager")
        self.resize(1400, 900)
        self.seed, self.flights = seed, flights
        self.gates: list[str] = []
        self.snapshot: Snapshot | None = None

        self.view = AirportView()
        self.operations = OperationsTab()
        self.delays = DelaysTab()
        self.rebooking = RebookingTab()
        self.terminal = TerminalTab()
        self.slots = SlotsTab()
        self.inspector = InspectorTab()
        self.tabs = QTabWidget()
        for widget, name in (
            (self.operations, "Operations"),
            (self.delays, "Delays"),
            (self.rebooking, "Rebooking"),
            (self.inspector, "Inspector"),
            (self.terminal, "Terminal"),
            (self.slots, "Slots"),
        ):
            self.tabs.addTab(widget, name)
        self.tabs.currentChanged.connect(lambda _: self._render())
        # Tables are slow to rebuild, so at 60x the tab is redrawn on this timer, not
        # every simulated minute. The clock and the airport view still update every minute.
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(TAB_REFRESH_MS)
        self._render_timer.timeout.connect(self._render)
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.addWidget(self.view)
        self.split.addWidget(self.tabs)
        # Neither pane may be dragged shut: collapsing the tabs used to leave
        # the handle on the window edge with no way to pull it back.
        self.split.setChildrenCollapsible(False)
        self.view.setMinimumHeight(260)
        self.tabs.setMinimumHeight(300)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 4)
        self.split.setSizes([430, 500])
        self.setCentralWidget(self.split)
        self._toolbar()
        self._wire()
        self._start_engine()

    # ---------------------------------------------------------------- set-up

    def _toolbar(self) -> None:
        bar = QToolBar("Simulation")
        bar.setMovable(False)
        self.addToolBar(bar)
        self.clock = QLabel(" --:-- ")
        self.clock.setObjectName("kpi")
        bar.addWidget(self.clock)
        bar.addSeparator()
        self.play_action = bar.addAction("Play")
        self.play_action.setShortcut("Space")
        self.play_action.setToolTip("Start or stop the clock (Space)")
        self.play_action.triggered.connect(self._toggle)
        self.speed = QComboBox()
        self.speed.addItems(SPEEDS)
        self.speed.setCurrentIndex(1)
        self.speed.activated.connect(lambda i: self.speed_requested.emit(int(SPEEDS[i][:-1])))
        bar.addWidget(QLabel(" speed "))
        bar.addWidget(self.speed)
        bar.addSeparator()
        for text, tip, slot in (
            ("Inject storm", "Send a storm over the field at an hour you choose", self._storm),
            ("Cancel flight", "Cancel one flight and rebook its passengers", self._cancel_dialog),
            ("Reset day", "Start again, with the same day or a new one", self._reset),
        ):
            action = bar.addAction(text)
            action.setToolTip(tip)
            action.triggered.connect(slot)
        bar.addSeparator()
        self.full_action = bar.addAction("Full airfield")
        self.full_action.setShortcut("F11")
        self.full_action.setToolTip("Give the airfield the whole window (F11)")
        self.full_action.triggered.connect(self._full_airfield)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        self.status_label = QLabel("")
        self.status_label.setObjectName("muted")
        bar.addWidget(self.status_label)
        self.running = False
        self.resume_after_call = False
        self.day_over = False
        self.day_label = QLabel("")
        self.day_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self.day_label)  # never overwritten by a message

    def _wire(self) -> None:
        self.operations.move_requested.connect(
            lambda flight, gate: self._command(gate_change_requested(0, flight, gate))
        )
        self.operations.undo_requested.connect(lambda: self._command(undo_gate_change(0)))
        self.delays.weather_set.connect(self._set_weather)
        self.delays.forecaster_selected.connect(
            lambda name: self._module_call("delays", lambda m: m.use(name))
        )
        self.rebooking.cancel_requested.connect(self._cancel)
        self.rebooking.algorithm_selected.connect(
            lambda name: self._module_call("rebooking", lambda m: m.set_algorithm(name))
        )
        self.rebooking.compare_requested.connect(
            lambda: self._module_call(
                "rebooking",
                lambda m: m.compare_algorithms(),
                busy="Running all five searches over the same passengers...",
            )
        )
        self.terminal.reoptimise_requested.connect(
            lambda: self._module_call(
                "terminal",
                lambda m: m.optimise(self.snapshot.clock if self.snapshot else 0),
                busy="Annealing a new staffing plan...",
            )
        )
        self.terminal.lanes_set.connect(
            lambda hour, lanes: self._module_call("terminal", lambda m: m.set_lanes(hour, lanes))
        )
        self.slots.compare_requested.connect(
            lambda: self._module_call(
                "slots", lambda m: m.compare(), busy="Re-searching with each switch off..."
            )
        )
        self.view.flight_clicked.connect(self._flight_clicked)

    def _start_engine(self) -> None:
        self.thread_ = QThread(self)
        self.worker = EngineWorker(self.seed, self.flights)
        self.worker.moveToThread(self.thread_)
        self.thread_.started.connect(self.worker.start)
        self.worker.snapshot_ready.connect(self._snapshot)
        self.worker.status.connect(self._status)
        self.worker.loaded.connect(self._loaded)
        self.worker.call_done.connect(self._call_done)
        self.play_requested.connect(self.worker.play)
        self.pause_requested.connect(self.worker.pause)
        self.speed_requested.connect(self.worker.set_speed)
        self.reset_requested.connect(self.worker.reset)
        self.command_requested.connect(self.worker.command)
        self.call_requested.connect(self.worker.call)
        self.thread_.start()

    # -------------------------------------------------------------- actions

    def _command(self, event: Event) -> None:
        self.command_requested.emit(event)

    def _module_call(self, name: str, action: Callable[[Any], object], busy: str = "") -> None:
        """Ask a module to do something on the engine thread.

        Some of these take seconds (comparing five searches over a cancelled
        flight's passengers, re-annealing the staffing plan). The engine cannot
        tick while one runs, so the clock would simply stop with no explanation
        and the dashboard would look dead. For those, say what is happening and
        pause the clock first, then start it again when the answer arrives.
        """
        worker = self.worker

        def run(state: AirportState) -> None:
            action(worker.module(name))

        if busy:
            self.resume_after_call = self.running
            if self.running:
                self.running = False
                self.play_action.setText("Play")
                self.pause_requested.emit()
            self.statusBar().showMessage(f"{busy} The clock waits until it is done.")
            QApplication.processEvents()  # let that message reach the screen first
        self.call_requested.emit(run)

    def _toggle(self) -> None:
        if self.day_over and not self.running:
            self.statusBar().showMessage("The day is over. Reset day to run another one.")
            return
        self.running = not self.running
        self.play_action.setText("Pause" if self.running else "Play")
        (self.play_requested if self.running else self.pause_requested).emit()
        now = theme.clock(self.snapshot.clock) if self.snapshot else ""
        self.statusBar().showMessage(
            f"Running since {now}. Press Space to pause."
            if self.running
            else f"Paused at {now}. Press Space to carry on."
        )

    def _full_airfield(self) -> None:
        """Hand the whole window to the airfield, and give it back. O(1)."""
        showing = not self.tabs.isVisible()
        self.tabs.setVisible(showing)
        self.full_action.setText("Full airfield" if showing else "Show tabs")
        if showing:
            self.split.setSizes([430, 500])

    def _ready_for_dialog(self) -> None:
        """Bring the window forward before a modal dialog opens on top of it.

        A modal dialog that opens behind an inactive window looks exactly like
        a frozen app: the dashboard stops taking clicks and nothing says why.
        """
        self.raise_()
        self.activateWindow()
        QApplication.processEvents()

    def _storm(self) -> None:
        now = self.snapshot.clock if self.snapshot else 0
        self._ready_for_dialog()
        hour, ok = QInputDialog.getInt(
            self,
            "Inject storm",
            "Storm at hour (08 and 20 are the busiest, so they make a slot game):",
            max(8, now // 60 + 1),
            0,
            23,
        )
        if ok:
            self._set_weather(hour, "storm")

    def _set_weather(self, hour: int, state: str) -> None:
        self._command(weather_changed(0, hour, state, "user"))
        now = self.snapshot.clock if self.snapshot else 0
        if hour == now // 60:  # the current hour: observe it at once
            self._command(weather_changed(0, hour, state, "world"))

    def _cancel_dialog(self) -> None:
        if self.snapshot is None:
            return
        options = [
            f.flight_id
            for f in self.snapshot.flights
            if f.status not in ("departed", "arrived", "cancelled")
        ]
        self._ready_for_dialog()
        choice, ok = QInputDialog.getItem(self, "Cancel flight", "Flight:", options, 0, False)
        if ok and choice:
            self._cancel(choice)

    def _cancel(self, flight_id: str) -> None:
        if flight_id:
            self._command(flight_cancelled(0, flight_id, "user"))
            self.tabs.setCurrentWidget(self.rebooking)

    def _reset(self) -> None:
        self._ready_for_dialog()
        seed, ok = QInputDialog.getInt(self, "Reset day", "Seed:", self.seed, 0, 10_000)
        if ok:
            self.seed = seed
            self.running = False
            self.day_over = False
            self.play_action.setText("Play")
            self.play_action.setEnabled(True)
            self.day_label.setText("")
            self.view.selected = None  # a new day: the old selection is gone
            self.view.follow = False
            self.reset_requested.emit(seed, self.flights)

    def _flight_clicked(self, flight_id: str) -> None:
        """Jump to the flight's forecast in Delays, or say why there is none.

        Only the visible tab is refreshed each tick, so the Delays table is filled
        here first. It lists M4's forecasts, which cover flights still to depart;
        an aircraft that has landed or is parked has no row, and the status bar
        says so instead of switching to a tab that would not show it.
        """
        if self.snapshot is not None:
            self.delays.show_snapshot(self.snapshot)
        for row in range(self.delays.flights.rowCount()):
            item = self.delays.flights.item(row, 0)
            if item is not None and item.text() == flight_id:
                self.delays.flights.selectRow(row)
                self.tabs.setCurrentWidget(self.delays)
                return
        flight = next(
            (
                f
                for f in (self.snapshot.flights if self.snapshot else ())
                if f.flight_id == flight_id
            ),
            None,
        )
        if flight is None:
            return
        phase = (flight.phase or "").replace("_", " ")
        gate = f", gate {flight.gate_id}" if flight.gate_id else ""
        late = f", {flight.delay} min late" if flight.delay else ", on time"
        self.statusBar().showMessage(
            f"{flight_id}  {flight.origin} to {flight.destination}: {phase}{gate}{late}. "
            "No delay forecast: M4 forecasts flights still to depart."
        )

    # ------------------------------------------------------------- updates

    def _loaded(self, info: dict[str, object]) -> None:
        self.gates = list(info["gates"])  # type: ignore[call-overload]
        self.view.set_gates(self.gates)
        flights = [str(row[0]) for row in info["flights"]]  # type: ignore[attr-defined]
        self.rebooking.set_flights(flights)
        self.status_label.setText(f"seed {info['seed']}  |  {info['summary']}")

    def _status(self, text: str) -> None:
        """Show the engine's message, and remember when the day has finished.

        The status bar is overwritten by the next message, so the end of the
        day also goes to a permanent label; otherwise a few clicks later there
        is nothing on screen saying the clock has stopped for good.
        """
        self.statusBar().showMessage(text)
        if text.startswith("End of day"):
            self.day_over = True
            self.running = False
            self.play_action.setText("Play")
            self.play_action.setEnabled(False)
            when = theme.clock(self.snapshot.clock) if self.snapshot else ""
            self.day_label.setText(f"Day complete at {when}  |  Reset day to run another")
        elif text.startswith("Ready"):
            self.day_over = False
            self.play_action.setEnabled(True)
            self.day_label.setText("")

    def _call_done(self) -> None:
        """A slow call has answered: start the clock again if it was running. O(1).

        This waits for the worker to say the call is finished rather than for the
        next snapshot, because a minute sent before the pause can still be queued
        and would restart the clock before the call had even begun.
        """
        if self.resume_after_call:
            self.resume_after_call = False
            if not self.day_over:
                self.running = True
                self.play_action.setText("Pause")
                self.play_requested.emit()

    def _snapshot(self, snapshot: Snapshot) -> None:
        self.snapshot = snapshot
        self.clock.setText(f" {theme.clock(snapshot.clock)} ")
        self.view.show_snapshot(snapshot)
        if not self._render_timer.isActive():
            self._render_timer.start()
        self.worker.taken()  # drawn: the engine may send the next minute

    def _render(self) -> None:
        """Redraw the visible tab only, at most every TAB_REFRESH_MS, so 60x stays smooth."""
        snapshot = self.snapshot
        if snapshot is None:
            return
        current = self.tabs.currentWidget()
        if current is self.operations:
            self.operations.show_snapshot(snapshot, self.gates)
        elif current is self.delays:
            self.delays.show_snapshot(snapshot)
        elif current is self.rebooking:
            self.rebooking.show_snapshot(snapshot)
        elif current is self.terminal:
            self.terminal.show_snapshot(snapshot)
        elif current is self.slots:
            self.slots.show_snapshot(snapshot)
        elif current is self.inspector:
            self.inspector.show_snapshot(snapshot)

    def closeEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        self.pause_requested.emit()
        self.thread_.quit()
        self.thread_.wait(2000)


def main(argv: list[str] | None = None) -> int:
    """Open the dashboard."""
    parser = argparse.ArgumentParser(description="Airport Operations Manager dashboard")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--flights", type=int, default=200)
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    theme.apply(app)
    window = MainWindow(args.seed, args.flights)
    window.show()
    return app.exec()
