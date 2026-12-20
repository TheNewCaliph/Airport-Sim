"""The engine on its own thread (Project Scope 5.5).

The simulation runs in a QThread. A timer fires once per simulated minute at
the chosen speed; each tick processes that minute's events and sends the
immutable Snapshot to the window through a Qt signal, so the window never
freezes while a module computes. The window never touches the simulation:
events go through the engine's command queue and other requests (switch an
algorithm, re-run an optimiser) through its call queue, both drained by this
thread.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from aom.engine.bus import Module
from aom.engine.simulator import SPEEDS, Simulator
from aom.experiments.run import build_modules
from aom.model.entities import Event
from aom.model.generator import DayConfig, generate_day
from aom.model.state import AirportState
from aom.modules.gates.module import GateModule

# A day the gate search can solve needs about one node per turn (under 200 at 300
# flights); one it cannot solve runs to the limit and falls back to first fit and
# holds anyway. The experiments keep the full 200,000; on screen that froze the
# dashboard for seconds at 300 flights, so the live run stops at 20,000.
LIVE_NODE_LIMIT = 20_000


def live_modules() -> list[Module]:
    """The experiments' modules, with the gate search capped for a live run. O(m)."""
    return [
        GateModule(full_node_limit=LIVE_NODE_LIMIT) if isinstance(m, GateModule) else m
        for m in build_modules()
    ]


class EngineWorker(QObject):
    """Owns the Simulator; lives on the worker thread."""

    snapshot_ready = Signal(object)
    status = Signal(str)
    loaded = Signal(object)  # a summary dict once the day is built
    call_done = Signal()  # a module call has finished (its snapshot, if any, is already sent)

    def __init__(self, seed: int, flights: int) -> None:
        super().__init__()
        self.seed = seed
        self.flights = flights
        self.sim: Simulator | None = None
        self.timer: QTimer | None = None
        self.running = False
        self.speed = SPEEDS[1]
        # True from sending a minute until the window says it has drawn it. The clock
        # waits meanwhile, so a slow PC runs the day slower instead of piling up minutes
        # the window has not drawn yet (which froze it for tens of seconds).
        self.awaiting = False

    @Slot()
    def start(self) -> None:
        """Build the day and its first minute (gate plan, staffing, models). O(load)."""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.build()

    def build(self) -> None:
        self.status.emit(f"Building day (seed {self.seed}, {self.flights} flights)...")
        self.awaiting = False
        state = generate_day(self.seed, DayConfig(n_flights=self.flights))
        self.sim = Simulator(state, live_modules(), seed=self.seed)
        snapshot = self.sim.step_minute()
        self.loaded.emit(
            {
                "seed": self.seed,
                "flights": [
                    (f.flight_id, f.local_time, f.is_arrival, f.airline)
                    for f in sorted(state.flights, key=lambda f: f.local_time)
                ],
                "gates": [g.gate_id for g in state.gates],
                "summary": state.summary(),
            }
        )
        if snapshot is not None:
            self.snapshot_ready.emit(snapshot)
        self.status.emit("Ready. Press Play.")

    @Slot()
    def tick(self) -> None:
        """Advance one simulated minute and publish it. O(events that minute)."""
        if self.sim is None or self.awaiting:
            return  # the window is still drawing the last minute; try on the next tick
        snapshot = self.sim.step_minute()
        if snapshot is None:
            self.pause()
            self.status.emit("End of day.")
            return
        self.awaiting = True
        self.snapshot_ready.emit(snapshot)

    def taken(self) -> None:
        """Called by the window once it has drawn a minute; the clock may move on. O(1).

        It only sets a flag, so the window may call it directly from its own thread.
        """
        self.awaiting = False

    @Slot()
    def play(self) -> None:
        """Start the clock. O(1)."""
        self.running = True
        if self.timer is not None:
            self.timer.start(int(1000 / self.speed))

    @Slot()
    def pause(self) -> None:
        """Stop the clock. O(1)."""
        self.running = False
        if self.timer is not None:
            self.timer.stop()

    @Slot(int)
    def set_speed(self, speed: int) -> None:
        """1, 10 or 60 simulated minutes per real second. O(1)."""
        self.speed = speed
        if self.sim is not None:
            self.sim.set_speed(speed)
        if self.running and self.timer is not None:
            self.timer.start(int(1000 / speed))

    @Slot(int, int)
    def reset(self, seed: int, flights: int) -> None:
        """Start a fresh day. O(load)."""
        self.pause()
        self.seed, self.flights = seed, flights
        self.build()

    @Slot(object)
    def command(self, event: Event) -> None:
        """Queue a user command; it becomes an ordinary event. O(1)."""
        if self.sim is not None:
            self.sim.commands.put(event)
            if not self.running:
                self.awaiting = False  # paused: apply the command now
                self.tick()

    @Slot(object)
    def call(self, function: Callable[[AirportState], None]) -> None:
        """Run ``function(state)`` between events, then publish the result. O(work)."""
        if self.sim is None:
            return
        self.sim.call(function)
        if not self.running:
            self.sim._take_commands()
            if self.sim.snapshot is not None:
                self.refresh()
        self.call_done.emit()

    def refresh(self) -> None:
        """Rebuild and re-send the current minute's snapshot without advancing. O(snapshot)."""
        assert self.sim is not None
        from aom.engine.snapshot import build_snapshot

        sim = self.sim
        parts = {m.name: m.snapshot(sim.state) for m in sim.bus.modules()}
        sim.snapshot = build_snapshot(sim.state, parts, sim.metrics, sim._links)
        self.snapshot_ready.emit(sim.snapshot)

    def module(self, name: str) -> object:
        """A module by name (engine thread only). O(m)."""
        assert self.sim is not None
        for module in self.sim.bus.modules():
            if module.name == name:
                return module
        raise KeyError(name)
