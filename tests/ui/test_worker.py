"""The engine waits for the window to draw a minute before it sends the next one."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from aom.ui.worker import EngineWorker


def test_clock_waits_until_the_window_has_drawn_the_minute() -> None:
    worker = EngineWorker(seed=5, flights=40)
    sent: list[int] = []
    worker.snapshot_ready.connect(lambda snapshot: sent.append(snapshot.clock))
    worker.build()
    worker.taken()
    worker.tick()
    worker.tick()  # the window has not drawn the last minute: nothing moves
    assert len(sent) == 2
    worker.taken()
    worker.tick()
    assert len(sent) == 3
    assert sent[2] == sent[1] + 1


def test_live_run_caps_the_gate_search_but_the_experiments_do_not() -> None:
    from aom.experiments.run import build_modules
    from aom.modules.gates.module import FULL_NODE_LIMIT, GateModule
    from aom.ui.worker import LIVE_NODE_LIMIT, live_modules

    live = [m for m in live_modules() if isinstance(m, GateModule)]
    batch = [m for m in build_modules() if isinstance(m, GateModule)]
    assert [m.full_node_limit for m in live] == [LIVE_NODE_LIMIT]
    assert [m.full_node_limit for m in batch] == [FULL_NODE_LIMIT]
    assert [m.name for m in live_modules()] == [m.name for m in build_modules()]
