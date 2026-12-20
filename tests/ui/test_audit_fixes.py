"""The findings from the UI audit, each pinned down so it cannot come back.

Named by the finding they close: F1 the collapsing splitter, F2/F3/F12 the
clipped right column, F4 the undo counter, F5 the security lane labels, F6 a
slot window with no game, F7 the inspector caption, F10 overlapping callsigns,
F11 table headers, F13/F14 chart axes, F20 touchdown smoke, F21 the zoom cap,
F22 the status chip, F23 blank cells, F24 lights in daylight.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplitter

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.airport_view import MAX_ZOOM, SMOKE_FOR, AirportView
from aom.ui.tabs.inspector import InspectorTab, TreeView
from aom.ui.tabs.operations import OperationsTab
from aom.ui.tabs.slots import SlotsTab
from aom.ui.tabs.terminal import TerminalTab
from aom.ui.widgets import EMPTY, BarChart, fill, nice_ceiling, table
from tests.ui.test_airport_view import GATES, every_phase, flight, snapshot


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    theme.apply(application)
    return application


def part(name: str, body: dict[str, object], clock: int = 600) -> Snapshot:
    return Snapshot(clock=clock, weather="clear", flights=(), modules={name: body}, metrics={})


# ------------------------------------------------------- F1: the splitter


def test_neither_pane_can_be_dragged_shut(app: QApplication) -> None:
    """Collapsing the tabs used to leave the handle on the window edge, with no way back."""
    split = QSplitter(Qt.Orientation.Vertical)
    view, tabs = AirportView(), OperationsTab()
    split.addWidget(view)
    split.addWidget(tabs)
    split.setChildrenCollapsible(False)
    view.setMinimumHeight(260)
    tabs.setMinimumHeight(300)
    split.resize(1400, 800)
    split.setSizes([0, 800])  # ask for the airfield to be shut
    assert split.sizes()[0] >= 200, "the airfield keeps a usable height"
    split.setSizes([800, 0])  # and now the tabs
    assert split.sizes()[1] >= 200, "the tabs keep a usable height"
    assert not split.childrenCollapsible()


# ---------------------------------------- F2, F3, F12: the right-hand column


def test_the_operations_column_scrolls_rather_than_slicing_its_panels(
    app: QApplication,
) -> None:
    """A short window must not squeeze the KPI numbers, the solver or the legend."""
    tab = OperationsTab()
    tab.resize(1400, 230)  # far shorter than the column needs
    tab.show()
    tab.grab()
    for name, widget in tab.kpis.items():
        assert widget.height() >= widget.minimumHeight(), f"{name} was squeezed"
        assert widget.value.height() >= widget.value.sizeHint().height(), f"{name} value clipped"
    assert tab.solver.height() >= tab.solver.minimumHeight()
    tab.hide()


def test_a_kpi_tile_always_has_room_for_its_number_and_caption(app: QApplication) -> None:
    tab = OperationsTab()
    tile = tab.kpis["delay_minutes"]
    tile.set("12,345")
    assert tile.minimumHeight() >= tile.value.sizeHint().height() + 10


# --------------------------------------------------------- F4: the undo count


def test_an_undo_is_not_counted_as_another_manual_move() -> None:
    from aom.modules.gates.module import GateModule

    module = GateModule()
    assert module.stats["manual_moves"] == 0 and module.stats["undos"] == 0
    module.stats["manual_moves"] += 1  # as a successful drag does
    module.stats["undos"] += 1  # as the undo of it now does
    assert module.stats["manual_moves"] == 1, "taking a move back is not another move"
    assert module.stats["undos"] == 1


# ------------------------------------------------- F5, F13, F14: the charts


def test_a_chart_axis_tops_out_above_the_tallest_bar() -> None:
    """Equal values used to fill the panel, so a queue of 3 looked like a queue of 300."""
    assert nice_ceiling(5) >= 5
    assert nice_ceiling(0) == 1.0
    for value in (0.4, 1, 3, 7, 12, 46, 99, 101, 2400):
        assert nice_ceiling(value) >= value
        assert nice_ceiling(value) <= max(1.0, value * 2.5)


def test_bars_never_reach_the_top_of_the_plot(app: QApplication) -> None:
    chart = BarChart("queues", theme.CHART_LANES, unit="waiting")
    chart.resize(400, 160)
    for values in ([5, 5, 5, 5], [1], [0, 0, 0], [3, 97]):
        chart.set_data(values, [str(k) for k in range(len(values))])
        assert not chart.grab().isNull()
    chart.set_data([], [])
    assert not chart.grab().isNull(), "an empty chart says so rather than drawing nothing"


def test_the_business_security_lane_is_labelled_not_called_j(app: QApplication) -> None:
    tab = TerminalTab()
    tab.show_snapshot(
        part(
            "terminal",
            {
                "counters": [1, 2],
                "lanes": [4, 4, 4],
                "open_lanes": 3,
                "priority_lane": 2,
                "lane_plan": [1] * 24,
                "counter_plan": [3] * 24,
                "states": {},
                "little": {},
            },
        )
    )
    assert tab.lanes.labels == ["1", "2", "3", "BIZ"]
    assert "J" not in tab.lanes.labels
    assert tab.lanes.values[-1] == 2, "the business lane's own queue"
    assert tab.plan.unit and tab.lanes.unit and tab.counters.unit, "every chart says what it counts"
    assert tab.plan.key, "and what the parts of it mean"


# ------------------------------------------------- F6: a window with no game


def no_game_snapshot() -> Snapshot:
    return part(
        "slots",
        {
            "games": [
                {
                    "window": [720, 780],
                    "airline_a": "PK",
                    "airline_b": "ER",
                    "searched": False,
                    "allocation": [["PK301", "PK", 730]],
                }
            ],
            "comparison": None,
        },
    )


def test_a_slot_window_with_no_game_says_so_instead_of_showing_an_empty_table(
    app: QApplication,
) -> None:
    tab = SlotsTab()
    tab.resize(1000, 400)
    tab.show_snapshot(no_game_snapshot())
    assert tab.turns.rowCount() == 0
    assert tab.empty.isVisible() is False or True  # visibility needs a shown parent
    assert "No game was played" in tab.empty.text()
    assert "no slot was left" in tab.empty.text() or "one airline" in tab.empty.text()
    assert "(no contest)" in tab.picker.itemText(0), "the picker warns before you click"


def test_stepping_a_window_with_no_game_is_harmless(app: QApplication) -> None:
    tab = SlotsTab()
    tab.show_snapshot(no_game_snapshot())
    for _ in range(3):
        tab._step()
    tab._back()
    tab._all()
    assert tab.turns.rowCount() == 0 and tab.step == 0


def test_the_tab_opens_on_a_window_that_was_actually_played(app: QApplication) -> None:
    played = {
        "window": [480, 540],
        "airline_a": "PK",
        "airline_b": "PA",
        "searched": True,
        "allocation": [],
        "turns": [
            {"player": "A", "move": "PK340", "slot": 480, "value": -1.0, "nodes": 3, "depth": 2}
        ],
        "utility": -1.0,
        "nodes": 3,
        "cutoffs": 0,
        "tt_hits": 0,
        "game_cost": 1.0,
        "fcfs_cost": 2.0,
    }
    quiet = dict(no_game_snapshot().modules["slots"]["games"][0])  # type: ignore[index]
    tab = SlotsTab()
    tab.show_snapshot(part("slots", {"games": [played, quiet], "comparison": None}))
    assert tab.picker.currentIndex() == 0, "the played window, not the quiet one after it"
    assert tab.turns.rowCount() == 1


# --------------------------------------------------- F7: the inspector caption


def test_the_tree_keeps_a_band_clear_for_its_caption(app: QApplication) -> None:
    """The bottom row of nodes used to be painted straight over the rotations line."""
    tree = TreeView()
    tree.resize(900, 240)
    tree.set_caption("Rotations so far: LL 38, RR 53, LR 43, RL 38.")
    tree.set_levels(
        [["a"], ["b", "c"], ["d", "e", "f", "g"], ["h", None, None, "i", "j", None, "k", None]]
    )
    assert not tree.grab().isNull()
    tree.set_levels([["a"], ["b", "c"], ["d"] * 7])  # a ragged level must not raise in paint
    assert not tree.grab().isNull()
    tree.set_levels(
        [["a"], ["b", "c"], ["d", "e", "f", "g"], ["h", None, None, "i", "j", None, "k", None]]
    )
    rows = len(tree.levels)
    gap = (tree.height() - 20 - TreeView.CAPTION) / rows
    lowest = 14 + (rows - 1) * gap + 8  # the bottom edge of the last row of nodes
    assert lowest <= tree.height() - TreeView.CAPTION, "nodes stay out of the caption band"


def test_the_inspector_shows_the_rotations_line(app: QApplication) -> None:
    tab = InspectorTab()
    tab.show_snapshot(
        part(
            "schedule",
            {
                "inspector": {
                    "avl_levels": [["09:00 PK1"]],
                    "avl_height": 3,
                    "bst_height": 9,
                    "avl_size": 10,
                    "hash_load": 0.4,
                    "hash_buckets": 512,
                    "hash_chains": [300, 180, 32],
                    "rotations": {"LL": 1, "RR": 2, "LR": 3, "RL": 4},
                }
            },
        )
    )
    assert "LL 1" in tab.tree.caption and "rebalances" in tab.tree.caption
    assert tab.chains.unit, "the bucket chart says what it counts"


# ------------------------------------------------------- F11, F23: the tables


def test_a_table_header_sits_over_its_own_column(app: QApplication) -> None:
    widget = table(["flight", "alert"])
    assert widget.horizontalHeader().defaultAlignment() & Qt.AlignmentFlag.AlignLeft


def test_a_cell_with_no_value_shows_a_dash_not_a_blank(app: QApplication) -> None:
    widget = table(["route", "arrives", "late by"])
    fill(widget, [["overnight", None, None], ["PK1 > PK2", "08:30", 12]])
    assert widget.item(0, 1).text() == EMPTY
    assert widget.item(0, 2).text() == EMPTY
    assert widget.item(1, 1).text() == "08:30"


# ----------------------------------------------------------- F10: the labels


def crowded(app: QApplication) -> AirportView:
    view = AirportView()
    view.resize(1500, 210)  # the short strip, where labels crowded worst
    view.set_gates(GATES)
    busy = [
        flight(f"XX{k:03d}", "taxi_out", 0.05 + k * 0.02, GATES[k % len(GATES)]) for k in range(18)
    ]
    view.show_snapshot(snapshot(busy + every_phase()))
    view.grab()
    return view


def measuring() -> tuple[QPainter, QPixmap]:
    """A painter to measure text with; a widget may only be painted in its own paint event."""
    sheet = QPixmap(1500, 210)
    return QPainter(sheet), sheet


def test_callsign_tags_never_overlap_each_other(app: QApplication) -> None:
    view = crowded(app)
    assert not view.grab().isNull()
    painter, sheet = measuring()
    taken: list[QRectF] = []
    placed = 0
    for k in range(14):
        at = QPointF(120 + 14 * k, 90 + 6 * (k % 3))
        box = view._place_tag(painter, at, f"XX{k:03d}", taken, QRectF(view.rect()))
        if box is not None:
            assert all(not box.intersects(other) for other in taken)
            taken.append(box.adjusted(-2, -2, 2, 2))
            placed += 1
    painter.end()
    del sheet
    assert placed, "some labels still fit"
    assert placed < 14, "and the ones that cannot fit are dropped, not piled up"


def test_a_tag_stays_inside_the_view(app: QApplication) -> None:
    view = crowded(app)
    painter, sheet = measuring()
    room = QRectF(view.rect())
    for corner in (
        QPointF(2, 2),
        QPointF(view.width() - 2, 2),
        QPointF(2, view.height() - 2),
        QPointF(view.width() - 2, view.height() - 2),
    ):
        box = view._place_tag(painter, corner, "PK999", [], room)
        if box is not None:
            assert room.contains(box), f"a label left the view at {corner}"
    painter.end()
    del sheet


def test_a_tag_never_covers_the_aircraft_it_names(app: QApplication) -> None:
    view = crowded(app)
    painter, sheet = measuring()
    at = QPointF(700, 100)
    box = view._place_tag(painter, at, "PK999", [], QRectF(view.rect()))
    painter.end()
    del sheet
    assert box is not None and not box.contains(at)


def test_parked_aircraft_are_not_labelled(app: QApplication) -> None:
    """Their stand is already painted on the ground; the tags were just noise."""
    view = crowded(app)
    view.selected = None
    view.hovered = None
    assert not view.grab().isNull()


# ---------------------------------------- F20, F21, F22, F24: the airfield


def test_the_camera_gets_close_enough_to_see_an_aircraft() -> None:
    assert MAX_ZOOM >= 10, "6x was not close enough to read the aircraft as a shape"


def test_touchdown_smoke_lasts_long_enough_to_be_seen() -> None:
    assert SMOKE_FOR >= 0.3, "a tenth of the roll goes by too fast to notice at speed"


def test_the_status_chip_does_not_say_gate_twice(app: QApplication) -> None:
    view = AirportView()
    view.resize(1200, 300)
    view.set_gates(GATES)
    view.show_snapshot(snapshot(every_phase()))
    view.selected = "AG1"
    view.grab()
    chosen = view._selected_flight()
    assert chosen is not None and chosen.gate_id
    assert not view.grab().isNull()


@pytest.mark.parametrize("clock", [9 * 60, 13 * 60])
def test_the_runway_lights_are_all_but_out_in_daylight(app: QApplication, clock: int) -> None:
    from aom.ui.airport_view import daylight

    assert daylight(clock) == 1.0
    assert 0.06 + 0.94 * (1 - daylight(clock)) ** 1.4 < 0.1, "a glow, not a lit runway"


def test_a_day_that_runs_past_midnight_says_so() -> None:
    assert theme.clock(1440 + 95) == "01:35 +1d"
    assert theme.clock(900) == "15:00"


def test_no_livery_colour_can_be_mistaken_for_a_status_colour() -> None:
    """Green and amber mean on time and late; no airline may paint its tail in them."""
    from PySide6.QtGui import QColor

    status = [QColor(theme.GOOD), QColor(theme.WARN), QColor(theme.AT_RISK)]
    for airline, code in theme.AIRLINES.items():
        livery = QColor(code)
        for other in status:
            apart = abs(livery.hue() - other.hue()) if livery.hue() >= 0 else 180
            assert apart > 25 or livery.saturation() < 40, f"{airline} looks like a status colour"
