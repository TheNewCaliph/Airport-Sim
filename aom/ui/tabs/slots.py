"""Slots tab: the storm window's slot board, both airlines' moves and alpha-beta (Scope 8.4).

Pick a game, then Step through it one move at a time. "Compare pruning"
re-searches the opening position with pruning, the transposition table and
move ordering switched off one by one: the value never changes, only the
number of nodes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.widgets import fill, module_part, table


class SlotBoard(QWidget):
    """The window as a timeline: one box per flight at the minute it may leave."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(110)
        self.game: Mapping[str, Any] | None = None
        self.shown: set[str] = set()

    def set_game(self, game: Mapping[str, Any] | None, shown: set[str]) -> None:
        self.game, self.shown = game, shown
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.colour(theme.PANEL))
        if not self.game:
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No slot shortage yet. Inject a storm at a busy hour.",
            )
            p.end()
            return
        start, end = (int(v) for v in self.game["window"])
        late = end + 40
        w = self.width() - 20

        def x(minute: float) -> float:
            return 10 + w * (minute - start) / (late - start)

        p.setPen(QPen(theme.colour(theme.LINE), 1))
        p.fillRect(
            QRectF(x(end), 0, x(late) - x(end), self.height()), theme.colour(theme.LATE_ZONE)
        )
        font = QFont()
        font.setPointSizeF(7)
        p.setFont(font)
        for minute in range(start, late + 1, 10):
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QPointF(x(minute) + 2, 12), theme.clock(minute))
        a_name, b_name = self.game.get("airline_a"), self.game.get("airline_b")
        rows: dict[int, int] = {}
        for flight, airline, minute in self.game.get("allocation", ()):
            row = rows.get(minute, 0)
            rows[minute] = row + 1
            colour = (
                theme.AIRLINE_A
                if airline == a_name
                else theme.AIRLINE_B
                if airline == b_name
                else theme.NEUTRAL
            )
            alpha = 230 if (flight in self.shown or airline not in (a_name, b_name)) else 60
            rect = QRectF(x(minute) - 26, 18 + row * 15, 52, 13)
            p.setBrush(theme.colour(colour, alpha))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(theme.colour(theme.ON_FILL))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(flight))
        p.end()


class SlotsTab(QWidget):
    """Games played so far, stepped move by move."""

    compare_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.games: Sequence[Mapping[str, Any]] = []
        self.step = 0
        self.picker = QComboBox()
        self.picker.activated.connect(self._picked)
        step = QPushButton("Step")
        step.clicked.connect(self._step)
        back = QPushButton("Back")
        back.clicked.connect(self._back)
        reset = QPushButton("Show all")
        reset.clicked.connect(self._all)
        compare = QPushButton("Compare pruning on the largest game")
        compare.clicked.connect(self.compare_requested)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Storm window:"))
        controls.addWidget(self.picker, 1)
        controls.addWidget(back)
        controls.addWidget(step)
        controls.addWidget(reset)
        controls.addWidget(compare)
        self.board = SlotBoard()
        self.turns = table(["#", "airline", "move", "slot", "value U(A)", "nodes", "depth"])
        self.comparison = table(["variant", "nodes", "value"])
        self.summary = QLabel("-")
        self.summary.setWordWrap(True)
        board = QGroupBox(
            "Slot board (blue: airline A, pink: airline B, grey: others keep "
            "first-come-first-served; red zone: pushed past the window)"
        )
        QVBoxLayout(board).addWidget(self.board)
        self.empty = QLabel("")
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.empty.setVisible(False)
        left = QGroupBox("Moves (alpha-beta with iterative deepening)")
        ll = QVBoxLayout(left)
        ll.addWidget(self.turns)
        ll.addWidget(self.empty)
        right = QGroupBox("Pruning, transposition table and move ordering")
        rl = QVBoxLayout(right)
        rl.addWidget(self.comparison)
        rl.addWidget(self.summary)
        body = QHBoxLayout()
        body.addWidget(left, 3)
        body.addWidget(right, 2)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(board)
        layout.addLayout(body, 1)

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Refresh from a new minute. O(games * moves)."""
        part = module_part(snapshot, "slots")
        if not isinstance(part, Mapping):
            return
        games = list(part.get("games", ()))
        labels = [
            f"{theme.clock(g['window'][0])}-{theme.clock(g['window'][1])}  {g['airline_a']} vs "
            f"{g['airline_b'] or '-'}" + ("" if g.get("turns") else "  (no contest)")
            for g in games
        ]
        if [self.picker.itemText(i) for i in range(self.picker.count())] != labels:
            self.games = games
            self.picker.clear()
            self.picker.addItems(labels)
            # Open on the most recent window that was actually played, so the
            # moves and the search are on screen rather than an empty table.
            played = [k for k, g in enumerate(games) if g.get("turns")]
            self.picker.setCurrentIndex(played[-1] if played else len(labels) - 1)
            self._all()
        comparison = part.get("comparison")
        if isinstance(comparison, Mapping):
            rows = [[k, v["nodes"], v["value"]] for k, v in comparison.items() if k != "depth"]
            fill(self.comparison, rows)
            self.summary.setText(
                f"All four searched depth {comparison['depth']} from the opening position and "
                "agree on "
                "the value: alpha-beta only skips branches that cannot change the answer."
            )

    def _game(self) -> Mapping[str, Any] | None:
        k = self.picker.currentIndex()
        return self.games[k] if 0 <= k < len(self.games) else None

    def _picked(self, _: int) -> None:
        self._all()

    def _turns(self) -> list[Mapping[str, Any]]:
        game = self._game()
        return list(game.get("turns", ())) if game else []

    def _render(self) -> None:
        game = self._game()
        turns = self._turns()[: self.step]
        shown = {str(t["move"]) for t in turns}
        self.board.set_game(game, shown)
        fill(
            self.turns,
            [
                [
                    i + 1,
                    t["player"],
                    t["move"],
                    "" if t["slot"] is None else theme.clock(int(t["slot"])),
                    t["value"],
                    t["nodes"],
                    t["depth"],
                ]
                for i, t in enumerate(turns)
            ],
        )
        self.empty.setVisible(bool(game) and not self._turns())
        self.turns.setVisible(not self.empty.isVisible())
        if game and not self._turns():
            self.empty.setText(
                f"No game was played for this window. {self._why(game)}\n\n"
                "The slot board above still shows who leaves when: everyone keeps "
                "first-come-first-served order.\n\n"
                "Pick a window marked otherwise, or inject a storm at a busy hour "
                "(08:00 or 20:00) to make two airlines contend for the same slots."
            )
        if game:
            self.summary.setText(
                f"Game value U(A) = {game.get('utility')}; nodes {game.get('nodes')}, cut-offs "
                f"{game.get('cutoffs')}, table hits {game.get('tt_hits')}. "
                "Delay cost with the game "
                f"{game.get('game_cost')} vs first-come-first-served {game.get('fcfs_cost')}."
                if self._turns()
                else "No search ran for this window, so there is nothing to compare."
            )

    @staticmethod
    def _why(game: Mapping[str, Any]) -> str:
        """Why a window produced no game. O(1)."""
        if not game.get("airline_b"):
            return "Only one airline wanted these slots, so there was nothing to play for."
        return (
            "Every slot in the window was already held by an airline that is not "
            "one of the two contenders, so no slot was left to fight over."
        )

    def _step(self) -> None:
        self.step = min(self.step + 1, len(self._turns()))
        self._render()

    def _back(self) -> None:
        self.step = max(self.step - 1, 0)
        self._render()

    def _all(self) -> None:
        self.step = len(self._turns())
        self._render()
