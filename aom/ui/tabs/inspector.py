"""Inspector tab: our data structures, live, for the viva (Scope 8).

* The departure-time AVL tree, drawn level by level, next to the height a
  plain BST reaches with the same keys inserted in time order.
* The flight-id hash table: load factor and how many buckets hold 0, 1, 2...
  entries.
* The event queue (our binary heap): how many events are waiting.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from aom.engine.snapshot import Snapshot
from aom.ui import theme
from aom.ui.widgets import BarChart, Kpi, module_part


class TreeView(QWidget):
    """Draws the top levels of a binary tree given as rows of keys (None for gaps)."""

    def __init__(self) -> None:
        super().__init__()
        self.levels: Sequence[Sequence[str | None]] = []
        self.setMinimumHeight(230)

    def set_levels(self, levels: Sequence[Sequence[str | None]]) -> None:
        self.levels = levels
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.colour(theme.PANEL))
        font = QFont()
        font.setPointSizeF(6.5)
        p.setFont(font)
        rows = len(self.levels)
        if not rows:
            p.end()
            return
        gap = (self.height() - 20) / rows
        places: list[list[QPointF | None]] = []
        for depth, level in enumerate(self.levels):
            width = self.width() / len(level)
            row: list[QPointF | None] = []
            for i, key in enumerate(level):
                row.append(None if key is None else QPointF(width * (i + 0.5), 14 + depth * gap))
            places.append(row)
        p.setPen(QPen(theme.colour(theme.TREE_LINE), 1))
        for depth in range(1, rows):
            for i, point in enumerate(places[depth]):
                parent = places[depth - 1][i // 2]
                if point is not None and parent is not None:
                    p.drawLine(parent, point)
        for depth, level in enumerate(self.levels):
            for i, key in enumerate(level):
                point = places[depth][i]
                if point is None or key is None:
                    continue
                w = min(84.0, self.width() / len(level) - 2)
                rect = QRectF(point.x() - w / 2, point.y() - 8, w, 16)
                p.setPen(QPen(theme.colour(theme.ACCENT), 0.8))
                p.setBrush(theme.colour(theme.NODE_FILL))
                p.drawRoundedRect(rect, 4, 4)
                p.setPen(theme.colour(theme.INK))
                text = key if w > 60 else key.split(" ")[0]
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class InspectorTab(QWidget):
    """AVL vs BST, hash chains and the event heap."""

    def __init__(self) -> None:
        super().__init__()
        self.tree = TreeView()
        self.chains = BarChart(
            "Buckets holding 0, 1, 2, ... flights (separate chaining)", theme.CHART_BUCKETS
        )
        self.kpis = {
            k: Kpi(c)
            for k, c in (
                ("avl", "AVL height"),
                ("bst", "BST height, same keys"),
                ("size", "departures indexed"),
                ("load", "hash load factor"),
                ("buckets", "hash buckets"),
                ("heap", "events waiting in our heap"),
            )
        }
        tiles = QHBoxLayout()
        for widget in self.kpis.values():
            tiles.addWidget(widget)
        self.rotations = QLabel("-")
        self.rotations.setObjectName("muted")
        tree = QGroupBox("Departure-time AVL tree (key: estimated time, flight), top five levels")
        tl = QVBoxLayout(tree)
        tl.addWidget(self.tree)
        tl.addWidget(self.rotations)
        hashes = QGroupBox("Flight-id hash table")
        QVBoxLayout(hashes).addWidget(self.chains)
        layout = QVBoxLayout(self)
        layout.addLayout(tiles)
        layout.addWidget(tree, 3)
        layout.addWidget(hashes, 1)

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Refresh from a new minute. O(2^levels + buckets)."""
        part = module_part(snapshot, "schedule")
        if not isinstance(part, Mapping):
            return
        data = part.get("inspector", {})
        if not isinstance(data, Mapping):
            return
        self.tree.set_levels(data.get("avl_levels", ()))
        self.kpis["avl"].set(data.get("avl_height"))
        self.kpis["bst"].set(data.get("bst_height"))
        self.kpis["size"].set(data.get("avl_size"))
        self.kpis["load"].set(data.get("hash_load"))
        self.kpis["buckets"].set(data.get("hash_buckets"))
        self.kpis["heap"].set(snapshot.metrics.get("queue", 0))
        chains: Sequence[int] = data.get("hash_chains", ())
        self.chains.set_data(chains, [str(i) for i in range(len(chains))])
        r = data.get("rotations", {})
        assert isinstance(r, Mapping)
        self.rotations.setText(
            f"Rotations so far: LL {r.get('LL')}, RR {r.get('RR')}, LR {r.get('LR')}, RL "
            f"{r.get('RL')}. "
            "Delays delete and re-insert keys, so the tree rebalances as the day goes on."
        )
