"""Small reusable widgets: KPI tiles, a bar chart and table helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aom.ui import theme


class Kpi(QFrame):
    """A number with a caption."""

    def __init__(self, caption: str) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(f"QFrame {{ background: {theme.PANEL}; border-radius: 6px; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        self.value = QLabel("-")
        self.value.setObjectName("kpi")
        label = QLabel(caption)
        label.setObjectName("muted")
        layout.addWidget(self.value)
        layout.addWidget(label)

    def set(self, value: object) -> None:
        """Show a new value. O(1)."""
        self.value.setText(str(value))


class BarChart(QWidget):
    """Vertical bars with labels; optionally a second series drawn as markers."""

    def __init__(self, title: str = "", colour: str = theme.ACCENT) -> None:
        super().__init__()
        self.title = title
        self.colour = colour
        self.values: list[float] = []
        self.labels: list[str] = []
        self.markers: list[float] | None = None
        self.highlight: int | None = None
        self.setMinimumHeight(120)

    def set_data(
        self,
        values: Sequence[float],
        labels: Sequence[str],
        markers: Sequence[float] | None = None,
        highlight: int | None = None,
    ) -> None:
        """Replace the data and redraw. O(n)."""
        self.values = [float(v) for v in values]
        self.labels = list(labels)
        self.markers = None if markers is None else [float(m) for m in markers]
        self.highlight = highlight
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802 (Qt's name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        top, bottom, left = 18, 18, 6
        p.setPen(theme.colour(theme.MUTED))
        font = QFont()
        font.setPointSizeF(7.5)
        p.setFont(font)
        p.drawText(QRectF(left, 0, w, top), Qt.AlignmentFlag.AlignLeft, self.title)
        if not self.values:
            p.end()
            return
        peak = max([*self.values, *(self.markers or []), 1.0])
        n = len(self.values)
        slot = (w - 2 * left) / n
        for i, value in enumerate(self.values):
            bar = (h - top - bottom) * value / peak
            x = left + i * slot
            colour = theme.BAD if i == self.highlight else self.colour
            p.fillRect(
                QRectF(x + 1, h - bottom - bar, max(1.0, slot - 2), bar), theme.colour(colour)
            )
            if self.markers is not None:
                m = (h - top - bottom) * self.markers[i] / peak
                p.setPen(QPen(theme.colour(theme.INK), 2))
                p.drawLine(int(x + 1), int(h - bottom - m), int(x + slot - 1), int(h - bottom - m))
            if n <= 32 or i % max(1, n // 24) == 0:
                p.setPen(theme.colour(theme.MUTED))
                p.drawText(
                    QRectF(x, h - bottom, slot, bottom),
                    Qt.AlignmentFlag.AlignCenter,
                    self.labels[i],
                )
        p.end()


def table(headers: Sequence[str], stretch_last: bool = True) -> QTableWidget:
    """A read-only, row-selecting table. O(1)."""
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(list(headers))
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.verticalHeader().setVisible(False)
    widget.setAlternatingRowColors(True)
    header = widget.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(stretch_last)
    return widget


def fill(widget: QTableWidget, rows: Sequence[Sequence[object]]) -> None:
    """Replace a table's rows, keeping the selected row if it still exists. O(cells)."""
    selected = widget.currentRow()
    widget.setUpdatesEnabled(False)
    widget.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if value is None:
                text = ""
            elif isinstance(value, float):
                text = f"{value:,.1f}" if abs(value) >= 10 else f"{value:.3g}"
            else:
                text = str(value)
            item = widget.item(r, c)
            if item is None:
                widget.setItem(r, c, QTableWidgetItem(text))
            elif item.text() != text:
                item.setText(text)
    if 0 <= selected < len(rows):
        widget.selectRow(selected)
    widget.setUpdatesEnabled(True)


def module_part(snapshot: object, name: str) -> Any:
    """One module's part of a snapshot, typed loosely for drawing code. O(1)."""
    modules = getattr(snapshot, "modules", {})
    value = modules.get(name, {})
    return value if isinstance(value, Mapping) else {}
