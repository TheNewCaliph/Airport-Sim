"""Small reusable widgets: KPI tiles, a bar chart and table helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aom.ui import theme

EMPTY = "\u2014"  # an em dash, for a cell that has no value by nature


class Kpi(QFrame):
    """A number with a caption.

    It refuses to be squeezed below the height its two lines need, so a short
    window scrolls the column rather than slicing the numbers in half.
    """

    def __init__(self, caption: str) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(f"QFrame {{ background: {theme.PANEL}; border-radius: 6px; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(1)
        self.value = QLabel("-")
        self.value.setObjectName("kpi")
        label = QLabel(caption)
        label.setObjectName("muted")
        label.setWordWrap(True)
        layout.addWidget(self.value)
        layout.addWidget(label)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.setMinimumHeight(self.value.sizeHint().height() + 2 * label.sizeHint().height() + 14)

    def set(self, value: object) -> None:
        """Show a new value. O(1)."""
        self.value.setText(str(value))


def nice_ceiling(value: float) -> float:
    """A round number at or just above ``value``, for the top of an axis. O(1).

    Bars are measured against this rather than against the largest value, so a
    set of equal values does not come out as a row of full-height blocks with
    nothing to read against.
    """
    if value <= 0:
        return 1.0
    step = 10.0 ** math.floor(math.log10(value))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        if value <= multiple * step:
            return multiple * step
    return 10.0 * step


class BarChart(QWidget):
    """Vertical bars against a labelled axis, optionally with markers and a key.

    Every chart in the dashboard is one of these, so they all carry an axis
    with its scale, gridlines behind the bars and a gap between them. Without
    those a chart shows shape but no magnitude, which is no use for reading a
    queue length or a bucket count off the screen.
    """

    def __init__(
        self, title: str = "", colour: str = theme.ACCENT, unit: str = "", key: str = ""
    ) -> None:
        super().__init__()
        self.title = title
        self.colour = colour
        self.unit = unit  # what the axis counts, e.g. "people waiting"
        self.key = key  # one line under the chart explaining the parts
        self.values: list[float] = []
        self.labels: list[str] = []
        self.markers: list[float] | None = None
        self.highlight: int | None = None
        self.setMinimumHeight(124)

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
        w, h = float(self.width()), float(self.height())
        font = QFont()
        font.setPointSizeF(7.5)
        p.setFont(font)
        # with few bars each carries its number, which needs room under the title
        top = 30.0 if 0 < len(self.values) <= 12 else 18.0
        bottom = 18.0 + (12.0 if self.key else 0.0)
        p.setPen(theme.colour(theme.MUTED))
        p.drawText(QRectF(4, 0, w, top), Qt.AlignmentFlag.AlignLeft, self.title)
        if self.key:
            p.drawText(QRectF(4, h - 12, w - 8, 12), Qt.AlignmentFlag.AlignLeft, self.key)
        if not self.values:
            p.setPen(theme.colour(theme.MUTED))
            p.drawText(QRectF(0, top, w, h - top - bottom), Qt.AlignmentFlag.AlignCenter, "no data")
            p.end()
            return
        peak = nice_ceiling(max([*self.values, *(self.markers or []), 0.0]))
        gutter = max(
            22.0, p.fontMetrics().horizontalAdvance(f"{peak:,.0f}") + 8.0
        )  # room for the axis numbers
        if self.unit:
            gutter += 12.0  # and for what they count, beside them
        floor = h - bottom
        plot = floor - top

        def at(value: float) -> float:
            return floor - plot * value / peak

        p.setPen(QPen(theme.colour(theme.GRID), 1))  # gridlines, behind everything
        ticks = [0.0, peak / 2, peak] if peak > 1 else [0.0, peak]
        for tick in ticks:
            p.drawLine(QPointF(gutter, at(tick)), QPointF(w - 4, at(tick)))
        p.setPen(theme.colour(theme.AXIS))
        for tick in ticks:
            text = f"{tick:,.0f}" if peak >= 4 else f"{tick:,.2g}"
            p.drawText(
                QRectF(0, at(tick) - 7, gutter - 5, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                text,
            )
        if self.unit:
            p.save()
            p.translate(9, (top + floor) / 2)
            p.rotate(-90)
            p.drawText(QRectF(-plot / 2, -9, plot, 12), Qt.AlignmentFlag.AlignCenter, self.unit)
            p.restore()
        n = len(self.values)
        slot = (w - gutter - 6) / n
        gap = min(6.0, max(1.0, slot * 0.18))
        label_every = 1 if n <= 32 else max(1, n // 24)
        for i, value in enumerate(self.values):
            x = gutter + i * slot
            colour = theme.ACCENT if i == self.highlight else self.colour
            p.fillRect(
                QRectF(x + gap / 2, at(value), max(1.0, slot - gap), floor - at(value)),
                theme.colour(colour),
            )
            if self.markers is not None:
                p.setPen(QPen(theme.colour(theme.INK), 2))
                mark = at(self.markers[i])
                p.drawLine(QPointF(x + gap / 2, mark), QPointF(x + slot - gap / 2, mark))
            if n <= 12 and slot > 22:  # few enough bars to print the number on each
                p.setPen(theme.colour(theme.INK))
                p.drawText(
                    QRectF(x, at(value) - 13, slot, 12),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{value:,.0f}" if value >= 1 or value == 0 else f"{value:.2g}",
                )
            if i % label_every == 0:
                p.setPen(theme.colour(theme.MUTED))
                p.drawText(
                    QRectF(x, floor + 2, slot, 14),
                    Qt.AlignmentFlag.AlignCenter,
                    self.labels[i] if i < len(self.labels) else "",
                )
        p.setPen(QPen(theme.colour(theme.AXIS), 1))
        p.drawLine(QPointF(gutter, floor), QPointF(w - 4, floor))
        p.end()


def scrolled(inner: QWidget) -> QScrollArea:
    """A tab body that scrolls when the window is too short for it. O(1).

    Panels have a height their text and axes genuinely need. Without this a
    short window squeezes them past it and Qt simply draws them on top of one
    another, which is how captions end up under charts.
    """
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(inner)
    return area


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
    # The last column is stretched, so a centred header would float away from
    # the cells it names: align the header the way the cells are aligned.
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return widget


def fill(widget: QTableWidget, rows: Sequence[Sequence[object]]) -> None:
    """Replace a table's rows, keeping the selected row if it still exists. O(cells)."""
    selected = widget.currentRow()
    widget.setUpdatesEnabled(False)
    widget.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if value is None:
                text = EMPTY  # no value by nature, not a value we failed to fill in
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
