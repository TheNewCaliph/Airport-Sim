"""Colours, fonts and small drawing helpers shared by every part of the dashboard."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

INK = "#1f2933"
MUTED = "#6b7785"
LINE = "#d9dee5"
PANEL = "#ffffff"
BACKGROUND = "#f4f6f8"
ACCENT = "#2563eb"
GOOD = "#16a34a"
WARN = "#d97706"
BAD = "#dc2626"
GRASS = "#dfe8d6"
TARMAC = "#b8bfc7"
RUNWAY = "#5b636c"
TERMINAL = "#e6eaf0"
WEATHER = {"clear": "#fde68a", "rain": "#93c5fd", "storm": "#475569"}
ALERT = {"watch": "#facc15", "warning": WARN, "critical": BAD}


def colour(hex_code: str, alpha: int = 255) -> QColor:
    """A QColor from ``#rrggbb`` with an optional alpha. O(1)."""
    c = QColor(hex_code)
    c.setAlpha(alpha)
    return c


def apply(app: QApplication) -> None:
    """A calm light theme on Qt's Fusion style. O(1)."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BACKGROUND))
    palette.setColor(QPalette.ColorRole.Base, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.Text, QColor(INK))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(INK))
    palette.setColor(QPalette.ColorRole.Button, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(INK))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    font = QFont(app.font())
    font.setPointSize(9)
    app.setFont(font)
    app.setStyleSheet(
        f"""
        QGroupBox {{ border: 1px solid {LINE}; border-radius: 6px; margin-top: 14px;
                     background: {PANEL}; padding: 6px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px;
                            color: {MUTED}; font-weight: bold; }}
        QTabWidget::pane {{ border: 1px solid {LINE}; background: {BACKGROUND}; }}
        QTabBar::tab {{ padding: 6px 14px; }}
        QTableWidget {{ gridline-color: {LINE}; }}
        QLabel#kpi {{ font-size: 15px; font-weight: bold; }}
        QLabel#muted {{ color: {MUTED}; }}
        """
    )


def clock(minute: int) -> str:
    """``HH:MM`` for a minute of the day. O(1)."""
    minute = max(0, minute)
    return f"{(minute // 60) % 24:02d}:{minute % 60:02d}"
