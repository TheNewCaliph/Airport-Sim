"""Colours, fonts and small drawing helpers shared by every part of the dashboard.

Every colour the dashboard paints is defined here and nowhere else (a test in
``tests/ui/test_theme.py`` enforces it), so the whole look changes in one file.
The theme is a dark operations-room palette: dim surfaces, bright figures, and
status colours kept for meaning (on time, delayed, cancelled), never decoration.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# --- surfaces and text ------------------------------------------------------
BACKGROUND = "#090d12"
PANEL = "#111720"
STRIPE = "#0d131b"  # alternate rows in tables and the gate chart
LINE = "#1e293b"  # hairlines and grid
INK = "#e8edf2"  # primary text
MUTED = "#8b97a5"  # secondary text
ON_FILL = "#ffffff"  # text drawn on a coloured bar
GLASS = "#0b111a"  # dark-glass tags and HUD pills on the airfield

# --- status -------------------------------------------------------------------
ACCENT = "#38bdf8"  # focus, selection, planned
GOOD = "#22c55e"  # on time, moved by repair
WARN = "#f59e0b"  # delayed, at risk
BAD = "#ef4444"  # cancelled, clash, the now line
AT_RISK = "#fb923c"  # edge of a turn M4 expects to run late
BAR_EDGE = "#0b4a6e"  # edge of an ordinary gate-chart bar

# --- airfield -----------------------------------------------------------------
# The ground is painted in daylight colours; at night a dark overlay (NIGHT)
# dims it and the lights layer comes up, so one set of colours serves all day.
APRON_EDGE = "#2b3645"  # also the scroll-bar hover and the palette's Light role
SKY = {  # top and horizon of the sky, by day and by night
    "day_top": "#2b4157",
    "day_low": "#6d8aa6",
    "night_top": "#03060c",
    "night_low": "#0f1a2b",
}
NIGHT = "#02050b"  # the overlay that turns day into night
DUSK = "#ff8f4d"  # warm light at sunrise and sunset
GRASS = "#35523a"
GRASS_DARK = "#294430"  # patches and mowing stripes
GRASS_LIGHT = "#426146"
TREE = "#1d3a26"
TREE_LIT = "#35643f"
TARMAC = "#464d57"  # taxiway asphalt
APRON = "#626a74"  # apron concrete
APRON_JOINT = "#525a64"  # joints between concrete slabs
RUNWAY = "#343a42"
SHOULDER = "#4a515b"  # runway shoulders
RUBBER = "#121518"  # tyre marks in the touchdown zones
MARKING = "#e9edf1"  # runway paint
TAXI_LINE = "#e3b23c"  # taxiway centrelines, lead-in lines, hold-short bars
TERMINAL = "#596370"  # terminal roof
RAIN = "#b9c8da"
ROOF_LIT = "#aab4be"  # where a curved roof faces the sun
ROOF_EDGE = "#7a8591"
HVAC = "#6b7581"  # boxes on the roof
WALL = "#2a333e"  # terminal walls
CURTAIN = "#1c2e42"  # the glass front of a terminal
GLASS_SHINE = "#5d7fa3"
WINDOW_LIT = "#f0c674"
TOWER = "#7d8794"
TOWER_SHADE = "#5b6470"
TOWER_GLASS = "#1f3a52"
BRIDGE = "#8a939e"  # jet bridges
BRIDGE_SHADE = "#5f6872"
FUSELAGE = "#eef2f6"  # lit side of an aircraft
FUSELAGE_SHADE = "#8a96a6"  # shaded side of an aircraft
WING = "#c3cbd4"  # wing and tailplane skin, a shade greyer than the body
COCKPIT = "#0f1a26"
ENGINE = "#aeb8c4"
INTAKE = "#1a1f26"
VEHICLE = "#dfe4ea"  # catering and fuel trucks
TUG = "#e0b028"  # tugs and baggage tractors
VEHICLE_SHADE = "#7b8794"
SIGN_RED = "#c8102e"  # mandatory sign at the holding point
SIGN_YELLOW = "#f2c230"
SIGN_BLACK = "#111111"
GEAR = "#3a424d"  # landing-gear legs
TYRE = "#15191f"
SMOKE = "#d7dde4"  # tyre smoke at touchdown
BLAST = "#9fb0c4"  # jet blast behind the engines on the take-off roll
# Airline colours for the tail, cowls and winglets. Whether a flight is late is
# the dot on its callsign tag, or behind its tail when it has none, so no livery
# here is green or amber: those belong to status alone.
AIRLINES = {
    "PK": "#0891b2",
    "EK": "#d71920",
    "QR": "#6d0b3b",
    "FZ": "#db2777",
    "G9": "#4338ca",
    "9P": "#6b2fb5",
    "PA": "#1d4ed8",
    "ER": "#0ea5e9",
}
SHADOW = "#000000"
LANDING_LIGHT = "#fff8e1"
EDGE_LIGHT = "#fff4d6"  # runway edge and approach lights
TAXI_EDGE = "#3b82f6"  # blue taxiway edge lights
NAV_RED = "#ff3b30"  # port navigation light and anti-collision beacon
NAV_GREEN = "#30d158"  # starboard navigation light
FLOOD = "#ffd9a0"  # apron floodlight pools
LIGHTNING = "#e8f0ff"
WEATHER = {"clear": "#c9a227", "rain": "#2f6fb5", "storm": "#5b6b82"}  # the Delays strip
WASH = {"clear": "#3a3520", "rain": "#16283d", "storm": "#04070b"}  # the airfield's sky

# --- the world around the airfield, and its light ------------------------------
NIGHT_AMBIENT = "#33416c"  # what moonlight leaves of a daylight colour
DUSK_AMBIENT = "#ffd0ac"  # and what a low sun does to it
DUSK_SHADE = "#2c1c3c"  # and the violet that fills its shadows
FLOOD_LIGHT = "#ffdfae"  # what the apron floodlights add
STREET = "#ffb257"  # street lamps
HEADLIGHT = "#fff3d0"
TAIL_LIGHT = "#ff3b2f"
NEON = "#7fd3ff"  # the light line along a terminal roof
WARM_ROOM = "#ffcf87"  # the inside of a lit building
HAZE = {"day": "#a9c0d2", "dusk": "#f0a070", "night": "#2a2f55", "storm": "#5a6672"}
CITY = ("#8d8f8c", "#a39c8f", "#7f8890", "#98897c", "#8a94a0", "#b0aa9c")  # building fronts
ROAD = "#41474f"
VERGE = "#4a6b45"
CARS = ("#d9dde2", "#9aa3ad", "#b23b3b", "#2f5d9b", "#2b2f35", "#c9b27a")
TANK = "#cfd4d8"
HANGAR = "#7d8a96"
SAND = "#7c7a5c"  # dry ground between the airfield and the town
VEST = "#ff8a1f"  # ground crew

# --- charts and tabs ----------------------------------------------------------
AXIS = "#7c8795"  # chart axis labels and the baseline
GRID = "#1d2733"  # chart gridlines
CHART_PLAN = "#3d6ea8"  # the staffing plan's bars, so the current hour can stand out
NODE_FILL = "#132235"  # Inspector tree nodes
TREE_LINE = "#334155"
LATE_ZONE = "#3a1518"  # Slots: past the end of the storm window
AIRLINE_A = ACCENT
AIRLINE_B = "#f472b6"
NEUTRAL = "#64748b"
CHART_COUNTERS = "#0ea5e9"
CHART_LANES = "#a78bfa"
CHART_BUCKETS = "#2dd4bf"
ALERT = {"watch": "#facc15", "warning": WARN, "critical": BAD}


def colour(hex_code: str, alpha: int = 255) -> QColor:
    """A QColor from ``#rrggbb`` with an optional alpha. O(1)."""
    c = QColor(hex_code)
    c.setAlpha(alpha)
    return c


def apply(app: QApplication) -> None:
    """The dark operations theme on Qt's Fusion style. O(1)."""
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BACKGROUND,
        QPalette.ColorRole.WindowText: INK,
        QPalette.ColorRole.Base: PANEL,
        QPalette.ColorRole.AlternateBase: STRIPE,
        QPalette.ColorRole.ToolTipBase: PANEL,
        QPalette.ColorRole.ToolTipText: INK,
        QPalette.ColorRole.PlaceholderText: MUTED,
        QPalette.ColorRole.Text: INK,
        QPalette.ColorRole.Button: PANEL,
        QPalette.ColorRole.ButtonText: INK,
        QPalette.ColorRole.BrightText: ON_FILL,
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: BACKGROUND,
        QPalette.ColorRole.Link: ACCENT,
        QPalette.ColorRole.Light: APRON_EDGE,
        QPalette.ColorRole.Midlight: LINE,
        QPalette.ColorRole.Mid: LINE,
        QPalette.ColorRole.Dark: BACKGROUND,
        QPalette.ColorRole.Shadow: SHADOW,
    }
    for role, hex_code in roles.items():
        palette.setColor(role, QColor(hex_code))
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.WindowText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, colour(MUTED, 140))
    app.setPalette(palette)
    font = QFont(app.font())
    font.setPointSize(9)
    app.setFont(font)
    app.setStyleSheet(
        f"""
        QMainWindow, QDialog {{ background: {BACKGROUND}; }}
        QToolBar {{ background: {PANEL}; border: 0; border-bottom: 1px solid {LINE};
                    spacing: 6px; padding: 4px 8px; }}
        QToolBar::separator {{ background: {LINE}; width: 1px; margin: 4px 6px; }}
        QToolBar QToolButton {{ color: {INK}; padding: 4px 12px; border: 1px solid {LINE};
                                border-radius: 5px; background: {BACKGROUND}; }}
        QToolBar QToolButton:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
        QToolBar QToolButton:pressed {{ background: {LINE}; }}
        QStatusBar {{ background: {PANEL}; color: {MUTED}; border-top: 1px solid {LINE}; }}
        QSplitter {{ background: {BACKGROUND}; }}
        QSplitter::handle {{ background: {LINE}; height: 3px; }}
        QTabWidget > QWidget {{ background: {BACKGROUND}; }}
        QTabWidget::pane {{ border: 0; border-top: 1px solid {LINE}; background: {BACKGROUND}; }}
        QTabBar::tab {{ background: {BACKGROUND}; color: {MUTED}; padding: 7px 16px;
                        border: 0; border-bottom: 2px solid transparent; }}
        QTabBar::tab:hover {{ color: {INK}; }}
        QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
        QGroupBox {{ border: 1px solid {LINE}; border-radius: 6px; margin-top: 14px;
                     background: {PANEL}; padding: 6px; color: {INK}; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px;
                            color: {MUTED}; font-weight: bold; }}
        QTableWidget, QListWidget {{ background: {PANEL}; alternate-background-color: {STRIPE};
                                     gridline-color: {LINE}; color: {INK}; border: 1px solid {LINE};
                                     selection-background-color: {LINE};
                                     selection-color: {ACCENT}; }}
        QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: 0;
                                border-bottom: 1px solid {LINE}; padding: 4px; }}
        QTableCornerButton::section {{ background: {PANEL}; border: 0; }}
        QPushButton {{ background: {BACKGROUND}; color: {INK}; border: 1px solid {LINE};
                       border-radius: 5px; padding: 5px 12px; }}
        QPushButton:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
        QPushButton:pressed {{ background: {LINE}; }}
        QComboBox, QSpinBox, QLineEdit {{ background: {BACKGROUND}; color: {INK};
                                          border: 1px solid {LINE}; border-radius: 4px;
                                          padding: 3px 6px; }}
        QComboBox:hover, QSpinBox:hover, QLineEdit:focus {{ border-color: {ACCENT}; }}
        QComboBox QAbstractItemView {{ background: {PANEL}; color: {INK}; border: 1px solid {LINE};
                                       selection-background-color: {LINE};
                                       selection-color: {ACCENT}; }}
        QMenu {{ background: {PANEL}; color: {INK}; border: 1px solid {LINE}; }}
        QMenu::item:selected {{ background: {LINE}; color: {ACCENT}; }}
        QScrollBar:vertical {{ background: {BACKGROUND}; width: 10px; margin: 0; }}
        QScrollBar:horizontal {{ background: {BACKGROUND}; height: 10px; margin: 0; }}
        QScrollBar::handle {{ background: {LINE}; border-radius: 4px; min-height: 24px;
                              min-width: 24px; }}
        QScrollBar::handle:hover {{ background: {APRON_EDGE}; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollArea {{ background: {BACKGROUND}; border: 0; }}
        QToolTip {{ background: {PANEL}; color: {INK}; border: 1px solid {LINE}; }}
        QLabel#kpi {{ font-size: 15px; font-weight: bold; color: {INK}; }}
        QLabel#muted {{ color: {MUTED}; }}
        """
    )


def clock(minute: int) -> str:
    """``HH:MM`` for a minute of the day, with ``+1d`` once it is past midnight. O(1).

    The day can run on past 24:00 while the last flights clear, and an hour
    that simply wrapped round to 01:13 reads as the start of the same day.
    """
    minute = max(0, minute)
    day, rest = divmod(minute, 1440)
    return f"{rest // 60:02d}:{rest % 60:02d}" + (f" +{day}d" if day else "")


def legend(items: list[tuple[str, str]]) -> str:
    """Rich text: a coloured square before each caption, from theme colours. O(n)."""
    return " &nbsp;".join(
        f"<span style='color:{hex_code}'>&#9632;</span> {caption}" for hex_code, caption in items
    )
