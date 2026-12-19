"""The theme owns every colour, and its text stays readable on its surfaces."""

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")  # skips if Qt or its system libraries are missing

from PySide6.QtGui import QColor

from aom.ui import theme

UI = Path(theme.__file__).parent
HEX = re.compile(r"#[0-9a-fA-F]{6}\b")


def _luminance(hex_code: str) -> float:
    """WCAG relative luminance of a colour."""

    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    colour = QColor(hex_code)
    return (
        0.2126 * channel(colour.red())
        + 0.7152 * channel(colour.green())
        + 0.0722 * channel(colour.blue())
    )


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two colours, 1 to 21."""
    light, dark = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_no_colour_is_hard_coded_outside_the_theme() -> None:
    offenders = [
        f"{path.relative_to(UI)}:{number}: {line.strip()}"
        for path in sorted(UI.rglob("*.py"))
        if path.name != "theme.py"
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if HEX.search(line)
    ]
    assert offenders == [], "colours belong in aom/ui/theme.py:\n" + "\n".join(offenders)


def test_every_theme_colour_is_valid() -> None:
    names = [n for n in dir(theme) if n.isupper()]
    assert names, "the theme defines no colours"
    for name in names:
        value = getattr(theme, name)
        codes = value.values() if isinstance(value, dict) else [value]
        for code in codes:
            if isinstance(code, str):
                assert QColor(code).isValid(), f"{name} = {code!r} is not a colour"


@pytest.mark.parametrize("surface", [theme.PANEL, theme.BACKGROUND, theme.STRIPE])
def test_text_is_readable_on_every_surface(surface: str) -> None:
    assert contrast(theme.INK, surface) >= 7.0  # primary text: AAA
    assert contrast(theme.MUTED, surface) >= 4.5  # secondary text: AA
    assert contrast(theme.ACCENT, surface) >= 4.5  # selected and link text: AA


def test_tree_node_labels_are_readable() -> None:
    """The light theme's pale nodes under light text was the bug this guards."""
    assert contrast(theme.INK, theme.NODE_FILL) >= 7.0


def test_status_colours_stand_out_from_the_panels() -> None:
    for status in (theme.GOOD, theme.WARN, theme.BAD, theme.ACCENT):
        assert contrast(status, theme.PANEL) >= 3.0


def test_legend_builds_rich_text_from_theme_colours() -> None:
    text = theme.legend([(theme.GOOD, "on time"), (theme.WARN, "delayed")])
    assert theme.GOOD in text and theme.WARN in text
    assert "on time" in text and "delayed" in text


def test_clock_formats_minutes() -> None:
    assert theme.clock(0) == "00:00"
    assert theme.clock(14 * 60 + 30) == "14:30"
    assert theme.clock(25 * 60) == "01:00 +1d", "a day that runs on must say so"
    assert theme.clock(23 * 60 + 59) == "23:59"
    assert theme.clock(48 * 60) == "00:00 +2d"
    assert theme.clock(-5) == "00:00"
