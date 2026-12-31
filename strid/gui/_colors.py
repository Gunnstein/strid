# -*- coding: utf-8 -*-
"""Colors of the texts in the window, for a light and a dark theme"""
from PySide6.QtGui import QPalette

__all__ = ["is_dark", "get_color"]

# For a light and for a dark background
_COLORS = {"hint": ("#666666", "#a8a8a8"),
           "inactive": ("#888888", "#969696"),
           "warning": ("#a8520b", "#f0a35e"),
           "error": ("#c0392b", "#ff8a7a")}


def is_dark():
    """True if the theme of the program has light text on a dark background"""
    palette = QPalette()
    text, background = (palette.color(x).lightness() for x in (
        QPalette.ColorRole.WindowText, QPalette.ColorRole.Window))
    return text > background


def get_color(kind):
    """Color of a kind of text: hint, inactive, warning or error"""
    return _COLORS[kind][is_dark()]
