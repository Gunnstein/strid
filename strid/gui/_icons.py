# -*- coding: utf-8 -*-
"""Icons of the buttons, in the style of the icon of the program

They are the files `icons/<name>.svg`, with thick round lines, filled dots for
what is measured and open dots for what is picked. The color of the text is used, and
the open nodes have the color of a button, such that they also fit a dark
theme.
"""
import os
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")
_SIZES = 16, 20, 24, 32, 48, 64


def list_icons():
    return sorted(os.path.splitext(x)[0] for x in os.listdir(_FOLDER)
                  if x.endswith(".svg"))


def get_icon(name, palette=None):
    """The icon with this name, in the colors of the palette"""
    palette = QPalette() if palette is None else palette
    with open(os.path.join(_FOLDER, name + ".svg"), encoding="utf-8") as fp:
        drawing = fp.read()
    icon = QIcon()
    for mode, group in ((QIcon.Mode.Normal, QPalette.ColorGroup.Active),
                        (QIcon.Mode.Disabled, QPalette.ColorGroup.Disabled)):
        text, button = (palette.color(group, x).name() for x in (
            QPalette.ColorRole.ButtonText, QPalette.ColorRole.Button))
        renderer = QSvgRenderer(drawing.replace("#ffffff", button).replace(
            "currentColor", text).encode())
        for size in _SIZES:
            pixmap = QPixmap(size, size)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            renderer.render(painter, QRectF(0, 0, size, size))
            painter.end()
            icon.addPixmap(pixmap, mode)
    return icon


def set_icon(button, name, tip):
    """Show the icon in place of the text of a button, with a tool tip

    The text is kept as the name for screen readers.
    """
    title = button.text().rstrip(".")
    button.setIcon(get_icon(name, button.palette()))
    button.setAccessibleName(title)
    button.setText("")
    button.setToolTip("<b>{0}</b><br>{1}".format(title, tip))
