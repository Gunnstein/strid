# -*- coding: utf-8 -*-
"""Window with the text of a log"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog, QLabel, QPlainTextEdit, QVBoxLayout)

_MAX_SIZE = 2000000


def show_text_file(path, title, parent):
    """Show a text file, from the end, without blocking the other windows"""
    with open(path, "rb") as file:
        text = file.read()[-_MAX_SIZE:].decode("utf-8", errors="replace")
    dialog = QDialog(parent, windowTitle=title)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.resize(1000, 600)
    content = QPlainTextEdit(text, readOnly=True)
    content.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
    content.setFont(QFontDatabase.systemFont(
        QFontDatabase.SystemFont.FixedFont))
    label = QLabel(path)
    label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse)
    layout = QVBoxLayout(dialog)
    layout.addWidget(content)
    layout.addWidget(label)
    dialog.show()
    bar = content.verticalScrollBar()
    bar.setValue(bar.maximum())
    return dialog
