# -*- coding: utf-8 -*-
"""Panel with the log of the session"""
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QFontDatabase, QTextCharFormat
from PySide6.QtWidgets import QPlainTextEdit
import logging
from ._colors import get_color

_KINDS = {logging.WARNING: "warning", logging.ERROR: "error",
          logging.CRITICAL: "error"}


class _Sender(QObject):
    received = Signal(int, str)


class _Handler(logging.Handler):
    """Gives the messages to the panel, also from other threads"""
    def __init__(self):
        super().__init__()
        self.sender = _Sender()
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.sender.received.emit(record.levelno, self.format(record))
        except RuntimeError:  # The window is closed
            pass


class LogPanel(QPlainTextEdit):
    """What was run, with parameters, time used and errors

    The same is written to the log file, see File > Show log file.
    """
    def __init__(self, parent=None):
        super().__init__(parent, readOnly=True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setFont(QFontDatabase.systemFont(
            QFontDatabase.SystemFont.FixedFont))
        self.setMaximumBlockCount(5000)
        self._handler = _Handler()
        self._handler.sender.received.connect(self._add)
        self._logger = logging.getLogger("strid")
        self._logger.addHandler(self._handler)
        self._level = None
        if self._logger.level == logging.NOTSET:  # No log file
            self._level = self._logger.level
            self._logger.setLevel(logging.INFO)

    def _add(self, level, text):
        style = QTextCharFormat()
        if level in _KINDS:
            style.setForeground(QColor(get_color(_KINDS[level])))
        else:
            style.setForeground(self.palette().text())
        cursor = self.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(text, style)
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def stop(self):
        self._logger.removeHandler(self._handler)
        if self._level is not None:
            self._logger.setLevel(self._level)
