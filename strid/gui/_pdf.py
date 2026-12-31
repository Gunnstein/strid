# -*- coding: utf-8 -*-
"""The report as a PDF file, which is written by Qt"""
import os
import re
import sys
from PySide6.QtCore import QMarginsF, QSizeF
from PySide6.QtGui import (
    QFont, QGuiApplication, QPageLayout, QPageSize, QPdfWriter, QTextDocument)

_application = None


def save_pdf(text, path):
    """Write the HTML of a report to a PDF file with A4 pages

    Arguments
    ---------
    text : str
        See strid.gui._report.make_report
    path : str
    """
    global _application
    if QGuiApplication.instance() is None:  # In a script
        # A QApplication, such that the user interface can start afterwards
        from PySide6.QtWidgets import QApplication
        has_screen = not sys.platform.startswith("linux") or any(
            os.environ.get(x) for x in ("DISPLAY", "WAYLAND_DISPLAY"))
        _application = QApplication(
            ["strid"] if has_screen or os.environ.get("QT_QPA_PLATFORM")
            else ["strid", "-platform", "offscreen"])
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(18, 18, 18, 18),
                          QPageLayout.Unit.Millimeter)
    writer.setResolution(96)
    width = writer.width()

    def set_width(match):
        # A figure of 9 inches fills the width of the page, inside the
        # margins of the text
        return '<img width="{0}" '.format(
            int(.94*width*min(float(match.group(1))/9., 1.)))
    text = re.sub(r'<img data-inches="([0-9.]+)" ', set_width, text)
    document = QTextDocument()
    document.setDefaultFont(QFont("Segoe UI", 9))
    document.setHtml(text)
    document.setPageSize(QSizeF(width, writer.height()))
    document.print_(writer)
    return document.pageCount()
