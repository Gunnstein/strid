# -*- coding: utf-8 -*-
"""The report as a PDF file, which is written by Qt"""
import os
import re
import sys
from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import (
    QAbstractTextDocumentLayout, QColor, QFont, QGuiApplication, QPageLayout,
    QPageSize, QPainter, QPalette, QPdfWriter, QTextBlockFormat, QTextCursor,
    QTextDocument, QTextFormat)

_application = None
_FOOTER = 28  # Height of the line with the number of the page
# The page has its own margins. The spacing of the lines is also used for a
# figure, and would give a gap below it.
_STYLE = """
body { margin: 0; padding: 0; line-height: 125%; }
table { font-size: 8pt; line-height: 100%; }
p.figure { line-height: 100%; }
"""


def make_document(text, width, height):
    """The HTML of a report as a QTextDocument with pages of this size"""
    def set_size(match):
        # A figure of 9 inches fills the width of the page
        scale = (width - 2.)/max(float(match.group(1)), 9.)
        return '<img width="{0}" height="{1}" '.format(
            *(int(scale*float(x)) for x in match.groups()))
    text = re.sub(r'<img data-inches="([0-9.]+) ([0-9.]+)" ', set_size, text)
    text = text.replace("</style>", _STYLE + "</style>", 1)
    document = QTextDocument()
    document.setDocumentMargin(0.)
    document.setDefaultFont(QFont("Segoe UI", 9))
    document.setHtml(text)
    document.setPageSize(QSizeF(width, height))
    _keep_headings(document)
    return document


def _keep_headings(document):
    """Move a heading at the bottom of a page to the page of its text"""
    height = document.pageSize().height()
    layout = document.documentLayout()

    def find_page(block):
        top = layout.blockBoundingRect(block).top()
        lines = block.layout()
        if lines.lineCount():
            # The first line can be on the page after the top of its block
            top += lines.lineAt(0).y()
        return int((top + 2.)//height)

    def is_heading(block):
        return block.blockFormat().headingLevel() > 0 or (
            block.text().endswith(":") and block.textList() is None)
    block = document.begin()
    while block.isValid():
        if is_heading(block):
            last = block
            while last.isValid() and is_heading(last):
                last = last.next()
            if last.isValid() and find_page(last) > find_page(block):
                cursor = QTextCursor(block)
                style = QTextBlockFormat()
                style.setPageBreakPolicy(
                    QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore)
                cursor.mergeBlockFormat(style)
            block = last
        else:
            block = block.next()


def _draw_table_ends(painter, document, page):
    """The line below the part of a table which continues on another page"""
    layout = document.documentLayout()
    painter.setPen(QColor("#cccccc"))
    for frame in document.rootFrame().childFrames():
        table = layout.frameBoundingRect(frame)
        if table.top() < page.bottom() < table.bottom() - 1.:
            # Qt keeps the margin of the table free on each page. The
            # rectangle starts at the text of the first cell, but the table
            # at the edge of the page.
            y = page.bottom() - frame.frameFormat().bottomMargin()
            painter.drawLine(QPointF(0., y), QPointF(table.width() - 1., y))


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
    width, height = writer.width(), writer.height() - _FOOTER
    document = make_document(text, width, height)
    count = document.pageCount()
    context = QAbstractTextDocumentLayout.PaintContext()
    palette = QPalette()
    # Black on white also when the window has a dark theme
    palette.setColor(QPalette.ColorRole.Text, QColor("black"))
    context.palette = palette
    painter = QPainter(writer)
    try:
        for number in range(count):
            if number:
                writer.newPage()
            page = QRectF(0., number*height, width, height)
            painter.save()
            painter.translate(0., -page.top())
            painter.setClipRect(page)
            context.clip = page
            document.documentLayout().draw(painter, context)
            _draw_table_ends(painter, document, page)
            painter.restore()
            painter.setFont(QFont("Segoe UI", 8))
            painter.setPen(QColor("#666666"))
            painter.drawText(
                QRectF(0., height, width, _FOOTER),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                "{0} / {1}".format(number + 1, count))
    finally:
        painter.end()
    return count
