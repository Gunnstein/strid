# -*- coding: utf-8 -*-
"""Common parts of the panels: controls above a figure drawn by Matplotlib"""
import numpy as np
from matplotlib.patches import Rectangle
from PySide6.QtCore import QPoint, QRect, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox, QLayout, QStyledItemDelegate, QTableWidget, QToolButton,
    QVBoxLayout, QWidget)
from ._figures import GRID, INK
from ._files import save_file
from ._icons import get_icon
from ._tables import TABLE_FILTERS, write_table

FIGURE_FILTERS = ("PNG image (*.png);;SVG drawing (*.svg);;"
                  "PDF document (*.pdf)")


def set_items(box, names, selected=None):
    """Replace the content of a QComboBox, and keep the choice if possible"""
    names = list(names)
    current = box.currentText() if selected is None else selected
    box.blockSignals(True)
    if [box.itemText(i) for i in range(box.count())] != names:
        box.clear()
        box.addItems(names)
    if current in names:
        box.setCurrentIndex(names.index(current))
    box.blockSignals(False)


def make_button(text, tip, function, icon=None):
    """A flat button with a tooltip, and an icon in place of the text"""
    button = QToolButton()
    button.setText(text)
    button.setAutoRaise(True)
    button.setToolTip("<b>{0}</b><br>{1}".format(text.rstrip("."), tip))
    if icon is not None:
        button.setIcon(get_icon(icon, button.palette()))
        button.setAccessibleName(text)
    button.clicked.connect(lambda: function())
    return button


class _Delegate(QStyledItemDelegate):
    """Cells which ask for the room their texts are drawn with"""
    def sizeHint(self, option, index):
        # Some styles (Windows 11) draw the text with wider margins than
        # they ask for, and the end of the text is then replaced by dots
        size = super().sizeHint(option, index)
        return QSize(size.width() + 12, size.height())


class Table(QTableWidget):
    """A table where the columns are wide enough for their texts"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The names of channels are often only different at the end
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setWordWrap(False)
        self.setItemDelegate(_Delegate(self))


class FlowLayout(QLayout):
    """Row of widgets which continues on a new line when it is full"""
    def __init__(self, spacing=6):
        super().__init__()
        self._items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)

    def addStretch(self, stretch=1):
        """Nothing, the widgets are not spread out"""

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(
            self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _place(self, rect, move):
        """Place the widgets, returns the height which is used"""
        rows, x = [[]], rect.x()
        for item in self._items:
            widget = item.widget()
            if widget is not None and not widget.isVisibleTo(
                    self.parentWidget()):
                continue
            width = item.sizeHint().width()
            if rows[-1] and x + width > rect.right() + 1:
                rows.append([])
                x = rect.x()
            rows[-1].append((item, x))
            x += width + self.spacing()
        y = rect.y()
        for row in rows:
            height = max([item.sizeHint().height() for item, _ in row],
                         default=0)
            for item, x in row:
                size = item.sizeHint()
                if move:  # In the middle of the line
                    item.setGeometry(QRect(QPoint(
                        x, y + (height - size.height())//2), size))
            y += height + self.spacing()
        return y - self.spacing() - rect.y()


class Panel(QWidget):
    """A row of controls above the content

    Signals
    -------
    command_requested(str)
        Python code to run in the console
    failed(str)
        A message for the status bar
    """
    command_requested = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_in_front = self._stale = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)
        self.controls = FlowLayout()
        layout.addLayout(self.controls)

    @property
    def is_shown(self):
        """False if the panel is closed, or behind the tab of another panel

        The method `isVisible` is also true for a panel behind a tab.
        """
        return self.isVisible() and self._is_in_front

    def set_in_front(self, value):
        """Set by the window when the tab of the panel is chosen or left"""
        self._is_in_front = value
        if self.is_shown and self._stale:
            self.redraw()

    def showEvent(self, event):
        super().showEvent(event)
        if self.is_shown and self._stale:
            self.redraw()

    def redraw(self):
        self._stale = False

    def add_control(self, widget, tip=None):
        if tip is not None:
            widget.setToolTip(tip)
        self.controls.addWidget(widget)
        return widget

    def add_choice(self, names, tip, function):
        """Add a list to choose from, `function` is called with the text"""
        box = QComboBox()
        box.addItems(names)
        box.setToolTip(tip)
        # Room for the names, which change with the project
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        box.setMaximumWidth(220)
        box.currentTextChanged.connect(lambda text: function(text))
        self.controls.addWidget(box)
        return box


class FigurePanel(Panel):
    """Panel with a figure, which is zoomed and read with the mouse

    * Scroll to zoom along the frequency or time axis, at the mouse.
    * Drag with the left button to zoom in on a part.
    * Drag with the right button to move.
    * Double click to see everything.
    * Hold the mouse over a curve or point to read its values.

    The subclasses implement `draw`, which draws on `self.figure` and returns
    a `strid.gui._figures.Plot`.
    """
    def __init__(self, parent=None):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        super().__init__(parent)
        self.plot = None
        self.limits = None  # Of the x-axis, None to show everything
        self._background = self._tip = self._span = None
        self._mark = None  # A further artist which a subclass draws on top
        self._press = self._pan = None
        self.figure = Figure(layout="constrained", facecolor="white",
                             dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(240, 140)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.layout().addWidget(self.canvas, 1)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("figure_leave_event", self._on_leave)
        self.canvas.mpl_connect("resize_event", self._on_resize)
        # Draw again in full detail a moment after the last zoom
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.redraw)

    def _on_resize(self, event):
        # The legends and labels are placed for the size of the figure
        if self.plot is not None and self.is_shown:
            self._timer.start()

    def add_figure_buttons(self):
        """Buttons to the right, to see everything and to save the figure"""
        self.controls.addStretch(1)
        self.controls.addWidget(make_button(
            "Fit", "Show everything. A double click in the figure does the "
            "same.", self.show_all, "fit"))
        self.controls.addWidget(make_button(
            "Save figure...", "Save the figure as a PNG, SVG or PDF file.",
            self.save_figure, "save"))
        self.controls.addWidget(make_button(
            "Values", "Save the numbers of the figure as a CSV or Excel file.",
            self.save_values))
        self.controls.addWidget(make_button(
            "Copy", "Copy the figure to the clipboard.", self.copy_figure))

    def draw(self):
        raise NotImplementedError

    def redraw(self):
        """Draw the figure again, when the panel is shown"""
        if not self.is_shown:
            self._stale = True
            return
        self._stale = False
        self._timer.stop()
        self._tip = self._span = self._background = None
        try:
            self.plot = self.draw()
        except Exception as error:  # E.g. a step which does not fit the data
            from ._figures import draw_message
            self.plot = draw_message(self.figure, str(error))
            self.failed.emit(str(error))
        axes = self.plot.axes
        if axes is not None:
            self._tip = axes.annotate(
                "", (0, 0), (8, 8), textcoords="offset points", fontsize=8,
                color=INK, animated=True, visible=False,
                annotation_clip=False, zorder=10,
                bbox=dict(boxstyle="round", fc="white", ec=GRID))
            self._span = axes.add_patch(Rectangle(
                (0, 0), 0, 1, transform=axes.get_xaxis_transform(),
                color=INK, alpha=.12, lw=0, animated=True, visible=False))
        self.canvas.draw_idle()

    def save_figure(self, path=None):
        """Save the figure, a dialog asks for the file if it is not given"""
        if path is None:
            save_file(self, "Save figure", FIGURE_FILTERS,
                      lambda path: self.figure.savefig(path, dpi=200))
        else:
            self.figure.savefig(path, dpi=200)

    def find_values(self):
        """The numbers of the figure, as headers and rows of a table

        Returns None if the figure has no numbers.
        """
        plot = self.plot
        if plot is None:
            return None
        if plot.table is not None:
            return plot.table
        # The last item of a curve is its values, as they were before a
        # shift in the figure
        curves = [(str(curve[0]), np.asarray(curve[1]),
                   np.asarray(curve[-1])) for curve in plot.curves]
        if not curves:
            return None
        first = curves[0][1]
        name = plot.axes.get_xlabel() or "x"
        if all(x.shape == first.shape and np.array_equal(x, first)
               for _, x, _ in curves):
            return ([name] + [label for label, _, _ in curves],
                    list(zip(first, *(y for _, _, y in curves))))
        # The curves have their own points
        return (["Curve", name, "Value"],
                [(label, a, b) for label, x, y in curves
                 for a, b in zip(x, y)])

    def save_values(self, path=None):
        """Save the numbers of the figure as CSV or Excel"""
        values = self.find_values()
        if values is None:
            self.failed.emit("The figure has no numbers to save")
        elif path is None:
            save_file(self, "Save values", TABLE_FILTERS,
                      lambda path: write_table(path, *values))
        else:
            write_table(path, *values)

    def copy_figure(self):
        QGuiApplication.clipboard().setPixmap(self.canvas.grab())

    # The tip and the span are drawn on a copy of the rest, which is fast

    def _on_draw(self, event):
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        self._draw_overlays()

    def _draw_overlays(self):
        for artist in (self._span, self._mark, self._tip):
            if artist is not None and artist.get_visible():
                artist.axes.draw_artist(artist)

    def _update_overlays(self):
        if self._background is not None:
            self.canvas.restore_region(self._background)
            self._draw_overlays()
            self.canvas.blit(self.figure.bbox)

    def _find_position(self, event):
        """The mouse in the coordinates of the axes, None outside of them"""
        axes = None if self.plot is None else self.plot.axes
        if axes is None or event.x is None or not axes.bbox.contains(
                event.x, event.y):
            return None
        return axes.transData.inverted().transform((event.x, event.y))

    def describe(self, event, position):
        """Text and point for the tip at the mouse, or None"""
        if self.plot.describe is None:
            return None
        return self.plot.describe(*position)

    def _show_tip(self, event, position):
        if self._tip is None:
            return
        visible = self._tip.get_visible()
        found = None if position is None else self.describe(event, position)
        self._set_tip(found)
        if visible or found is not None:
            self._update_overlays()

    def _set_tip(self, found):
        """Place the tip at (text, point), or hide it with None"""
        self._tip.set_visible(found is not None)
        if found is not None:
            text, point = found
            self._tip.set_text(text)
            self._tip.xy = point
            pixels = self._tip.axes.transData.transform(point)
            right = pixels[0] > .7*self.figure.bbox.width
            top = pixels[1] > .6*self.figure.bbox.height
            self._tip.set_position((-10 if right else 10, -10 if top else 10))
            self._tip.set_ha("right" if right else "left")
            self._tip.set_va("top" if top else "bottom")

    # Zoom and pan

    def set_limits(self, limits):
        """Show a part of the x-axis, None for everything"""
        axes = self.plot.axes
        if limits is None and self.plot.home is not None:
            limits = self.plot.home[0]
            self.limits = None
        elif limits is not None:
            if self.plot.home is not None:
                # Not outside of the data
                low, high = self.plot.home[0]
                width = min(limits[1] - limits[0], high - low)
                start = min(max(limits[0], low), high - width)
                limits = (start, start + width)
                self.limits = None if width >= high - low else limits
            else:
                self.limits = limits
        if limits is None:
            return
        axes.set_xlim(*limits)
        self.canvas.draw_idle()
        self.on_limits_changed()

    def on_limits_changed(self):
        """Called after a zoom, e.g. to draw a time series in full detail"""

    def show_all(self):
        if self.plot is None or self.plot.axes is None:
            return
        self.limits = None
        self.redraw()

    def _on_scroll(self, event):
        position = self._find_position(event)
        if position is None:
            return
        low, high = self.plot.axes.get_xlim()
        factor = .8**event.step
        x = position[0]
        self.set_limits((x - (x - low)*factor, x + (high - x)*factor))

    def _on_press(self, event):
        position = self._find_position(event)
        if position is None:
            return
        if event.dblclick and event.button == 1:
            self._press = None
            self.show_all()
        elif event.button == 1:
            self._press = (event.x, event.y, position[0])
        elif event.button in (2, 3):
            self._pan = (event.x, self.plot.axes.get_xlim())

    def _on_motion(self, event):
        position = self._find_position(event)
        if self._pan is not None and event.x is not None:
            x0, (low, high) = self._pan
            axes = self.plot.axes
            shift = (x0 - event.x)*(high - low)/axes.bbox.width
            self.set_limits((low + shift, high + shift))
            return
        if self._press is not None and event.x is not None and (
                abs(event.x - self._press[0]) > 5):
            x = self.plot.axes.transData.inverted().transform(
                (event.x, event.y))[0]
            start = self._press[2]
            self._span.set_visible(True)
            self._span.set_bounds(min(start, x), 0, abs(x - start), 1)
            self._tip.set_visible(False)
            self._update_overlays()
            return
        self._show_tip(event, position)

    def _on_release(self, event):
        press, self._press = self._press, None
        if self._pan is not None:
            self._pan = None
            return
        if press is None or event.button != 1:
            return
        if self._span is not None and self._span.get_visible():
            self._span.set_visible(False)
            if event.x is not None:
                x = self.plot.axes.transData.inverted().transform(
                    (event.x, event.y))[0]
                low, high = sorted((press[2], x))
                if high > low:
                    self.set_limits((low, high))
                    return
            self._update_overlays()
        elif event.x is not None and np.hypot(
                event.x - press[0], event.y - press[1]) <= 5:
            self.on_click(event)

    def on_click(self, event):
        """Called for a click with the left button, without dragging"""

    def _on_leave(self, event):
        if self._tip is not None and self._tip.get_visible():
            self._tip.set_visible(False)
            self._update_overlays()
