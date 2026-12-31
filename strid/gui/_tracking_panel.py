# -*- coding: utf-8 -*-
"""Panel which follows the modes through many identifications"""
import json
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget)
from . import _figures
from ._code import format_call
from ._forms import make_hint
from ._panels import (
    FigurePanel, Table, make_button, set_items)
from ._files import save_file
from ._tables import TABLE_FILTERS, write_table

_HEADERS = ["Mode", "Count", "Mean f [Hz]", "Lowest [Hz]", "Highest [Hz]",
            "Std. f [%]", "Mean ξ [%]"]
_TIPS = (
    "Name of the mode", "Number of identifications where it is picked",
    "Mean of the natural frequencies", "Lowest natural frequency",
    "Highest natural frequency",
    "Standard deviation of the frequency, in percent of the mean",
    "Mean of the damping ratios")
_FORMATS = ("{0}", "{0}", "{0:.4f}", "{0:.4f}", "{0:.4f}", "{0:.3f}",
            "{0:.3f}")


class TrackingPanel(FigurePanel):
    """The same modes in many recordings, e.g. over time

    The picked modes with the same names are followed through the
    identifications of the project, in the order of the project. The
    buttons make the same identification for all the recordings, and pick
    the modes of one identification in the others.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.identification = None  # The one which is copied
        self.tracking = None
        self._shown = None
        self.identifications = self.add_choice(
            [], "The identification which is copied to the other "
            "recordings, and which has the modes to look for in the others",
            self._on_identification)
        self.copy_button = make_button(
            "Copy to all recordings", "Make an identification with the "
            "same method, model orders, parameters and stability criteria "
            "for each of the other recordings. Run them by Identification "
            "> Run all outdated.", self.copy_identification, "identify")
        self.controls.addWidget(self.copy_button)
        self.pick_button = make_button(
            "Pick the same modes", "Look for the picked modes of this "
            "identification in all the others: the stable pole with the "
            "most similar mode shape and a frequency within 10 % is picked, "
            "and gets the same name. Modes which are not found are left "
            "out.", self.pick_same, "add")
        self.controls.addWidget(self.pick_button)
        self.quantity = self.add_choice(
            _figures.TRACKED, "What is shown for each mode: the frequency, "
            "its change from the first identification, the damping ratio, "
            "or the MAC with the mode shape of the first identification",
            lambda _: self.redraw())
        self.add_figure_buttons()
        self.table = Table(0, len(_HEADERS))
        self.table.setHorizontalHeaderLabels(_HEADERS)
        for column, tip in enumerate(_TIPS):
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.table, 1)
        layout.addWidget(make_button(
            "Save table...", "Save the table as a CSV or Excel file. The "
            "button Values saves each mode in each identification.",
            self.save_table, "save"), 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(make_hint(
            "The modes with the same names are followed through the "
            "identifications, in the order of the project. Make one "
            "identification and pick its modes, copy it to all recordings, "
            "run them, and pick the same modes."))
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.layout().removeWidget(self.canvas)
        splitter.addWidget(self.canvas)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([520, 240])
        self.layout().addWidget(splitter, 1)

    def _on_identification(self, name):
        self.identification = name
        self._update_buttons()

    def _update_buttons(self):
        project = self.project
        item = None if project is None else project.identifications.get(
            self.identification)
        self.copy_button.setEnabled(
            item is not None and len(project.recordings) > 1)
        self.pick_button.setEnabled(
            item is not None and bool(item.picked)
            and len(project.identifications) > 1)

    def update_content(self, project, identification=None):
        """Show the modes of a project"""
        self.project = project
        names = [] if project is None else list(project.identifications)
        if identification is not None:
            self.identification = identification
        if self.identification not in names:
            self.identification = names[0] if names else None
        set_items(self.identifications, names, self.identification)
        self._update_buttons()
        state = None
        if project is not None:
            state = id(project), json.dumps([
                (item.name, item.recording, id(item.result),
                 [(x.name, x.order, repr(x.eigenvalue)) for x in item.picked])
                for item in project.identifications.values()])
        if state == self._shown:
            return
        self._shown = state
        self.tracking = None if project is None else project.track_modes()
        rows = [] if self.tracking is None else self.tracking.summary[1]
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for column, (value, text) in enumerate(zip(row, _FORMATS)):
                item = QTableWidgetItem(text.format(value))
                if column > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, column, item)
        self.redraw()

    def on_click(self, event):
        # A click on a point selects its mode in the table
        find = getattr(self.plot, "find", None)
        if find is None or event.xdata is None:
            return
        found = find(event.xdata, event.ydata)
        if found is not None:
            self.table.selectRow(self.tracking.modes.index(found[0]))

    def draw(self):
        if self.tracking is None:
            return _figures.draw_message(self.figure, "There is no project")
        return _figures.draw_tracking(
            self.figure, self.tracking, self.quantity.currentText())

    def copy_identification(self):
        if self.identification is not None:
            self.command_requested.emit(format_call(
                "project.copy_identification", self.identification))

    def pick_same(self):
        if self.identification is not None:
            self.command_requested.emit(format_call(
                "project.pick_same", self.identification))

    def save_table(self, path=None):
        """Save the table with one row for each mode as CSV or Excel"""
        if self.tracking is None or not self.tracking.modes:
            self.failed.emit("There are no modes to save")
        elif path is None or path is False:
            save_file(self, "Save table", TABLE_FILTERS,
                      lambda path: write_table(path, *self.tracking.summary))
        else:
            write_table(path, *self.tracking.summary)
