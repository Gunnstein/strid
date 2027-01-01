# -*- coding: utf-8 -*-
"""Panel with the stabilization diagram and the table of picked modes"""
import json
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView, QLabel,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from . import _figures
from ._code import format_call
from ._config import BACKGROUNDS
from ._files import save_file
from ._forms import FormDialog, NumberBox, make_hint
from ._panels import (
    FigurePanel, Table, make_button, set_items)
from ._identify import find_mean_phase
from ._tables import TABLE_FILTERS, format_range, write_table

_HEADERS = ("Name", "f [Hz]", "ξ [%]", "ξ range [%]", "MPC [%]", "MP [°]",
            "MPD [°]", "Order")
_TIPS = (
    "Name of the mode, double click to change it.",
    "Natural frequency",
    "Damping ratio",
    "The lowest and highest damping ratio of the stable poles of the same "
    "mode in the other model orders. They are from the same data, so the "
    "uncertainty of the damping can be larger.",
    "Modal phase collinearity. 100 % for a real mode shape, where all "
    "sensors move in phase or in opposite phase.",
    "Mean phase: the angle of the line through the mode shape in the "
    "complex plane.",
    "Mean phase deviation: how far the elements of the mode shape are from "
    "the mean phase. 0° for a real mode shape.",
    "Model order which the mode was picked from")


def find_mode_rows(identification):
    """The table of picked modes, as numbers

    Returns
    -------
    list[tuple]
        Name, frequency [Hz], damping ratio [%], MPC [%], mean phase [deg],
        mean phase deviation [deg] and model order of each mode, the number
        of model orders with a stable pole of the same mode, and the lowest
        and highest frequency [Hz] and damping ratio [%] of these poles
    """
    rows = []
    for picked in identification.picked:
        mode = picked.mode
        with np.errstate(divide="ignore", invalid="ignore"):
            rows.append((picked.name, mode.f, mode.xi*100, mode.mpc*100,
                         np.degrees(find_mean_phase(mode.v)),
                         np.degrees(mode.mpd), picked.order))
        poles = identification.find_variation(mode)
        f, xi = [x.f for x in poles], [x.xi*100 for x in poles]
        rows[-1] += (len(poles),) + (
            (min(f), max(f), min(xi), max(xi)) if poles else (None,)*4)
    return rows


class ModeTable(Table):
    """Table of the picked modes of an identification

    Signals
    -------
    command_requested(str)
    mode_selected(str)
        Name of the mode in the row which was selected
    """
    command_requested = Signal(str)
    mode_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(0, len(_HEADERS), parent)
        self._identification = None
        self._filling = False
        self.setHorizontalHeaderLabels(_HEADERS)
        for column, tip in enumerate(_TIPS):
            self.horizontalHeaderItem(column).setToolTip(tip)
        self.verticalHeader().setDefaultSectionSize(22)
        self.verticalHeader().hide()
        self.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.itemChanged.connect(self._on_changed)
        self.itemSelectionChanged.connect(self._on_selected)
        shortcut = QShortcut(QKeySequence.StandardKey.Delete, self)
        shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(self.remove_selected)

    @property
    def selected(self):
        """Names of the modes in the selected rows"""
        rows = sorted({index.row() for index in self.selectedIndexes()})
        return [self.item(row, 0).text() for row in rows]

    def update_content(self, identification):
        self._identification = identification
        self._filling = True
        selected = self.selected
        rows = [] if identification is None else find_mode_rows(
            identification)
        self.setRowCount(len(rows))
        for i, (name, f, xi, mpc, mp, mpd, order, count, *limits
                ) in enumerate(rows):
            texts = (name, "{0:.4f}".format(f), "{0:.3f}".format(xi),
                     format_range(*limits[2:]), "{0:.1f}".format(mpc),
                     "{0:z.1f}".format(mp), "{0:.1f}".format(mpd),
                     str(order))
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                if column > 0:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(i, column, item)
            self.item(i, 3).setToolTip(
                "{0} of {1} model orders have a stable pole of this mode"
                .format(count, len(identification.find_poles()[0])) + (
                    ", at {0:.4f}\u2013{1:.4f} Hz".format(*limits[:2])
                    if count else ""))
            if name in selected:
                self.selectRow(i)
        self.resizeColumnsToContents()
        self._filling = False

    def restore(self):
        """Show the modes as they are, after a change which was refused"""
        self.update_content(self._identification)

    def _on_changed(self, item):
        if self._filling or item.column() != 0:
            return
        old = self._identification.picked[item.row()].name
        new = item.text().strip()
        if new and new != old:
            self.command_requested.emit(format_call(
                "project.rename_mode", self._identification.name, old, new))
        else:
            self.update_content(self._identification)

    def _on_selected(self):
        if not self._filling and self.selected:
            self.mode_selected.emit(self.selected[0])

    def remove_selected(self):
        for name in self.selected:
            self.command_requested.emit(format_call(
                "project.unpick", self._identification.name, name))

    def save(self, path):
        """Save the table as a CSV or Excel file"""
        write_table(path, ["name", "f [Hz]", "xi [%]", "MPC [%]", "MP [deg]",
                           "MPD [deg]", "order", "orders with the mode",
                           "lowest f [Hz]", "highest f [Hz]",
                           "lowest xi [%]", "highest xi [%]"],
                  find_mode_rows(self._identification))


class SuggestDialog(FormDialog):
    """Suggestions of modes, which the user approves

    The stable poles with similar frequencies and mode shapes are grouped,
    and the groups with poles in many model orders are listed. The ticked
    suggestions are picked.

    Arguments
    ---------
    identification : Identification
    """
    def __init__(self, identification, parent=None):
        super().__init__("Suggest modes", parent)
        self.resize(560, 520)
        self.fits_content = False
        self._identification = identification
        self._suggestions = []
        self.form.addWidget(make_hint(
            "The stable poles with similar frequencies and mode shapes are "
            "grouped. A group with poles in many of the model orders is "
            "probably a physical mode. Look at the suggestions, and remove "
            "the tick of those you do not want. The ticked modes are "
            "picked."))
        row = QHBoxLayout()
        self._fields = {}
        for key, label, value, tip in (
                ("min_share", "In at least", 33., "A group must have poles "
                 "in this share of the model orders. Lower it to find modes "
                 "which appear only at high orders."),
                ("max_xi", "Damping below", 10., "Poles with a higher "
                 "damping ratio are left out."),
                ("tol_f", "Frequency within", 1., "Largest difference in "
                 "frequency between two poles of a group."),
                ("min_mac", "MAC above", 90., "Smallest MAC between the "
                 "mode shapes of two poles of a group.")):
            box = NumberBox()
            box.setRange(.01, 100.)
            box.setDecimals(1 if key != "tol_f" else 2)
            box.setSuffix(" %")
            box.setValue(value)
            box.setKeyboardTracking(False)
            box.setToolTip(tip)
            box.valueChanged.connect(lambda _: self.update_content())
            row.addWidget(QLabel(label))
            row.addWidget(box)
            self._fields[key] = box
        row.addStretch(1)
        self.form.addLayout(row)
        headers = ["Pick", "f [Hz]", "ξ [%]", "MPC [%]", "Order", "Poles"]
        self.table = Table(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeaderItem(5).setToolTip(
            "Number of stable poles in the group")
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.form.addWidget(self.table, 1)
        self.count = make_hint("")
        self.form.addWidget(self.count)
        self.update_content()

    @property
    def options(self):
        """The arguments of `Project.suggest_modes`"""
        return {key: round(box.value()/100, 6)
                for key, box in self._fields.items()}

    def update_content(self):
        try:
            self._suggestions = self._identification.suggest_modes(
                **self.options)
        except ValueError as error:
            self._suggestions = []
            self.show_message(str(error))
        self.table.setRowCount(len(self._suggestions))
        for row, (order, mode, count) in enumerate(self._suggestions):
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsUserCheckable
                          | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, 0, item)
            with np.errstate(divide="ignore", invalid="ignore"):
                texts = ("{0:.4f}".format(mode.f),
                         "{0:.3f}".format(100*mode.xi),
                         "{0:.1f}".format(100*mode.mpc), str(order),
                         str(count))
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column + 1, item)
        self.count.setText(
            "{0} suggestions. The modes which are picked already are not "
            "in the list.".format(len(self._suggestions)))

    def make_command(self):
        name = self._identification.name
        ticked = [
            suggestion for row, suggestion in enumerate(self._suggestions)
            if self.table.item(row, 0).checkState() == Qt.CheckState.Checked]
        if ticked and len(ticked) == len(self._suggestions):
            return format_call("project.pick_suggested", name,
                               **self.options)
        # Enough digits to find the same poles again
        return "\n".join(format_call(
            "project.pick", name, order=int(order),
            f=float("{0:.8g}".format(mode.f))) for order, mode, _ in ticked)


class StabilizationPanel(FigurePanel):
    """Stabilization diagram where the modes are picked with the mouse

    Click on a pole to pick it, and on a picked pole to remove it. The picked
    modes are in the table to the right.

    With the keyboard, the arrows move between the poles when the diagram
    has the focus, and Enter or Space picks or removes the pole.

    Signals
    -------
    identification_chosen(str)
    run_requested(str)
        Name of the identification to run
    """
    identification_chosen = Signal(str)
    run_requested = Signal(str)
    mode_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.identification = None  # Name of the one which is shown
        self._cursor = None  # (order, f) of the pole of the keyboard
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.focus_target = self.canvas  # Of the shortcut of the panel
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.nperseg = 2048
        self._shown = None
        self.identifications = self.add_choice(
            [], "The identification which is shown",
            self._on_identification)
        self.controls.addWidget(make_button(
            "Run", "Run the identification again, in the background. It is "
            "needed after the data, the preprocessing or the settings are "
            "changed.", lambda: self.run_requested.emit(
                self.identification or ""), "run"))
        self.controls.addWidget(QLabel("  Stable within"))
        self.tolerances = {}
        for key, label, tip in (
                ("f", "f", "frequency"), ("xi", "ξ", "damping ratio"),
                ("mac", "MAC", "mode shape (1 - MAC)")):
            box = NumberBox()
            box.setRange(.01, 100.)
            box.setDecimals(2)
            box.setSuffix(" %")
            box.setKeyboardTracking(False)
            box.setToolTip(
                "A pole is stable when its {0} differs less than this from "
                "a pole of the previous model order.".format(tip))
            box.valueChanged.connect(
                lambda value, key=key: self._on_tolerance(key, value))
            self.controls.addWidget(QLabel(label))
            self.controls.addWidget(box)
            self.tolerances[key] = box
        self.only_stable = self.add_control(
            QCheckBox("Only stable"), "Hide the poles which are not stable.")
        self.only_stable.toggled.connect(lambda _: self.redraw())
        self.background = self.add_choice(
            BACKGROUNDS, "The spectrum behind the poles: the singular values "
            "of the PSD matrix of the outputs, or the sum of the PSD of all "
            "outputs.\nPicked modes and PSD: the PSD which the picked modes "
            "can give is drawn over the measured one. A peak which it does "
            "not follow is a mode which is not picked, and a peak with "
            "another width has another damping.", lambda _: self.redraw())
        self.add_figure_buttons()
        self.status = make_hint("")
        self.table = ModeTable()
        self.table.command_requested.connect(self.command_requested)
        self.table.mode_selected.connect(self.mode_selected)
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        title = QLabel("<b>Picked modes</b>")
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(make_button(
            "Suggest...", "Suggest modes from groups of stable poles. You "
            "choose which of them to pick.", self.open_suggest_dialog,
            "add"))
        row.addWidget(make_button(
            "Remove mode", "Remove the selected modes from the table. A "
            "click on a picked pole in the diagram does the same.",
            self.table.remove_selected, "remove"))
        row.addWidget(make_button(
            "Save table...", "Save the table of picked modes as a CSV or "
            "Excel file.",
            self.save_table, "save"))
        layout.addLayout(row)
        layout.addWidget(self.table, 1)
        layout.addWidget(make_hint(
            "Click on a pole in the diagram to pick it, and on a picked "
            "pole to remove it. Scroll or drag to zoom, double click to see "
            "everything. With the keyboard: the arrows move between the "
            "poles, Enter picks."))
        layout.addWidget(self.status)
        splitter = QSplitter()
        self.layout().removeWidget(self.canvas)
        splitter.addWidget(self.canvas)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([840, 420])
        self.layout().addWidget(splitter, 1)

    def _find(self):
        """The identification and its recording, or None"""
        project = self.project
        if project is None or self.identification not in getattr(
                project, "identifications", {}):
            return None, None
        item = project.identifications[self.identification]
        return item, project.recordings.get(item.recording)

    def _on_identification(self, name):
        self.identification = name
        self.limits = None
        self.identification_chosen.emit(name)
        self.update_content(self.project)

    def _on_tolerance(self, key, value):
        item, _ = self._find()
        if item is not None and abs(item.tolerances[key]*100 - value) > 1e-9:
            self.command_requested.emit(format_call(
                "project.set_tolerances", item.name,
                **{key: round(value/100, 6)}))

    def update_content(self, project, identification=None):
        """Show a project, and one of its identifications"""
        self.project = project
        names = [] if project is None else list(project.identifications)
        if identification is not None:
            self.identification = identification
        if self.identification not in names:
            self.identification = names[-1] if names else None
            self.limits = None
        set_items(self.identifications, names, self.identification)
        item, recording = self._find()
        state = None
        if item is not None:
            state = (id(item.result), json.dumps(item.to_dict({}, "")),
                     None if recording is None else (
                         id(recording.data),
                         json.dumps(recording.to_dict({}, ""))))
        if state == self._shown:
            return
        self._shown = state
        for key, box in self.tolerances.items():
            box.blockSignals(True)
            box.setEnabled(item is not None)
            if item is not None:
                box.setValue(item.tolerances[key]*100)
            box.blockSignals(False)
        self.table.update_content(item)
        self.status.setText(self._describe(item, recording))
        self.redraw()

    def _describe(self, item, recording):
        if item is None:
            return ""
        text = "{0} of {1}, orders {2}.".format(
            item.title, item.recording, item.describe_orders())
        if item.result is None:
            return text + " It has not been run."
        text += " {0} poles in {1:.1f} s.".format(
            len(item.result.orders), item.result.elapsed)
        if recording is not None and item.is_outdated(recording):
            text += (" The data, preprocessing or settings were changed "
                     "after the run. Press Run to update the poles.")
        return text

    def draw(self):
        item, recording = self._find()
        if item is None:
            return _figures.draw_message(
                self.figure, "Make an identification by Identification > "
                "New identification")
        return _figures.draw_stabilization(
            self.figure, item, recording, self.background.currentText(),
            self.nperseg, self.only_stable.isChecked(), self.limits)

    def redraw(self):
        self._mark = None
        super().redraw()
        if self._tip is None or not isinstance(
                self.plot, _figures.StabilizationPlot):
            return
        # A ring around the pole of the keyboard
        self._mark, = self.plot.axes.plot(
            [], [], "o", mfc="none", mec=_figures.INK, ms=10, mew=1.6,
            animated=True, visible=False, zorder=9)
        index = self._find_cursor()
        if index is not None:
            self._show_cursor(index)

    def _show_cursor(self, index):
        found = self._describe_pole(index)
        self._mark.set_data([found[1][0]], [found[1][1]])
        self._mark.set_visible(True)
        self._set_tip(found)

    def _find_cursor(self):
        """Index of the pole of the keyboard, None if it is not shown"""
        if self._cursor is None or not isinstance(
                self.plot, _figures.StabilizationPlot):
            return None
        order, f = self._cursor
        for index in np.flatnonzero(np.asarray(self.plot.orders) == order):
            if abs(self.plot.frequencies[index] - f) <= 1e-9*max(f, 1.):
                return int(index)
        return None

    def _on_key(self, event):
        """The arrows move between the poles, Enter picks as a click"""
        steps = {"left": (-1, 0), "right": (1, 0), "up": (0, 1),
                 "down": (0, -1)}
        plot = self.plot
        if not isinstance(plot, _figures.StabilizationPlot) or (
                not plot.modes) or self._tip is None:
            return
        index = self._find_cursor()
        if event.key in ("enter", " ") and index is not None:
            return self._toggle(index)
        if event.key not in steps:
            return
        f, orders = plot.frequencies, np.asarray(plot.orders)
        low, high = plot.axes.get_xlim()
        shown = (f >= low) & (f <= high)
        dx, dy = steps[event.key]
        if index is None or not shown[index]:
            # Start at the lowest frequency of the highest order
            found = np.flatnonzero(shown)
            found = found[orders[found] == orders[found].max()] if len(
                found) else found
            new = found[np.argmin(f[found])] if len(found) else None
        elif dx:
            found = np.flatnonzero(shown & (orders == orders[index]) & (
                dx*(f - f[index]) > 0))
            new = found[np.argmin(abs(f[found] - f[index]))] if len(
                found) else None
        else:
            # The closest pole of the next order which has poles
            other = orders[shown & (dy*(orders - orders[index]) > 0)]
            new = None
            if len(other):
                order = other[np.argmin(abs(other - orders[index]))]
                found = np.flatnonzero(shown & (orders == order))
                new = found[np.argmin(abs(f[found] - f[index]))]
        if new is not None:
            self._cursor = int(orders[new]), float(f[new])
            self._show_cursor(int(new))
            self._update_overlays()

    def _describe_pole(self, index):
        item, _ = self._find()
        picked = item.find_picked(self.plot.modes[index])
        text = self.plot.describe_pole(index)
        if picked is not None:
            text = "{0}\n{1}".format(picked.name, text)
        return text, (self.plot.frequencies[index], self.plot.orders[index])

    def describe(self, event, position):
        if not isinstance(self.plot, _figures.StabilizationPlot):
            return None
        index = self.plot.find_pole(event.x, event.y)
        if index is None:
            return None
        return self._describe_pole(index)

    def on_click(self, event):
        if not isinstance(self.plot, _figures.StabilizationPlot):
            return
        index = self.plot.find_pole(event.x, event.y)
        self._cursor = None  # The mouse took over from the keyboard
        if self._mark is not None:
            self._mark.set_visible(False)
        if index is not None:
            self._toggle(index)

    def _toggle(self, index):
        """Pick the pole, or remove it if it is picked"""
        item, _ = self._find()
        mode = self.plot.modes[index]
        picked = item.find_picked(mode)
        if picked is not None:
            self.command_requested.emit(format_call(
                "project.unpick", item.name, picked.name))
        else:
            # Enough digits to find the same pole again
            self.command_requested.emit(format_call(
                "project.pick", item.name, order=int(self.plot.orders[index]),
                f=float("{0:.8g}".format(mode.f))))

    def open_suggest_dialog(self):
        """Suggest modes, and pick those which the user approves"""
        item, _ = self._find()
        if item is None or item.result is None:
            self.failed.emit("Run an identification first")
            return
        dialog = SuggestDialog(item, self)
        if dialog.exec() and dialog.command:
            self.command_requested.emit(dialog.command)

    def save_table(self):
        item, _ = self._find()
        if item is not None:
            save_file(self, "Save table", TABLE_FILTERS,
                      self.table.save)
