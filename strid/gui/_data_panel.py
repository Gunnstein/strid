# -*- coding: utf-8 -*-
"""Panel with the channels, the preprocessing steps and plots of a recording"""
import json
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel,
    QListWidget, QListWidgetItem, QMenu, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from . import _figures
from ._code import format_call
from ._colors import get_color
from ._forms import FormDialog, ParameterForm, make_hint, parse_number
from ._panels import FigurePanel, Table, make_button, set_items
from ._preprocess import STEPS, Step
from ._recording import KINDS

VIEWS = ("Time series", "PSD", "Singular values", "Spectrogram")
_COLUMNS = ("On", "Name", "Unit", "Kind", "Ref.", "x", "y", "z",
            "dx", "dy", "dz")
_TIPS = (
    "Use the channel. A channel which is off is left out of the plots and "
    "the identifications.",
    "Name of the channel, which is used to match channels between "
    "recordings and with other sources of modes.",
    "Unit of the values, only used for the labels of the plots.",
    "An output is a measured response, an input is a measured load.",
    "Use the channel as a reference in the identification. All outputs are "
    "references when none is marked.",
    "Position of the sensor", "Position of the sensor",
    "Position of the sensor", "Direction which the sensor measures in",
    "Direction which the sensor measures in",
    "Direction which the sensor measures in")


class StepDialog(FormDialog):
    """Form for a new preprocessing step, or to change one"""
    def __init__(self, recording, kind, step=None, index=None, parent=None):
        description = STEPS[kind]
        super().__init__(description.title, parent)
        self._recording, self._kind = recording, kind
        self._step, self._index = step, index
        self.form.addWidget(make_hint(description.doc))
        values = None if step is None else step.parameters
        outputs = [i for i, channel in enumerate(recording.channels)
                   if channel.kind != "input"]
        if (step is None and kind == "remove_spikes"
                and 0 < len(outputs) < len(recording.channels)):
            # The force from a hammer can look like a spike
            values = dict(channels=outputs)
        self.fields = ParameterForm(description.parameters, values)
        self.form.addWidget(self.fields)
        # The steps which are applied before this one
        self._before = list(recording.steps[:index])
        try:
            fs = recording.process(self._before)[1]
            text = ("The sampling rate of {0} is {1:g} Hz before this step, "
                    "so the highest frequency is {2:g} Hz.".format(
                        recording.name, fs, fs/2))
        except ValueError as error:
            text = "A step before this one can not be used. {0}".format(error)
            self._before = None
        self.form.addWidget(make_hint(text))
        self.setMinimumWidth(420)

    def _check(self, values):
        """Raise a ValueError if the data can not be processed by the step"""
        step = Step(self._kind, **values)
        if self._before is None:  # Another step must be corrected first
            return
        try:
            self._recording.process(self._before + [step])
        except ValueError as error:
            # Without the number and the name of the step
            raise ValueError(str(error.__cause__ or error)) from None

    def make_command(self):
        values = self.fields.values
        defaults = STEPS[self._kind].defaults
        if self._step is None:
            changed = {k: v for k, v in values.items() if v != defaults[k]}
            self._check(values)
            return format_call("project.add_step", self._recording.name,
                               self._kind, **_keep_none(changed))
        changed = {k: v for k, v in values.items()
                   if v != self._step.parameters[k]}
        if not changed:
            return ""
        self._check(values)
        return format_call("project.set_step", self._recording.name,
                           self._index, **_keep_none(changed))


def _keep_none(values):
    """Keyword arguments where None is written, to remove a value"""
    from ._code import Code
    return {key: Code("None") if value is None else value
            for key, value in values.items()}


class ChannelTable(Table):
    """Table of the channels of a recording, which can be edited

    Signals
    -------
    command_requested(str)
    failed(str)
        What was typed could not be used
    selection_changed()
    """
    command_requested = Signal(str)
    failed = Signal(str)
    selection_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(0, len(_COLUMNS), parent)
        self._recording = None
        self._filling = False
        self.setHorizontalHeaderLabels(_COLUMNS)
        for column, tip in enumerate(_TIPS):
            self.horizontalHeaderItem(column).setToolTip(tip)
        self.verticalHeader().setDefaultSectionSize(22)
        self.verticalHeader().hide()
        self.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        header = self.horizontalHeader()
        # The names are shown in full, the table scrolls sideways to the
        # positions if it is narrow
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(3, 84)  # The list of kinds is a widget
        self.itemChanged.connect(self._on_changed)
        self.itemSelectionChanged.connect(self.selection_changed.emit)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu)

    @property
    def selected(self):
        """Names of the selected channels"""
        if self._recording is None:
            return []
        rows = sorted({index.row() for index in self.selectedIndexes()})
        return [self._recording.channels[row].name for row in rows
                if row < len(self._recording.channels)]

    def update_content(self, recording):
        selected = self.selected if recording is not None and (
            self._recording is not None
            and self._recording.name == recording.name) else []
        self._recording = recording
        self._filling = True
        self.blockSignals(True)
        channels = [] if recording is None else recording.channels
        self.setRowCount(len(channels))
        checkable = (Qt.ItemFlag.ItemIsUserCheckable
                     | Qt.ItemFlag.ItemIsEnabled
                     | Qt.ItemFlag.ItemIsSelectable)
        for row, channel in enumerate(channels):
            for column, value in ((0, channel.enabled),
                                  (4, channel.reference)):
                item = QTableWidgetItem()
                item.setFlags(checkable)
                item.setCheckState(Qt.CheckState.Checked if value
                                   else Qt.CheckState.Unchecked)
                self.setItem(row, column, item)
            self.setItem(row, 1, QTableWidgetItem(channel.name))
            self.setItem(row, 2, QTableWidgetItem(channel.unit))
            box = QComboBox()
            box.addItems(KINDS)
            box.setCurrentText(channel.kind)
            box.setFrame(False)
            box.currentTextChanged.connect(
                lambda kind, name=channel.name: self._set(name, kind=kind))
            self.setCellWidget(row, 3, box)
            vectors = (channel.position or [None]*3) + (
                channel.direction or [None]*3)
            for column, value in enumerate(vectors, 5):
                self.setItem(row, column, QTableWidgetItem(
                    "" if value is None else "{0:g}".format(value)))
        self.blockSignals(False)
        # The header did not see the new texts
        self.resizeColumnsToContents()
        self.horizontalHeader().resizeSection(3, 84)
        for row, channel in enumerate(channels):
            if channel.name in selected:
                self.selectRow(row)
        self._filling = False

    def _set(self, channel, **values):
        if self._recording is None:
            return
        self.command_requested.emit(format_call(
            "project.set_channel", self._recording.name, channel, **values))

    def _on_changed(self, item):
        if self._filling or self._recording is None:
            return
        row, column = item.row(), item.column()
        channel = self._recording.channels[row]
        from ._code import Code
        if column in (0, 4):
            key = "enabled" if column == 0 else "reference"
            value = item.checkState() == Qt.CheckState.Checked
            if value != getattr(channel, key):
                self._set(channel.name, **{key: value})
        elif column in (1, 2):
            key = "name" if column == 1 else "unit"
            text = item.text().strip()
            if text != getattr(channel, key) and (text or key == "unit"):
                self._set(channel.name, **{key: text})
            else:
                self.update_content(self._recording)
        else:
            key = "position" if column < 8 else "direction"
            first = 5 if column < 8 else 8
            texts = [self.item(row, first + i).text().strip()
                     for i in range(3)]
            try:
                if not any(texts):
                    value = Code("None")
                else:
                    # The other coordinates are zero until they are given
                    value = [parse_number(
                        text or "0", name="The {0} of {1}".format(
                            key, channel.name)) for text in texts]
            except ValueError as error:
                self.update_content(self._recording)
                self.failed.emit(str(error))
                return
            old = getattr(channel, key)
            if (old or None) != (None if isinstance(value, Code) else value):
                self._set(channel.name, **{key: value})

    def _open_menu(self, position):
        names = self.selected
        if not names:
            return
        menu = QMenu(self)
        for text, values in (
                ("Switch on", dict(enabled=True)),
                ("Switch off", dict(enabled=False)),
                ("Use as references", dict(reference=True)),
                ("Do not use as references", dict(reference=False)),
                ("Set as outputs", dict(kind="output")),
                ("Set as inputs", dict(kind="input"))):
            menu.addAction(text, lambda values=values: (
                self.command_requested.emit(format_call(
                    "project.set_channels", self._recording.name, names,
                    **values))))
        menu.exec(self.viewport().mapToGlobal(position))


class StepList(QWidget):
    """The preprocessing steps of a recording, with buttons to change them"""
    command_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._recording = None
        self._filling = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        buttons = QHBoxLayout()
        self._add = make_button(
            "Add step", "Add a preprocessing step after the others. The raw "
            "data is never changed.", lambda: None, "add")
        menu = QMenu(self._add)
        for kind, description in STEPS.items():
            action = menu.addAction(description.title)
            action.setToolTip(description.doc)
            action.triggered.connect(
                lambda checked=False, kind=kind: self.add_step(kind))
        menu.setToolTipsVisible(True)
        self._add.setMenu(menu)
        self._add.setPopupMode(self._add.ToolButtonPopupMode.InstantPopup)
        buttons.addWidget(self._add)
        for text, tip, function, icon in (
                ("Edit step", "Change the parameters of the selected step. "
                 "A double click on the step does the same.", self.edit_step,
                 "edit"),
                ("Remove step", "Remove the selected step (Delete).",
                 self.remove_step, "remove"),
                ("Move up", "Apply the selected step earlier.",
                 lambda: self.move_step(-1), "up"),
                ("Move down", "Apply the selected step later.",
                 lambda: self.move_step(1), "down")):
            buttons.addWidget(make_button(text, tip, function, icon))
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.list = QListWidget()
        self.list.setToolTip(
            "The steps are applied from the top. Untick a step to switch "
            "it off without removing it.")
        self.list.itemChanged.connect(self._on_changed)
        self.list.itemDoubleClicked.connect(lambda item: self.edit_step())
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.list)
        shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(self.remove_step)
        layout.addWidget(self.list, 1)
        self.summary = make_hint("")
        layout.addWidget(self.summary)

    def update_content(self, recording):
        row = self.list.currentRow()
        self._recording = recording
        self._filling = True
        self.list.clear()
        steps = [] if recording is None else recording.steps
        for number, step in enumerate(steps):
            item = QListWidgetItem("{0}. {1}".format(
                number+1, step.describe()))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if step.enabled
                               else Qt.CheckState.Unchecked)
            item.setToolTip(STEPS[step.kind].doc)
            self.list.addItem(item)
        if steps:
            self.list.setCurrentRow(min(max(row, 0), len(steps)-1))
        self._filling = False
        text = ""
        if recording is not None:
            try:
                data, fs = recording.process()
                text = ("Raw data: {0} samples at {1:g} Hz, {2:.4g} s. "
                        "After the steps: {3} samples at {4:g} Hz, {5:.4g} s."
                        .format(recording.data.shape[1], recording.fs,
                                recording.duration, data.shape[1], fs,
                                data.shape[1]/fs))
            except ValueError as error:
                text = str(error)
        self.summary.setText(text)

    def _run(self, name, *args, **kwargs):
        self.command_requested.emit(format_call(
            "project." + name, self._recording.name, *args, **kwargs))

    def _on_changed(self, item):
        if self._filling or self._recording is None:
            return
        row = self.list.row(item)
        enabled = item.checkState() == Qt.CheckState.Checked
        if enabled != self._recording.steps[row].enabled:
            self.list.setCurrentRow(row)  # The step which was ticked
            self._run("set_step", row, enabled=enabled)

    def add_step(self, kind):
        if self._recording is None:
            return
        if not STEPS[kind].parameters:
            self._run("add_step", kind)
            return
        dialog = StepDialog(self._recording, kind, parent=self)
        if dialog.exec() and dialog.command:
            self.command_requested.emit(dialog.command)

    def _current(self):
        row = self.list.currentRow()
        if self._recording is None or not 0 <= row < len(
                self._recording.steps):
            return None
        return row

    def edit_step(self):
        row = self._current()
        if row is None:
            return
        step = self._recording.steps[row]
        if not STEPS[step.kind].parameters:
            return
        dialog = StepDialog(self._recording, step.kind, step, row, self)
        if dialog.exec() and dialog.command:
            self.command_requested.emit(dialog.command)

    def remove_step(self):
        row = self._current()
        if row is not None:
            self._run("remove_step", row)

    def move_step(self, change):
        row = self._current()
        if row is not None and 0 <= row + change < len(
                self._recording.steps):
            self.list.setCurrentRow(row + change)
            self._run("move_step", row, row + change)


class DataPanel(FigurePanel):
    """Channels, preprocessing and plots of the data of a recording

    Signals
    -------
    recording_chosen(str)
        Another recording was chosen in the list
    """
    recording_chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.recording = None  # Name of the recording which is shown
        self.nperseg = 2048
        self._shown = None
        self._is_time = True  # See _on_view
        self.recordings = self.add_choice(
            [], "The recording which is shown", self._on_recording)
        self.view = self.add_choice(
            VIEWS, "What to plot. The singular values of the PSD matrix "
            "show the modes of all outputs together.", self._on_view)
        self.compare = self.add_control(QCheckBox("Before and after"),
                                        "Also show the raw data, in grey "
                                        "behind the data after preprocessing.")
        self.compare.setChecked(True)
        self.compare.toggled.connect(lambda _: self.redraw())
        self.stacked = self.add_control(
            QCheckBox("Stacked"), "Draw each channel of a time series on "
            "its own line, scaled by the largest value of all channels.")
        self.stacked.setChecked(True)
        self.stacked.toggled.connect(lambda _: self.redraw())
        self.controls.addWidget(QLabel("Segment"))
        self.segment = self.add_choice(
            [str(2**n) for n in range(7, 16)],
            "Number of samples in each segment of the spectra (Welch's "
            "method). Longer segments give a finer frequency resolution, "
            "but more noise.", lambda _: self._on_segment())
        self.segment.setCurrentText(str(self.nperseg))
        self.add_figure_buttons()
        # The table and the steps to the left of the figure
        self.channels, self.steps = ChannelTable(), StepList()
        self.channels.command_requested.connect(self.command_requested)
        self.channels.failed.connect(self.failed)
        self.steps.command_requested.connect(self.command_requested)
        self.channels.selection_changed.connect(self.redraw)
        self.warnings = make_hint("")
        self.warnings.setStyleSheet(
            "color: {0};".format(get_color("warning")))
        side = QTabWidget()
        side.setDocumentMode(True)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addWidget(self.channels, 1)
        layout.addWidget(make_hint(
            "Select rows to plot only those channels. Right click for all "
            "of the selected channels."))
        layout.addWidget(self.warnings)
        side.addTab(tab, "Channels")
        side.addTab(self.steps, "Preprocessing")
        self.side = side
        splitter = QSplitter()
        self.layout().removeWidget(self.canvas)
        splitter.addWidget(side)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([460, 770])
        self.layout().addWidget(splitter, 1)

    def _on_view(self, view):
        # The limits are in seconds or in Hz
        is_time = view in ("Time series", "Spectrogram")
        if is_time != self._is_time:
            self._is_time, self.limits = is_time, None
        self.redraw()

    def _on_segment(self):
        self.nperseg = int(self.segment.currentText())
        self.redraw()

    def restore_tables(self):
        """Show the channels as they are, after a change which was refused"""
        for table in (self.channels, self.steps):
            table.update_content(table._recording)

    def _on_recording(self, name):
        self.recording = name
        self.limits = None
        self.recording_chosen.emit(name)
        self.update_content(self.project)

    def update_content(self, project, recording=None):
        """Show a project, and one of its recordings"""
        self.project = project
        names = [] if project is None else list(project.recordings)
        if recording is not None:
            self.recording = recording
        if self.recording not in names:
            self.recording = names[0] if names else None
            self.limits = None
        set_items(self.recordings, names, self.recording)
        item = self._find_recording()
        state = None if item is None else (id(item.data), json.dumps(
            item.to_dict({}, "")))
        if state == self._shown:
            return
        self._shown = state
        self.channels.update_content(item)
        self.steps.update_content(item)
        warnings = [] if item is None else item.check()
        self.warnings.setText("\n".join(warnings))
        self.warnings.setVisible(bool(warnings))
        self.redraw()

    def _find_recording(self):
        if self.project is None or self.recording is None:
            return None
        return self.project.recordings.get(self.recording)

    def on_limits_changed(self):
        # A time series is drawn again with the details of the part shown
        if self.view.currentText() == "Time series":
            self._timer.start()

    def draw(self):
        recording = self._find_recording()
        if recording is None:
            return _figures.draw_message(
                self.figure, "Add measurements by File > Import data, or "
                "project.add_recording(name, y, fs) in the console.\n"
                "Help > Example data adds simulated measurements to try.")
        view = self.view.currentText()
        channels = self.channels.selected
        compare = self.compare.isChecked()
        self.stacked.setEnabled(view == "Time series")
        self.segment.setEnabled(view != "Time series")
        if view == "Time series":
            return _figures.draw_time_series(
                self.figure, recording, channels, compare,
                self.stacked.isChecked(), self.limits)
        if view == "PSD":
            plot = _figures.draw_psd(
                self.figure, recording, channels, compare, self.nperseg)
        elif view == "Singular values":
            plot = _figures.draw_singular_values(
                self.figure, recording, compare, self.nperseg)
        else:
            plot = _figures.draw_spectrogram(
                self.figure, recording, channels[0] if channels else None,
                min(self.nperseg, 1024), compare)
        if self.limits is not None and plot.axes is not None:
            plot.axes.set_xlim(*self.limits)
        return plot
