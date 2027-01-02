# -*- coding: utf-8 -*-
"""Dialogs to import measurements and to define an identification"""
import numpy as np
import os
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from . import _readers
from ._busy import run_busy
from ._code import Code, format_call, format_path
from ._colors import get_color
from ._forms import (
    FormDialog, ParameterForm, WrappedLabel, make_hint, parse_number)
from ._identify import Identification, METHODS, TOLERANCES
from ._panels import Table
from ._recording import check_data

_DELIMITERS = (("Detect", None), ("Comma  ,", ","), ("Semicolon  ;", ";"),
               ("Tab", "\t"), ("Spaces", " "))
_DECIMALS = (("Detect", None), ("Point  .", "."), ("Comma  ,", ","))
_HEADERS = (("Detect", None), ("First row has names", True),
            ("No names", False))
_ORIENTATIONS = (("Detect", None), ("Channels in columns", "columns"),
                 ("Channels in rows", "rows"))


def _make_choice(items, tip):
    box = QComboBox()
    for text, value in items:
        box.addItem(text, value)
    box.setToolTip(tip)
    return box


class ImportDialog(FormDialog):
    """Choose how to read a file with measurements, with a preview

    Arguments
    ---------
    path : str
        The file
    names : list[str]
        Names of the recordings in the project
    embed : bool
        The default for keeping the data in the project file
    others : list[str]
        More files, which are read in the same way
    """
    def __init__(self, path, names=(), embed=True, parent=None, others=()):
        super().__init__("Import data", parent)
        self.others = list(others)
        self._is_busy, self._is_old, self._read = False, False, None
        self.path, self._names = path, list(names)
        self.resize(900, 720)
        self.fits_content = False
        self.format = _readers.find_format(path)
        self._suggested = False  # See _suggest_time_column
        label = QLabel(path)
        label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.form.addWidget(label)
        if self.others:
            formats = {_readers.find_format(x) for x in self.others}
            if formats != {self.format}:
                raise ValueError("Choose files of the same type")
            self.form.addWidget(make_hint(
                "All the {0} chosen files are read in this way. The "
                "recordings are named by the files.".format(
                    len(self.others) + 1)))

        self.raw = QPlainTextEdit(readOnly=True)
        self.raw.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.raw.setFont(QFontDatabase.systemFont(
            QFontDatabase.SystemFont.FixedFont))
        self.raw.setMaximumHeight(150)
        self.raw.setToolTip("The start of the file, as it is")
        self.form.addWidget(self.raw)

        columns = QHBoxLayout()
        self.form.addLayout(columns)
        group = QGroupBox("Layout of the file")
        form = QFormLayout(group)
        columns.addWidget(group)
        self.delimiter = _make_choice(
            _DELIMITERS, "What separates the values in a row")
        self.decimal = _make_choice(_DECIMALS, "The decimal mark")
        self.header = _make_choice(
            _HEADERS, 'Names of the channels above the data, such as '
            '"acc1 [m/s2]". The unit is read from the brackets.')
        self.skip_rows = QLineEdit("0")
        self.skip_rows.setToolTip(
            "Number of rows before the names or the data. Rows with text "
            "before the data are skipped when this is 0.")
        self.orientation = _make_choice(
            _ORIENTATIONS, "Whether each channel is a column or a row")
        self.variable = QComboBox()
        self.variable.setToolTip(
            "The array with the measurements. With arrays named y and u, "
            "u is read as inputs (loads) and y as outputs.")
        self.sheet = QComboBox()
        self.sheet.setToolTip("The sheet with the measurements")
        is_text = self.format == "text"
        has_variables = _readers.has_variables(self.format)
        is_array = self.format == "npy" or has_variables
        if is_text:
            form.addRow("Delimiter", self.delimiter)
            form.addRow("Decimal mark", self.decimal)
        if self.format == "excel":
            form.addRow("Sheet", self.sheet)
            self.sheet.addItems(_readers.list_sheets(path))
        if not is_array:
            form.addRow("Names", self.header)
            form.addRow("Rows to skip", self.skip_rows)
        if has_variables:
            form.addRow("Variable", self.variable)
            self.variable.addItem("Detect", None)
            for name, shape in _readers.list_variables(path).items():
                if len(shape) in (1, 2):
                    self.variable.addItem("{0}  {1}".format(
                        name, "x".join(map(str, shape))), name)
        form.addRow("Orientation", self.orientation)

        group = QGroupBox("Time, unit and name")
        form = QFormLayout(group)
        columns.addWidget(group)
        self.time_column = QLineEdit()
        self.time_column.setPlaceholderText("None")
        self.time_column.setToolTip(
            "Number of the column (or row) with the time, where the first is "
            "1. It has seconds, or date and time. The sampling rate is found "
            "from it.")
        self.fs = QLineEdit()
        self.fs.setToolTip("Sampling rate in Hz, needed without a time "
                           "column")
        self.scale = QLineEdit("1")
        self.scale.setToolTip(
            "All values are multiplied by this, e.g. 9.81 to convert from g "
            "to m/s²")
        self.unit = QLineEdit()
        self.unit.setToolTip("Unit of the values after scaling, e.g. m/s²")
        self.name = QLineEdit(self._find_name())
        self.name.setToolTip("Name of the recording in the project")
        self.embed = QCheckBox("Keep the data in the project file")
        self.embed.setChecked(embed)
        self.embed.setToolTip(
            "Otherwise only the path to this file is saved, and the file is "
            "read again when the project is opened.")
        form.addRow("Time column", self.time_column)
        form.addRow("Sampling rate [Hz]", self.fs)
        form.addRow("Scale", self.scale)
        form.addRow("Unit", self.unit)
        if not self.others:
            form.addRow("Name", self.name)
        form.addRow("", self.embed)

        self.summary = WrappedLabel()
        self.form.addWidget(self.summary)
        self.warnings = make_hint("")
        self.warnings.setStyleSheet(
            "color: {0};".format(get_color("warning")))
        self.form.addWidget(self.warnings)
        self.table = Table()
        self.table.setToolTip("The first samples, as they are read")
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.form.addWidget(self.table, 1)

        try:
            self.raw.setPlainText("\n".join(
                _readers.preview_file(path, rows=40)))
        except (OSError, ValueError) as error:
            self.raw.setPlainText(str(error))
        for box in (self.delimiter, self.decimal, self.header,
                    self.orientation, self.variable, self.sheet):
            box.currentIndexChanged.connect(lambda _: self.update_preview())
        for field in (self.skip_rows, self.time_column, self.fs, self.scale,
                      self.unit):
            field.editingFinished.connect(self.update_preview)
        self.update_preview()

    def _find_name(self):
        name = os.path.splitext(os.path.basename(self.path))[0]
        number, candidate = 2, name
        while candidate in self._names:
            candidate = "{0}-{1}".format(name, number)
            number += 1
        return candidate

    @staticmethod
    def _is_time(data):
        """True if the first channel looks like the time"""
        if len(data) < 2 or data.shape[1] < 3:
            return False
        try:
            return bool(_readers.find_sampling(data[0])[1])
        except ValueError:
            return False

    def find_options(self):
        """The options for `read_file` which differ from the defaults"""
        options = {}
        if self.format == "text":
            options["delimiter"] = self.delimiter.currentData()
            options["decimal"] = self.decimal.currentData()
        if self.format == "excel" and self.sheet.currentIndex() > 0:
            options["sheet"] = self.sheet.currentText()
        if self.format in ("text", "excel"):
            options["header"] = self.header.currentData()
            options["skip_rows"] = parse_number(
                self.skip_rows.text() or "0", int, name="Rows to skip")
        if _readers.has_variables(self.format):
            options["variable"] = self.variable.currentData()
        options["orientation"] = self.orientation.currentData()
        column = parse_number(self.time_column.text(), int, True,
                              "The time column")
        if column is not None:
            if column < 1:
                raise ValueError("The first column is number 1")
            options["time_column"] = column - 1
        options["fs"] = parse_number(self.fs.text(), float, True,
                                     "The sampling rate")
        options["scale"] = parse_number(self.scale.text(), name="The scale")
        options["unit"] = self.unit.text().strip()
        return {key: value for key, value in options.items()
                if value != _readers.DEFAULTS[key]}

    def update_preview(self):
        """Read the file with the chosen options, and show what is read

        A long recording takes some seconds to read and check. The pointer
        and a window with a moving bar show that the program is busy.
        """
        if self._is_busy:  # An option was changed meanwhile
            self._is_old = True
            return None
        self._is_busy = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.summary.setText("Reading and checking the file ...")
        self.summary.repaint()
        try:
            content = self._update_preview()
        finally:
            QApplication.restoreOverrideCursor()
            self._is_busy = False
        if self._is_old:
            self._is_old = False
            return self.update_preview()
        return content

    def _run(self, function):
        """Call a function which reads the file, with a bar if it is slow"""
        try:
            is_large = os.path.getsize(self.path) > _readers.LARGE_FILE
        except OSError:
            is_large = False
        return run_busy(
            self if self.isVisible() else self.parentWidget(), "Import data",
            "Reading and checking {0} ...".format(
                os.path.basename(self.path)), function,
            delay=0 if is_large else 400)

    def _update_preview(self):
        self.show_message("")
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        try:
            options = self.find_options()
            suggest = not self._suggested

            def read():
                # In a thread: all which is slow, and nothing of the window
                needs_fs, is_time = False, False
                try:
                    content = _readers.read_file(self.path, **options)
                except ValueError:
                    if "fs" in options or "time_column" in options:
                        raise
                    # Show the data also before the sampling rate is known
                    content = _readers.read_file(self.path, fs=1., **options)
                    needs_fs = True
                    is_time = suggest and self._is_time(content.data)
                if is_time:  # It is read again with the time
                    return content, needs_fs, is_time, []
                return content, needs_fs, is_time, check_data(
                    content.data, content.names, spikes=[
                        i for i, kind in enumerate(content.kinds)
                        if kind != "input"])
            content, needs_fs, is_time, found = self._run(read)
        except ValueError as error:
            self.summary.setText("")
            self.warnings.setText("")
            self.show_message(str(error))
            return None
        data = content.data
        if needs_fs and suggest and len(data) > 1 and data.shape[1] > 2:
            self._suggested = True  # Only once, the user may remove it
        if is_time:
            self.time_column.setText("1")
            return self._update_preview()
        self._read = options
        if needs_fs:
            self.summary.setText("<b>{0} channels, {1} samples</b>".format(
                *data.shape))
            self.show_message(
                "Give the sampling rate, or the column with the time")
        else:
            self.summary.setText(
                "<b>{0} channels, {1} samples at {2:.6g} Hz, {3:.5g} s</b>"
                .format(*data.shape, content.fs, data.shape[1]/content.fs))
        warnings = content.warnings + found
        self.warnings.setText("\n".join(warnings))
        self.warnings.setVisible(bool(warnings))
        rows = min(data.shape[1], 50)
        self.table.setRowCount(rows)
        self.table.setColumnCount(len(data))
        self.table.setHorizontalHeaderLabels([
            "{0} [{1}]".format(name, unit) if unit else name
            for name, unit in zip(content.names, content.units)])
        for i in range(rows):
            for j in range(len(data)):
                self.table.setItem(i, j, QTableWidgetItem(
                    "{0:.6g}".format(data[j, i])))
        return content

    def make_command(self):
        options = self.find_options()
        if options != self._read:  # Raises if it is wrong
            self._run(lambda: _readers.read_file(self.path, **options))
        embed = None if self.embed.isChecked() else False
        if self.others:
            paths = [os.path.abspath(x) for x in [self.path] + self.others]
            folder = os.path.dirname(paths[0])
            if all(os.path.dirname(x) == folder for x in paths):
                return format_call(
                    "project.load_recordings",
                    [os.path.basename(x) for x in paths],
                    folder=Code(format_path(folder)), embed=embed, **options)
            return format_call(
                "project.load_recordings",
                [x.replace("\\", "/") for x in paths], embed=embed,
                **options)
        name = self.name.text().strip()
        if not name:
            raise ValueError("Give the recording a name")
        if name in self._names:
            raise ValueError(
                "There is another recording named {0!r}".format(name))
        default = os.path.splitext(os.path.basename(self.path))[0]
        return format_call(
            "project.load_recording", Code(format_path(self.path)),
            name=None if name == default else name,
            embed=embed, **options)


class IdentificationDialog(FormDialog):
    """Form for a new identification, or to change one

    Arguments
    ---------
    project : Project
    recording : Optional[str]
        Name of the recording to start with
    identification : Optional[Identification]
        The one to change
    defaults : Optional[dict]
        The settings "method", "first_order", "last_order", "order_step" and
        "block_rows" to start with
    """
    def __init__(self, project, recording=None, identification=None,
                 defaults=None, parent=None):
        super().__init__(
            "New identification" if identification is None
            else "Change identification", parent)
        self._project, self._old = project, identification
        defaults = defaults or {}
        # Limits of the stability which differ from those of strid, in %
        self._tolerances = {
            key: value/100 for key, value in (
                defaults.get("stability") or {}).items()
            if abs(value/100 - TOLERANCES[key]) > 1e-12}
        self.setMinimumWidth(560)
        old = identification
        top = QWidget()  # A widget, for the height of the wrapped hints
        form = QFormLayout(top)
        form.setContentsMargins(0, 0, 0, 0)
        self.form.addWidget(top)
        self.recording = QComboBox()
        self.recording.addItems(list(project.recordings))
        self.recording.setCurrentText(
            old.recording if old is not None else recording or "")
        self.recording.setToolTip("The recording to identify the modes from")
        self.method = QComboBox()
        for name, method in METHODS.items():
            self.method.addItem(method.title, name)
        self.method.setCurrentIndex(max(self.method.findData(
            old.method if old is not None
            else defaults.get("method", "ssi-cov")), 0))
        self.name = QLineEdit(old.name if old is not None else "")
        self.name.setToolTip("Name of the identification in the project")
        form.addRow("Recording", self.recording)
        form.addRow("Method", self.method)
        self.method_doc = make_hint("")
        form.addRow("", self.method_doc)
        form.addRow("Name", self.name)

        orders = old.orders if old is not None else None
        step = defaults.get("order_step", 2)
        if orders is not None and len(orders) > 1:
            step = orders[1] - orders[0]
        self.first = QLineEdit(str(orders[0] if orders else defaults.get(
            "first_order", 2)))
        self.last = QLineEdit(str(orders[-1] if orders else defaults.get(
            "last_order", 60)))
        self.step = QLineEdit(str(step))
        row = QHBoxLayout()
        for text, field in (("from", self.first), ("to", self.last),
                            ("step", self.step)):
            row.addWidget(QLabel(text))
            row.addWidget(field)
        form.addRow("Model orders", row)
        self.orders_doc = make_hint(
            "The model order is the number of poles. Each mode needs two, "
            "and noise needs more, so use several times the number of modes "
            "you expect. The stabilization diagram shows the poles of all "
            "the orders.")
        form.addRow("", self.orders_doc)

        self._block_rows = defaults.get("block_rows", 20)
        self._suggested = ""  # The name which was filled in
        self._forms = {}
        self.parameters = QWidget()
        self._parameters_layout = QVBoxLayout(self.parameters)
        self._parameters_layout.setContentsMargins(0, 0, 0, 0)
        group = QGroupBox("Parameters of the method")
        QVBoxLayout(group).addWidget(self.parameters)
        self.form.addWidget(group)

        group = QGroupBox("Reference channels")
        layout = QVBoxLayout(group)
        self.references = QListWidget()
        self.references.setMaximumHeight(130)
        self.references.setFlow(QListWidget.Flow.LeftToRight)
        self.references.setWrapping(True)
        self.references.setResizeMode(QListWidget.ResizeMode.Adjust)
        layout.addWidget(self.references)
        layout.addWidget(make_hint(
            "The outputs are correlated with the references. A few sensors "
            "which move in all of the modes are enough, and make the "
            "identification faster. All outputs are used as references when "
            "none is ticked."))
        self.form.addWidget(group)
        self.info = make_hint("")
        self.form.addWidget(self.info)
        self.run = QCheckBox("Run the identification now")
        self.run.setChecked(True)
        self.run.setToolTip("It runs in the background, and the "
                            "stabilization diagram is shown when it is ready")
        self.form.addWidget(self.run)

        self.recording.currentTextChanged.connect(
            lambda _: self._on_recording())
        self.method.currentIndexChanged.connect(lambda _: self._on_method())
        self._on_method()
        self._on_recording()

    def _find_name(self):
        method = self.method.currentData()
        names = self._project.identifications
        number, candidate = 2, method
        while candidate in names:
            candidate = "{0}-{1}".format(method, number)
            number += 1
        return candidate

    def _on_method(self):
        name = self.method.currentData()
        method = METHODS[name]
        self.method_doc.setText(method.doc)
        for form in self._forms.values():
            form.hide()
        if name not in self._forms:
            values = dict(method.defaults)
            if "block_rows" in values:
                values["block_rows"] = self._block_rows
            if self._old is not None and self._old.method == name:
                values = dict(self._old.parameters)
            self._forms[name] = ParameterForm(method.parameters, values)
            self._parameters_layout.addWidget(self._forms[name])
        self._forms[name].show()
        if self._old is None and self.name.text().strip() in (
                "", self._suggested):
            self._suggested = self._find_name()
            self.name.setText(self._suggested)
        self._update_info()
        self.fit()

    def _on_recording(self):
        recording = self._project.recordings.get(
            self.recording.currentText())
        self.references.clear()
        if recording is None:
            return
        outputs = recording.find_indices("output")
        chosen = None if self._old is None else self._old.references
        for i in outputs:
            channel = recording.channels[i]
            item = QListWidgetItem(channel.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = (channel.reference if chosen is None
                       else channel.name in chosen)
            item.setCheckState(Qt.CheckState.Checked if checked
                               else Qt.CheckState.Unchecked)
            self.references.addItem(item)
        self._update_info()

    def _update_info(self):
        recording = self._project.recordings.get(
            self.recording.currentText())
        if recording is None:
            self.info.setText("")
            return
        method = METHODS[self.method.currentData()]
        try:
            data, fs = recording.process()
        except ValueError as error:
            self.info.setText(str(error))
            return
        outputs = len(recording.find_indices("output"))
        inputs = len(recording.find_indices("input"))
        text = ("{0} has {1} outputs and {2} inputs, with {3} samples at "
                "{4:g} Hz after preprocessing. Modes up to {5:g} Hz can be "
                "identified.".format(recording.name, outputs, inputs,
                                     data.shape[1], fs, fs/2))
        if method.uses_input and inputs == 0:
            text += (" This method needs measured inputs: set the kind of "
                     "the load channels to input in the table of channels.")
        self.info.setText(text)

    def find_references(self):
        """Names of the ticked references, None if they are as the default"""
        recording = self._project.recordings[self.recording.currentText()]
        names = [self.references.item(i).text()
                 for i in range(self.references.count())
                 if self.references.item(i).checkState()
                 == Qt.CheckState.Checked]
        marked = [recording.channels[i].name
                  for i in recording.find_indices("output")
                  if recording.channels[i].reference]
        return None if names == marked else names

    def make_command(self):
        if not self._project.recordings:
            raise ValueError("Import data first, there are no recordings")
        name = self.name.text().strip()
        if not name:
            raise ValueError("Give the identification a name")
        if name in self._project.identifications and (
                self._old is None or name != self._old.name):
            raise ValueError(
                "There is another identification named {0!r}".format(name))
        first, last, step = (
            parse_number(field.text(), int, name=text) for field, text in (
                (self.first, "The first order"), (self.last, "The last order"),
                (self.step, "The step of the orders")))
        if first < 1 or last < first or step < 1:
            raise ValueError("The orders must be from 1 and up, with the "
                             "first before the last")
        method = self.method.currentData()
        values = self._forms[method].values
        defaults = METHODS[method].defaults
        changed = {k: v for k, v in values.items() if v != defaults[k]}
        references = self.find_references()
        if references == []:
            references = None
        orders = "range({0}, {1}{2})".format(
            first, last+1, "" if step == 1 else ", {0}".format(step))
        # Checks the values, and the references against the recording
        item = Identification(name, self.recording.currentText(), method,
                              range(first, last+1, step), references,
                              **changed)
        recording = self._project.recordings[item.recording]
        num_references = len(recording.find_indices("output"))
        if references is not None:
            num_references = len(references)
        elif recording.find_references() is not None:
            num_references = len(recording.find_references())
        if "block_rows" in values and last > values[
                "block_rows"]*num_references:
            raise ValueError(
                "The highest model order can not be higher than the number "
                "of block rows times the number of references, {0} x {1} = "
                "{2}. Increase the number of block rows.".format(
                    values["block_rows"], num_references,
                    values["block_rows"]*num_references))
        if METHODS[method].uses_input and not recording.find_indices("input"):
            raise ValueError(
                "{0} needs measured inputs. Set the kind of the load "
                "channels to input in the table of channels.".format(
                    METHODS[method].title))
        commands = []
        if self._old is not None and self._old.name != name:
            commands.append(format_call(
                "project.rename_identification", self._old.name, name))
        commands.append(format_call(
            "project.add_identification", name, item.recording,
            method=method, orders=Code(orders), references=references,
            **changed))
        if self._old is None and self._tolerances:
            commands.append(format_call(
                "project.set_tolerances", name, **self._tolerances))
        if self.run.isChecked():
            commands.append(format_call("gui.run", name))
        return "\n".join(commands)
