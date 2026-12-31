# -*- coding: utf-8 -*-
"""Panel which compares the picked modes with modes from another source"""
import json
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHeaderView, QLabel, QLineEdit, QSlider,
    QSplitter, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout,
    QWidget)
from . import _figures
from ._code import Code, format_call, format_path
from ._compare import HEADERS
from ._files import save_file
from ._forms import FormDialog, make_hint, parse_number
from ._icons import get_icon
from ._model_view import ModelView, VIEWS
from ._panels import (
    FigurePanel, FlowLayout, Table, make_button, set_items)
from ._scene import Scene
from ._tables import TABLE_FILTERS, write_table

_NOT_USED = "(not compared)"
_TABLE = ["Mode", "f [Hz]", "Reference", "f ref. [Hz]", "Δf [%]", "ξ [%]",
          "ξ ref. [%]", "Δξ [%-pt.]", "MAC"]
_TIPS = (
    "Identified mode", "Its natural frequency",
    "The mode of the reference which fits it best",
    "Natural frequency of the mode of the reference",
    "Difference of the frequencies, in percent of the reference",
    "Damping ratio of the identified mode",
    "Damping ratio of the mode of the reference, if it is given",
    "Difference of the damping ratios, in percentage points",
    "Modal assurance criterion between the mode shapes at the compared "
    "channels: 1 for the same shape, 0 for no correlation")


class ReferenceChannelDialog(FormDialog):
    """Choose which channels of a reference and the project belong together

    Arguments
    ---------
    reference : Reference
    channels : list[str]
        Names of the channels of the identified modes
    """
    def __init__(self, reference, channels, parent=None):
        super().__init__("Channels of {0}".format(reference.name), parent)
        self.resize(520, 480)
        self.fits_content = False
        self._reference, self._channels = reference, list(channels)
        self.form.addWidget(make_hint(
            "The mode shapes are compared at the channels which belong "
            "together. Use the sign −1 for a sensor which points the other "
            "way, and the scale for another unit."))
        self.table = Table(len(reference.channels), 4)
        self.table.setHorizontalHeaderLabels(
            ["Channel of the reference", "Channel of the project", "Sign",
             "Scale"])
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for column in (2, 3):
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents)
        self._rows = []
        for row, name in enumerate(reference.channels):
            item = QTableWidgetItem(name)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, item)
            mapping = reference.mapping[name]
            target = QComboBox()
            target.addItems([_NOT_USED] + list(channels))
            # A channel which the project does not have is not compared
            target.setCurrentText(mapping["channel"] if mapping["channel"]
                                  in channels else _NOT_USED)
            sign = QComboBox()
            sign.addItems(["+1", "−1"])
            sign.setCurrentIndex(0 if mapping["sign"] > 0 else 1)
            scale = QLineEdit("{0:g}".format(mapping["scale"]))
            for column, widget in enumerate((target, sign, scale)):
                self.table.setCellWidget(row, column + 1, widget)
            self._rows.append((name, target, sign, scale))
        self.form.addWidget(self.table, 1)

    def make_command(self):
        commands = []
        for name, target, sign, scale in self._rows:
            old = self._reference.mapping[name]
            new = {
                "channel": None if target.currentText() == _NOT_USED
                else target.currentText(),
                "sign": 1 if sign.currentIndex() == 0 else -1,
                "scale": parse_number(scale.text(), name="The scale of "
                                      "{0}".format(name))}
            if not new["scale"] > 0:
                raise ValueError("The scale of {0} must be positive".format(
                    name))
            changed = {key: value for key, value in new.items()
                       if value != old[key]}
            if new["channel"] is None and old["channel"] not in self._channels:
                changed.pop("channel", None)
            if not changed:
                continue
            if "channel" in changed:
                changed["target"] = changed.pop("channel") or ""
            commands.append(format_call(
                "project.set_reference_channel", self._reference.name, name,
                **changed))
        return "\n".join(commands)


class ComparePanel(FigurePanel):
    """MAC matrix and table of paired modes, and the pair in 3D

    Signals
    -------
    command_requested(str), failed(str)
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.identification = self.reference = None
        self.comparison = None
        self._shown = self._scene_key = None
        self.identifications = self.add_choice(
            [], "The identification with the picked modes",
            self._on_identification)
        self.controls.addWidget(QLabel("with"))
        self.references = self.add_choice(
            [], "What to compare with: modes from a file, or the picked "
            "modes of another identification", self._on_reference)
        self.controls.addWidget(make_button(
            "Load modes...", "Read modes to compare with from a JSON or "
            "CSV file, e.g. from a finite element model. The formats are "
            "described in the guide.", self.load_reference, "open"))
        self.channels_button = make_button(
            "Channels...", "Choose which channels of the reference and "
            "the project belong together, with sign and scale.",
            self.open_channel_dialog, "edit")
        self.controls.addWidget(self.channels_button)
        self.remove_button = make_button(
            "Remove", "Remove the reference from the project.",
            self.remove_reference, "remove")
        self.controls.addWidget(self.remove_button)
        self.controls.addWidget(make_button(
            "Save figure...", "Save the MAC matrix as a PNG, SVG or PDF "
            "file.", self.save_figure, "save"))

        self.table = Table(0, len(_TABLE))
        self.table.setHorizontalHeaderLabels(_TABLE)
        for column, tip in enumerate(_TIPS):
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._update_view)
        self.status = make_hint("")
        left = QSplitter(Qt.Orientation.Vertical)
        self.layout().removeWidget(self.canvas)
        left.addWidget(self.canvas)
        below = QWidget()
        layout = QVBoxLayout(below)
        layout.setContentsMargins(0, 0, 0, 0)
        row = FlowLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("<b>Paired modes</b>"))
        row.addWidget(make_button(
            "Save table...", "Save the table of the paired modes as a CSV "
            "or Excel file.", self.save_table, "save"))
        layout.addWidget(self.table, 1)
        layout.addWidget(self.status)
        left.addWidget(below)
        left.setSizes([380, 300])

        self.view = ModelView()
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        row = FlowLayout()
        layout.addLayout(row)
        self.play_button = make_button(
            "Play", "Start or stop the animation of the pair of modes "
            "which is selected in the table.", self.toggle_animation,
            "play")
        row.addWidget(self.play_button)
        row.addWidget(QLabel("Amplitude"))
        self.amplitude = QSlider(Qt.Orientation.Horizontal)
        self.amplitude.setRange(0, 300)
        self.amplitude.setValue(100)
        self.amplitude.setMaximumWidth(140)
        self.amplitude.valueChanged.connect(
            lambda value: self.view.set_amplitude(value/100))
        row.addWidget(self.amplitude)
        self.directions = QComboBox()
        self.directions.addItems(list(VIEWS))
        self.directions.setToolTip("Direction to see the model from")
        self.directions.textActivated.connect(self.view.set_view)
        row.addWidget(self.directions)
        layout.addWidget(self.view, 1)
        self.view.played.connect(lambda playing: self.play_button.setIcon(
            get_icon("pause" if playing else "play",
                     self.play_button.palette())))
        self.view.show_names = False
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([700, 460])
        self.layout().addWidget(splitter, 1)
        self.canvas.mpl_connect("motion_notify_event", self._on_cell_motion)
        self.canvas.mpl_connect("button_press_event", self._on_cell_press)

    # The mouse in the MAC matrix

    def find_cell(self, event):
        """Row and column of the MAC matrix under the mouse, or None"""
        comparison = self.comparison
        if comparison is None or event.inaxes is None or (
                not self.figure.axes or event.inaxes is not
                self.figure.axes[0]):
            return None
        i, j = int(round(event.ydata)), int(round(event.xdata))
        rows, columns = comparison.mac.shape
        return (i, j) if 0 <= i < rows and 0 <= j < columns else None

    def describe_cell(self, cell):
        i, j = cell
        comparison = self.comparison
        return "{0} and {1}: MAC {2:.3f}".format(
            comparison.names[i], comparison.reference_names[j],
            comparison.mac[i, j])

    def _on_cell_motion(self, event):
        cell = self.find_cell(event)
        if cell is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(QCursor.pos(), self.describe_cell(cell),
                              self.canvas)

    def _on_cell_press(self, event):
        # A click on a cell selects the pair of its identified mode
        cell = self.find_cell(event)
        if cell is None or event.button != 1:
            return
        for row, (i, _) in enumerate(self.comparison.pairs):
            if i == cell[0]:
                self.table.selectRow(row)
                break

    # What is shown

    def _on_identification(self, name):
        self.identification = name
        self.update_content(self.project)

    def _on_reference(self, name):
        self.reference = name
        self.update_content(self.project)

    def update_content(self, project, identification=None, reference=None):
        """Show a project, and one of its comparisons"""
        self.project = project
        names = [] if project is None else [
            key for key, item in project.identifications.items()
            if item.picked]
        if identification is not None:
            self.identification = identification
        if self.identification not in names:
            self.identification = names[0] if names else None
        set_items(self.identifications, names, self.identification)
        others = [] if project is None else list(project.references) + [
            name for name in names if name != self.identification]
        if reference is not None:
            self.reference = reference
        if self.reference not in others:
            self.reference = others[0] if others else None
        set_items(self.references, others, self.reference)
        is_file = project is not None and self.reference in project.references
        self.channels_button.setEnabled(is_file)
        self.remove_button.setEnabled(is_file)
        state = None
        if project is not None:
            content = json.loads(project._dump()[0])
            state = (id(project), id(project.spatial_model),
                     self.identification, self.reference, json.dumps([
                         content["identifications"], content["references"],
                         content["normalization"],
                         content["sensor_channels"],
                         [[(c["name"], c["position"], c["direction"])
                           for c in r["channels"]]
                          for r in content["recordings"]]]))
        if state == self._shown:
            return
        self._shown = state
        self.redraw()

    def draw(self):
        self.comparison = None
        self.table.setRowCount(0)
        self.status.setText("")
        project = self.project
        if project is None or self.identification is None:
            self._update_view()
            return _figures.draw_message(
                self.figure, "Pick modes in the stabilization diagram to "
                "compare them")
        if self.reference is None:
            self._update_view()
            return _figures.draw_message(
                self.figure, "Load modes to compare with by Load modes, or "
                "pick modes in another identification.\n\nThe file is JSON "
                "or CSV with name, frequency, damping and the mode shape of "
                "each mode, see the guide.")
        try:
            comparison = project.compare(self.identification, self.reference)
        except ValueError as error:
            self._update_view()
            self.status.setText(str(error))
            return _figures.draw_message(self.figure, str(error))
        self.comparison = comparison
        rows = comparison.rows
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        styles = ("{0}", "{0:.4f}", "{0}", "{0:.4f}", "{0:+z.2f}", "{0:.3f}",
                  "{0:.3f}", "{0:+z.3f}", "{0:.3f}")
        for i, row in enumerate(rows):
            for j, (value, style) in enumerate(zip(row, styles)):
                cell = QTableWidgetItem(
                    "" if value is None else style.format(value))
                if j not in (0, 2):
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, cell)
        if rows:
            self.table.selectRow(0)
        self.table.blockSignals(False)
        self.status.setText(
            "Compared at {0} channels: {1}. Select a row to see the two "
            "mode shapes together.".format(len(comparison.channels), ", ".join(
                a if a == b else "{0} = {1}".format(a, b)
                for a, b in comparison.channels[:12])
                + (" ..." if len(comparison.channels) > 12 else "")))
        self._update_view()
        return _figures.draw_mac(
            self.figure, comparison, "{0} (rows) and {1} (columns)".format(
                self.identification, self.reference))

    def _find_pair(self):
        """Indices of the modes of the selected row, or None"""
        rows = {index.row() for index in self.table.selectedIndexes()}
        if self.comparison is None or len(rows) != 1:
            return None
        row = rows.pop()
        return self.comparison.pairs[row] if row < len(
            self.comparison.pairs) else None

    def _update_view(self):
        """Show the selected pair of modes in 3D"""
        project, pair = self.project, self._find_pair()
        scene, message = None, (
            "The two mode shapes of the selected row are shown here on the "
            "spatial model, see the panel Mode shapes.")
        try:
            item = None if project is None else project.identifications.get(
                self.identification)
            channels = []
            if item is not None and item.result is not None:
                channels = list(item.result.channels)
            if project is None or item is None:
                pass
            elif project.spatial_model is not None:
                scene = Scene.from_model(project.spatial_model)
            else:
                recording = project.recordings.get(item.recording)
                by_name = {} if recording is None else {
                    c.name: c for c in recording.channels}
                scene = Scene.from_channels(
                    [by_name.get(name) for name in channels])
            if scene is not None and pair is not None:
                comparison = self.comparison
                i, j = pair
                shape, _ = project.find_shape(item.name, comparison.names[i])
                # The reference at the compared channels, scaled to the
                # identified mode, and zero at the other channels
                indices = [channels.index(a) for a, _ in comparison.channels]
                with np.errstate(divide="ignore", invalid="ignore"):
                    factor = np.vdot(comparison.reference_shapes[j],
                                     shape[indices])/np.vdot(
                        comparison.reference_shapes[j],
                        comparison.reference_shapes[j])
                other = np.zeros(len(shape), dtype=complex)
                other[indices] = comparison.reference_shapes[j]*(
                    factor if np.isfinite(factor) else 1.)
                if project.spatial_model is not None:
                    shape = project.to_sensors(shape, channels)
                    other = project.to_sensors(other, channels)
                scene.set_shape(shape, other)
                self.view.labels = (
                    "{0}: {1}".format(self.identification,
                                      comparison.names[i]),
                    "{0}: {1}".format(self.reference,
                                      comparison.reference_names[j]))
        except Exception as error:  # E.g. channels which do not fit
            if scene is not None:
                scene.set_shape(None)
            message = str(error)
            self.failed.emit(message)
        was_playing = self.view.is_playing
        self.view.set_scene(scene, message)
        if was_playing:
            self.view.play()

    # Actions

    def toggle_animation(self):
        if self.view.is_playing:
            self.view.pause()
        else:
            self.view.play()

    def load_reference(self, path=None):
        from PySide6.QtWidgets import QFileDialog
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load modes", "",
                "Modes (*.json *.csv);;All files (*)")
        if path:
            before = [] if self.project is None else list(
                self.project.references)
            self.command_requested.emit(format_call(
                "project.load_reference", Code(format_path(path))))
            new = [] if self.project is None else [
                name for name in self.project.references
                if name not in before]
            if new:
                self.update_content(self.project, reference=new[-1])

    def remove_reference(self):
        if self.project is not None and (
                self.reference in self.project.references):
            self.command_requested.emit(format_call(
                "project.remove_reference", self.reference))

    def open_channel_dialog(self):
        project = self.project
        if project is None or self.reference not in project.references:
            return
        item = project.identifications.get(self.identification)
        channels = []
        if item is not None and item.result is not None:
            channels = list(item.result.channels)
        dialog = ReferenceChannelDialog(
            project.references[self.reference], channels, self)
        if dialog.exec() and dialog.command:
            self.command_requested.emit(dialog.command)

    def save_table(self):
        if self.comparison is None:
            return
        save_file(self, "Save paired modes", TABLE_FILTERS,
                  lambda path: write_table(path, HEADERS,
                                           self.comparison.rows))
