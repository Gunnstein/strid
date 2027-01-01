# -*- coding: utf-8 -*-
"""Panel with the shape of a picked mode: complexity, table and 3D"""
import html
import json
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QHeaderView, QLabel, QMenu,
    QSlider, QSplitter, QTableWidget, QTableWidgetItem, QToolButton,
    QToolTip, QVBoxLayout, QWidget)
from . import _figures
from ._code import Code, format_call, format_path
from ._files import save_file
from ._forms import FormDialog, make_hint
from ._icons import get_icon
from ._model_view import ModelView, VIEWS
from ._panels import (
    FigurePanel, FlowLayout, Table, make_button, set_items)
from ._scene import Scene
from ._identify import find_mean_phase
from ._tables import TABLE_FILTERS, write_table

NORMALIZATIONS = (("Largest component is 1", "max"),
                  ("Length is 1", "unit"),
                  ("Length is 1, as real as possible", "real"),
                  ("Chosen channel is 1", "dof"))
_NO_MODEL = (
    "There is no spatial model.\n\nMake one with strid.spatial (see the "
    "examples of strid) and load it by Mode shapes > Load spatial model, "
    "or by project.set_spatial_model(model) in the console.\n\nWithout a "
    "model, the sensors are shown here when the channels have positions "
    "and directions in the table of channels.")


class SensorDialog(FormDialog):
    """Choose the channel which each sensor of the spatial model measures

    Arguments
    ---------
    project : Project
    channels : list[str]
        Names of the channels to choose from
    """
    def __init__(self, project, channels, parent=None):
        super().__init__("Channels of the sensors", parent)
        self.setMinimumWidth(460)
        model = project.spatial_model
        scene = Scene.from_model(model)
        chosen = project.sensor_channels
        self.form.addWidget(make_hint(
            "The mode shapes are given at the channels of the recording. "
            "Choose the channel which belongs to each sensor of the spatial "
            "model."))
        self.table = Table(len(model.sensors), 3)
        self.table.setHorizontalHeaderLabels(
            ["Node", "Direction", "Channel"])
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self._boxes = []
        for row, (index, direction, _) in enumerate(scene.sensors):
            x, y, z = scene.points[index]
            for column, text in enumerate((
                    "{0}  ({1:g}, {2:g}, {3:g})".format(index, x, y, z),
                    "xyz"[int(np.argmax(np.abs(direction)))])):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, column, item)
            box = QComboBox()
            box.addItems(channels)
            name = chosen[row] if chosen is not None else (
                channels[row] if row < len(channels) else "")
            if name and name not in channels:
                box.addItem(name)
            box.setCurrentText(name)
            self.table.setCellWidget(row, 2, box)
            self._boxes.append(box)
        # Room for the sensors, up to a height which fits on a screen
        self.table.setMinimumHeight(
            32 + 24*min(max(len(model.sensors), 3), 16))
        self.form.addWidget(self.table, 1)
        self._channels = channels

    def make_command(self):
        names = [box.currentText() for box in self._boxes]
        if any(not name for name in names):
            raise ValueError("Choose a channel for each sensor")
        if names == self._channels:
            return "project.set_sensor_channels()"
        return format_call("project.set_sensor_channels", names)


class ModesPanel(FigurePanel):
    """Complexity plot and table of a picked mode, and its shape in 3D

    Signals
    -------
    command_requested(str), failed(str)
    variable_requested()
        The user wants to use a spatial model from the console
    """
    variable_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.identification = self.mode = None
        self._is_chosen = False  # By the user, and not the first in the list
        self._shown = self._scene_key = None
        self.identifications = self.add_choice(
            [], "The identification, or merged modes or other modes to "
            "compare with", self._on_identification)
        self.modes = self.add_choice([], "The picked mode", self._on_mode)
        self.controls.addWidget(QLabel("Scale"))
        self.normalization = QComboBox()
        for text, value in NORMALIZATIONS:
            self.normalization.addItem(text, value)
        self.add_control(
            self.normalization, "How the mode shapes are scaled in the "
            "table, the figures and the files. A mode shape has no natural "
            "length or phase.")
        self.channel = self.add_choice(
            [], "The channel which is 1", lambda _: self._on_normalization())
        self.normalization.currentIndexChanged.connect(
            lambda _: self._on_normalization())
        self.controls.addStretch(1)
        self.controls.addWidget(make_button(
            "Save figure...", "Save the complexity plot as a PNG, SVG or "
            "PDF file.", self.save_figure, "save"))

        # Table of the components, below the complexity plot
        self.table = Table(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Channel", "Amplitude", "Phase [°]", "Real", "Imaginary"])
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.summary = QLabel()
        self.summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        left = QSplitter(Qt.Orientation.Vertical)
        self.layout().removeWidget(self.canvas)
        left.addWidget(self.canvas)
        below = QWidget()
        layout = QVBoxLayout(below)
        layout.setContentsMargins(0, 0, 0, 0)
        row = self._make_row(layout)
        row.addWidget(self.summary)
        row.addWidget(make_button(
            "Save table...", "Save the mode shape as a CSV or Excel file.",
            self.save_table, "save"))
        layout.addWidget(self.table, 1)
        left.addWidget(below)
        left.setSizes([420, 260])

        # The model in 3D
        self.view = ModelView()
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        row = self._make_row(layout)
        self.play_button = make_button(
            "Play", "Start or stop the animation of the mode shape.",
            self.toggle_animation, "play")
        row.addWidget(self.play_button)
        row.addWidget(QLabel("Amplitude"))
        self.amplitude = QSlider(Qt.Orientation.Horizontal)
        self.amplitude.setRange(0, 300)
        self.amplitude.setValue(100)
        self.amplitude.setMaximumWidth(140)
        self.amplitude.setToolTip(
            "Size of the displacements in the view. The largest "
            "displacement is a tenth of the size of the model in the "
            "middle of the slider.")
        self.amplitude.valueChanged.connect(
            lambda value: self.view.set_amplitude(value/100))
        row.addWidget(self.amplitude)
        self.directions = QComboBox()
        self.directions.addItems(list(VIEWS))
        self.directions.setToolTip("Direction to see the model from")
        self.directions.textActivated.connect(self.view.set_view)
        row.addWidget(self.directions)
        for name, text, tip in (
                ("show_sensors", "Sensors", "Show the sensors as arrows in "
                 "the direction they measure, with the names of their "
                 "channels."),
                ("show_undeformed", "Undeformed", "Show the model without "
                 "displacements in grey.")):
            box = QCheckBox(text)
            box.setChecked(True)
            box.setToolTip(tip)
            box.toggled.connect(
                lambda value, name=name: self._set_option(name, value))
            row.addWidget(box)
        row.addStretch(1)
        self.model_button = QToolButton()
        self.model_button.setText("Spatial model")
        self.model_button.setAutoRaise(True)
        self.model_button.setToolTip(
            "<b>Spatial model</b><br>Load the geometry which the mode "
            "shapes are shown on, and choose the channels of its sensors.")
        self.model_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup)
        self.model_menu = QMenu(self)
        self.model_button.setMenu(self.model_menu)
        row.addWidget(self.model_button)
        row.addWidget(make_button(
            "Save animation...", "Save one period of the vibration as a "
            "GIF, or the view as a PNG picture.", self.save_animation,
            "save"))
        layout.addWidget(self.view, 1)
        self.view.played.connect(self._on_played)

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([560, 640])
        self.layout().addWidget(splitter, 1)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion_over)
        self.canvas.mpl_connect("button_press_event", self._on_press_over)

    # The mouse in the complexity plot

    def find_component(self, event):
        """Number of the channel under the mouse, or None"""
        if self.plot is None or self.plot.table is None or (
                event.inaxes is None or len(self.figure.axes) < 2):
            return None
        rows = self.plot.table[1]
        polar, bars = self.figure.axes[:2]
        if event.inaxes is bars:
            index = int(round(event.xdata))
            return index if 0 <= index < len(rows) else None
        if event.inaxes is not polar or not rows:
            return None
        # The closest end of a line, within reach of the mouse
        points = polar.transData.transform(
            [(np.radians(row[2]), row[1]) for row in rows])
        distances = np.hypot(points[:, 0] - event.x, points[:, 1] - event.y)
        index = int(np.argmin(distances))
        return index if distances[index] < 12*self.figure.dpi/100 else None

    def describe_component(self, index):
        name, amplitude, phase = self.plot.table[1][index][:3]
        return "{0}: amplitude {1:.4f}, phase {2:z.1f}°".format(
            name, amplitude, phase)

    def _on_motion_over(self, event):
        index = self.find_component(event)
        if index is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(QCursor.pos(), self.describe_component(index),
                              self.canvas)

    def _on_press_over(self, event):
        # A click on a component selects its channel in the table
        index = self.find_component(event)
        if index is not None and event.button == 1:
            self.table.selectRow(index)

    def _on_selection(self):
        """Mark the sensor of the selected channel in the 3D view"""
        rows = {index.row() for index in self.table.selectedIndexes()}
        name = None
        if len(rows) == 1 and self.table.item(min(rows), 0) is not None:
            name = self.table.item(min(rows), 0).text()
        if name != self.view.marked:
            self.view.marked = name
            self.view.update()

    @staticmethod
    def _make_row(layout):
        row = FlowLayout()
        layout.addLayout(row)
        return row

    def _set_option(self, name, value):
        setattr(self.view, name, value)
        self.view.update()

    # What is shown

    def _find(self):
        """The picked mode or None, its channels and their sensors"""
        name, project = self.identification, self.project
        if project is None or (name not in project.identifications
                               and name not in project.references):
            return None, [], []
        picked, channels, sensors = project.find_picked(name)
        return (next((x for x in picked if x.name == self.mode), None),
                channels, sensors)

    def _on_identification(self, name):
        self.identification, self._is_chosen = name, True
        self.update_content(self.project)

    def _on_mode(self, name):
        self.mode = name
        self.update_content(self.project)

    def _on_normalization(self):
        method = self.normalization.currentData()
        self.channel.setVisible(method == "dof")
        project = self.project
        if project is None or self.normalization.signalsBlocked():
            return
        channel = self.channel.currentText() if method == "dof" else None
        if method == "dof" and not channel:
            return
        if (method, channel) != (project.normalization["method"],
                                 project.normalization["channel"]):
            self.command_requested.emit(format_call(
                "project.set_normalization", method, channel=channel))

    def update_content(self, project, identification=None, mode=None):
        """Show a project, and one of its picked modes"""
        self.project = project
        names = [] if project is None else [
            key for key, item in project.identifications.items()
            if item.picked] + list(project.references)
        if identification is not None:
            self.identification, self._is_chosen = identification, True
        if self.identification not in names or not self._is_chosen:
            # The identified modes come before modes which are read or merged
            self.identification = names[0] if names else None
            self._is_chosen = False
        set_items(self.identifications, names, self.identification)
        modes = [] if self.identification is None else [
            x.name for x in project.find_picked(self.identification)[0]]
        if mode is not None:
            self.mode = mode
        if self.mode not in modes:
            self.mode = modes[0] if modes else None
        set_items(self.modes, modes, self.mode)
        picked, channels, sensors = self._find()
        self.normalization.blockSignals(True)
        self.channel.blockSignals(True)
        normalization = getattr(project, "normalization", None) or {
            "method": "max", "channel": None}
        self.normalization.setCurrentIndex(max(self.normalization.findData(
            normalization["method"]), 0))
        set_items(self.channel, channels, normalization["channel"])
        self.channel.setVisible(normalization["method"] == "dof")
        self.normalization.blockSignals(False)
        self.channel.blockSignals(False)
        self._update_menu()
        state = None
        if project is not None:
            state = (id(project), id(project.spatial_model),
                     json.dumps([project.normalization,
                                 project.sensor_channels]),
                     None if picked is None else json.dumps(
                         [self.identification, picked.to_dict(), channels]),
                     self._describe_sensors(sensors),
                     self._describe_merge(picked))
        if state == self._shown:
            return
        self._shown = state
        self._update_view(picked, channels, sensors)
        self.redraw()

    def _describe_merge(self, picked):
        """What may be wrong with a merged mode, or an empty text"""
        reference = self.project.references.get(self.identification)
        if picked is None or reference is None or not reference.parts:
            return ""
        if self.project.is_outdated(self.identification):
            return ("The picked modes were changed after they were merged. "
                    "Merge them again to update.")
        return "".join(x + "." for x in self.project.check_merge(
            reference.parts) if x.startswith(picked.name + " may "))

    def _describe_sensors(self, sensors):
        """Positions of the sensors, which are shown without a model"""
        if self.project.spatial_model is not None:
            return None
        return json.dumps([None if c is None else (
            c.name, c.position, c.direction) for c in sensors])

    def _update_view(self, picked, channels, sensors):
        """Make the scene of the 3D view"""
        project = self.project
        message, scene, shape = _NO_MODEL, None, None
        try:
            if project is None:
                pass
            elif project.spatial_model is not None:
                key = (id(project.spatial_model),
                       json.dumps(project.sensor_channels))
                if key != self._scene_key or self.view.scene is None:
                    names = project.sensor_channels
                    if names is None and len(channels) == len(
                            project.spatial_model.sensors):
                        names = channels
                    scene = Scene.from_model(project.spatial_model, names)
                    self._scene_key = key
                else:
                    scene = self.view.scene
                if picked is not None:
                    shape = project.find_sensor_shape(
                        self.identification, picked.name)
            elif channels:
                self._scene_key = None
                scene = Scene.from_channels(sensors)
                if scene is not None and picked is not None:
                    shape = project.find_shape(
                        self.identification, picked.name)[0]
            if scene is not None:
                scene.set_shape(shape)
        except Exception as error:  # E.g. channels which do not fit
            if scene is not None:
                scene.set_shape(None)
            self.failed.emit(str(error))
            message = str(error)
        was_playing = self.view.is_playing
        self.view.set_scene(scene, message)
        if was_playing:
            self.view.play()

    def _update_menu(self):
        menu, project = self.model_menu, self.project
        menu.clear()
        has_model = getattr(project, "spatial_model", None) is not None
        menu.addAction("Load from file...", self.load_spatial_model)
        menu.addAction("Use a variable of the console...",
                       self.variable_requested.emit)
        menu.addSeparator()
        for text, function in (
                ("Channels of the sensors...", self.open_sensor_dialog),
                ("Save as JSON...", self.save_spatial_model),
                ("Remove", lambda: self.command_requested.emit(
                    "project.remove_spatial_model()"))):
            menu.addAction(text, function).setEnabled(has_model)

    def draw(self):
        picked = self._find()[0]
        rows = {index.row() for index in self.table.selectedIndexes()}
        self.table.setRowCount(0)
        self.summary.setText("")
        if picked is None:
            return _figures.draw_message(
                self.figure, "Pick a mode in the stabilization diagram to "
                "see its shape")
        shape, channels = self.project.find_shape(
            self.identification, picked.name)
        mode = picked.mode
        with np.errstate(divide="ignore", invalid="ignore"):
            self.summary.setText(
                "<b>{0}</b>: {1:.4f} Hz, ξ {2:.3f} %, MPC {3:.1f} %, "
                "MP {4:z.1f}°, MPD {5:.1f}°".format(
                    picked.name, mode.f, 100*mode.xi, 100*mode.mpc,
                    np.degrees(find_mean_phase(mode.v)),
                    np.degrees(mode.mpd)))
        warning = self._describe_merge(picked)
        if warning:
            self.summary.setText(
                self.summary.text() + "<br>" + html.escape(warning))
        plot = _figures.draw_complexity(
            self.figure, shape, channels, "{0}, {1:.3f} Hz".format(
                picked.name, mode.f))
        headers, rows = plot.table
        self.table.setRowCount(len(rows))
        for i, (name, *values) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(name))
            for j, (value, style) in enumerate(zip(
                    values, ("{0:z.4f}", "{0:z.1f}", "{0:z.4f}", "{0:z.4f}"))):
                cell = QTableWidgetItem(style.format(value))
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j + 1, cell)
        if len(rows) == 1 and min(rows) < self.table.rowCount():
            self.table.selectRow(min(rows))  # The same channel as before
        return plot

    # Actions

    def _on_played(self, playing):
        self.play_button.setIcon(get_icon(
            "pause" if playing else "play", self.play_button.palette()))

    def toggle_animation(self):
        if self.view.is_playing:
            self.view.pause()
        else:
            self.view.play()

    def save_table(self):
        if self.plot is None or self.plot.table is None:
            return
        headers, rows = self.plot.table
        save_file(self, "Save mode shape", TABLE_FILTERS,
                  lambda path: write_table(path, headers, rows))

    def save_animation(self):
        if self.view.scene is None:
            return

        def save(path):
            if path.lower().endswith(".gif"):
                self.view.save_animation(path)
            else:
                self.view.save_picture(path)
        save_file(self, "Save animation",
                  "Animation (*.gif);;Picture (*.png)", save)

    def load_spatial_model(self, path=None):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load spatial model", "",
                "Spatial model (*.json);;Pickle (*.pkl *.pickle *.p);;"
                "All files (*)")
        if not path:
            return
        try:
            with open(path, "rb") as file:
                is_json = file.read(1) in (b"{", b"[", b" ", b"\n", b"\xef")
        except OSError as error:
            self.failed.emit(str(error))
            return
        if is_json:
            self.command_requested.emit(format_call(
                "project.load_spatial_model", Code(format_path(path))))
            return
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.warning(
            self, "Load spatial model",
            "This file is not JSON, and is opened as a pickle.\n\nA pickle "
            "can run any code on your computer when it is opened. Only "
            "open it if you made it yourself, or trust where it comes "
            "from.\n\nThe safe format is JSON: save the model by "
            "model.save(\"model.json\") in Python, or by Spatial model > "
            "Save as JSON here after it is loaded.\n\nOpen the pickle?",
            buttons.Open | buttons.Cancel, buttons.Cancel)
        if answer == buttons.Open:
            self.command_requested.emit(format_call(
                "project.load_spatial_model", Code(format_path(path)),
                allow_pickle=True))

    def save_spatial_model(self):
        save_file(self, "Save spatial model", "Spatial model (*.json)",
                  lambda path: self.command_requested.emit(format_call(
                      "project.save_spatial_model",
                      Code(format_path(path)))))

    def open_sensor_dialog(self):
        project = self.project
        if project is None or project.spatial_model is None:
            return
        channels = self._find()[1]
        if not channels and project.recordings:
            recording = next(iter(project.recordings.values()))
            channels = [recording.channels[i].name
                        for i in recording.find_indices("output")]
        dialog = SensorDialog(project, channels, self)
        if dialog.exec() and dialog.command:
            self.command_requested.emit(dialog.command)
