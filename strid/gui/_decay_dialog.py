# -*- coding: utf-8 -*-
"""Dialog which finds frequency and damping from a free decay"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit)
from . import _figures
from ._code import format_call
from ._forms import FormDialog, make_hint, parse_number
from ._panels import FigurePanel
from ._project import ProjectError


class DecayPanel(FigurePanel):
    """Figure of a free decay and its fitted envelope"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.decay = None
        self.text = "Choose the part of the recording with the free decay"
        self.add_figure_buttons()

    def draw(self):
        if self.decay is None:
            return _figures.draw_message(self.figure, self.text)
        return _figures.draw_decay(self.figure, self.decay)


class DecayDialog(FormDialog):
    """Frequency and damping ratio of a mode from a free decay

    Arguments
    ---------
    project : Project
    recording : str
        Name of the recording
    channel : Optional[str]
        Name of the channel which is chosen at first
    limits : Optional[tuple]
        Start and stop (s) of the part which is used at first, e.g. the
        part which is shown in the time series
    """
    def __init__(self, project, recording, channel=None, limits=None,
                 parent=None):
        super().__init__("Damping from free decay", parent)
        self.resize(820, 600)
        self.fits_content = False
        self._project, self._recording = project, recording
        item = project.recordings[recording]
        self.form.addWidget(make_hint(
            "A free decay is the response after the loading has stopped, "
            "e.g. after a release, an impact or when a shaker is switched "
            "off. Choose the part of the recording {0} after the loading "
            "has stopped. If "
            "the decay has several modes, give a frequency band around one "
            "of them. The data after the preprocessing is used.".format(
                recording)))
        row = QHBoxLayout()
        self.channel = QComboBox()
        self.channel.addItems(
            [x.name for x in item.channels if x.enabled] or item.names)
        if channel is not None:
            self.channel.setCurrentText(channel)
        self.channel.setToolTip("The channel with the decay")
        self.channel.currentTextChanged.connect(lambda _: self.update_decay())
        row.addWidget(QLabel("Channel"))
        row.addWidget(self.channel)
        offset = item.time_offset
        data, fs = item.process()
        start, stop = limits or (offset, offset + (data.shape[1] - 1)/fs)
        self._fields = {}
        for key, label, value, tip in (
                ("start", "From [s]", start, "Start of the free decay, "
                 "after the loading has stopped"),
                ("stop", "To [s]", stop, "End of the part which is used"),
                ("low", "Band from [Hz]", None, "Lowest frequency of a "
                 "band-pass filter around the mode. Leave it empty to use "
                 "the signal as it is."),
                ("high", "to [Hz]", None, "Highest frequency of the "
                 "band-pass filter")):
            field = QLineEdit("" if value is None else "{0:.6g}".format(
                value))
            field.setMaximumWidth(80)
            field.setToolTip(tip)
            field.editingFinished.connect(self.update_decay)
            row.addWidget(QLabel(label))
            row.addWidget(field)
            self._fields[key] = field
        row.addStretch(1)
        self.form.addLayout(row)
        self.panel = DecayPanel()
        self.panel.failed.connect(self.show_message)
        self.form.addWidget(self.panel, 1)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Write to console")
        ok.setToolTip("Run the command which gives this result in the "
                      "console, where the result can be used further.")
        self.buttons.button(
            QDialogButtonBox.StandardButton.Cancel).setText("Close")
        self.update_decay()

    def keyPressEvent(self, event):
        # Enter in a field updates the figure, it does not close the dialog
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.update_decay()
        else:
            super().keyPressEvent(event)

    @property
    def decay(self):
        """The result which is shown, or None"""
        return self.panel.decay

    def find_arguments(self):
        """The arguments of `Project.find_decay`, from the fields"""
        fields = self._fields
        values = {
            "start": parse_number(fields["start"].text(), name="The start"),
            "stop": parse_number(fields["stop"].text(), name="The end")}
        if values["stop"] <= values["start"]:
            raise ValueError("The end must be after the start")
        low = parse_number(fields["low"].text(), optional=True,
                           name="The lowest frequency of the band")
        high = parse_number(fields["high"].text(), optional=True,
                            name="The highest frequency of the band")
        if (low is None) != (high is None):
            raise ValueError("Give both frequencies of the band, or none")
        if low is not None:
            values["band"] = (low, high)
        return values

    def update_decay(self):
        """Find the result for the values of the fields, and show it"""
        self.panel.limits = None
        try:
            self.panel.decay = self._project.find_decay(
                self._recording, self.channel.currentText(),
                **self.find_arguments())
            self.show_message("")
        except (ValueError, ProjectError) as error:
            self.panel.decay = None
            self.panel.text = str(error)
            self.show_message(str(error))
        self.panel.redraw()

    def make_command(self):
        self.update_decay()
        if self.decay is None:
            raise ValueError(self.panel.text)
        return format_call(
            "project.find_decay", self._recording,
            self.channel.currentText(), **self.find_arguments())
