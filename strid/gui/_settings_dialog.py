# -*- coding: utf-8 -*-
"""Dialog for the settings which are kept between the sessions"""
from PySide6.QtWidgets import QLabel, QScrollArea, QTabWidget, QVBoxLayout, \
    QWidget
from ._config import BACKGROUNDS, LEVELS
from ._forms import FormDialog, ParameterForm
from ._identify import METHODS
from ._preprocess import Parameter

# The fields by section of strid.gui._config.DEFAULTS
SECTIONS = (
    ("data", "Data", [
        Parameter("embed", True, "Keep the data in the project",
                  "Default choice when data is imported: the measurements "
                  "are saved inside the project file, otherwise the project "
                  "reads the data file again each time it is opened.")]),
    ("spectra", "Spectra", [
        Parameter("nperseg", 2048, "Segment length",
                  "Number of samples in each segment of the spectra "
                  "(Welch's method). Longer segments give a finer frequency "
                  "resolution but more noise.",
                  choices=[2**n for n in range(7, 16)]),
        Parameter("background", "Singular values", "Behind the "
                  "stabilization diagram", "The spectrum which is drawn "
                  "behind the poles.", choices=list(BACKGROUNDS))]),
    ("identification", "Identification", [
        Parameter("method", "ssi-cov", "Method",
                  "The method which a new identification starts with: " +
                  ", ".join("{0} ({1})".format(key, method.title)
                            for key, method in METHODS.items()) + ".",
                  choices=list(METHODS)),
        Parameter("first_order", 2, "First model order", "Lowest model "
                  "order of a new identification."),
        Parameter("last_order", 60, "Last model order", "Highest model "
                  "order of a new identification."),
        Parameter("order_step", 2, "Step of the model orders", "The modes "
                  "of a structure come in pairs of poles, a step of 2 adds "
                  "one mode for each order."),
        Parameter("block_rows", 30, "Block rows", "Number of block rows "
                  "of the subspace methods in a new identification.")]),
    ("stability", "Stability", [
        Parameter("frequency", 1., "Frequency [%]", "A pole of a new "
                  "identification is stable when its frequency differs less "
                  "than this from a pole of the model order below."),
        Parameter("damping", 5., "Damping [%]", "The same for the damping "
                  "ratio."),
        Parameter("mac", 2., "MAC [%]", "The same for the mode shape: 1 "
                  "minus the modal assurance criterion.")]),
    ("recovery", "Recovery", [
        Parameter("enabled", True, "Save a recovery copy",
                  "A copy of a project with changes is saved at intervals, "
                  "and offered the next time if the program stopped "
                  "without warning."),
        Parameter("interval", 120, "Interval [s]", "Time between the "
                  "copies.")]),
    ("log", "Log", [
        Parameter("level", "INFO", "Level", "The least important messages "
                  "which are written to the log file. DEBUG gives the "
                  "most.", choices=list(LEVELS))]),
)


class SettingsDialog(FormDialog):
    """Change the settings of a Config

    The settings are changed and saved when the dialog is accepted. Nothing
    here changes the result of a project which exists.
    """
    def __init__(self, config, parent=None):
        super().__init__("Settings", parent)
        self.resize(560, 520)
        self.fits_content = False
        self._config = config
        self._forms = {}
        tabs = QTabWidget()
        for section, title, parameters in SECTIONS:
            form = ParameterForm(parameters, config.settings[section])
            self._forms[section] = form
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.addWidget(form)
            layout.addStretch(1)
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QScrollArea.Shape.NoFrame)
            area.setWidget(page)
            tabs.addTab(area, title)
        self.form.addWidget(tabs, 1)
        note = QLabel("The settings are saved in {0}".format(
            config.get_path() if config.directory else "this session only"))
        note.setWordWrap(True)
        note.setStyleSheet("color: #666666; font-size: 11px;")
        self.form.addWidget(note)

    def make_command(self):
        values = {section: form.values
                  for section, form in self._forms.items()}
        checks = (
            (values["spectra"]["nperseg"] >= 16, "The segment length must "
             "be at least 16"),
            (1 <= values["identification"]["first_order"]
             <= values["identification"]["last_order"], "The first model "
             "order must be at least 1, and not above the last"),
            (values["identification"]["order_step"] >= 1, "The step of the "
             "model orders must be at least 1"),
            (values["identification"]["block_rows"] >= 2, "The number of "
             "block rows must be at least 2"),
            (all(x > 0 for x in values["stability"].values()), "The limits "
             "of the stability must be positive"),
            (values["recovery"]["interval"] >= 10, "The interval of the "
             "recovery must be at least 10 s"))
        for is_valid, message in checks:
            if not is_valid:
                raise ValueError(message)
        for section, items in values.items():
            self._config.settings[section].update(items)
        self._config.save_settings()
        return ""
