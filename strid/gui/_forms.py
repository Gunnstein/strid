# -*- coding: utf-8 -*-
"""Forms for the parameters of preprocessing steps and methods"""
from PySide6.QtCore import QLocale, QSize, QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QLabel, QLayout, QLineEdit, QSizePolicy, QVBoxLayout,
    QWidget)
from ._colors import get_color


def get_hint_style():
    return "color: {0}; font-size: 11px;".format(get_color("hint"))


class Hint(QLabel):
    """A small grey text which explains a field

    The lines are wrapped. The label tells the layouts the height of its
    lines at the width it has, since the layouts of forms do not handle
    widgets where the height depends on the width.
    """
    def __init__(self, text=""):
        super().__init__(text)
        self._height = 0
        self.setWordWrap(True)
        self.setStyleSheet(get_hint_style())
        self.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,
                           QSizePolicy.Policy.Fixed)

    def _fit(self):
        height = max(super().heightForWidth(max(self.width(), 120)), 0)
        if not self.text():
            height = 0
        if height != self._height:
            self._height = height
            self.updateGeometry()

    def hasHeightForWidth(self):
        return False

    def sizeHint(self):
        return QSize(240, self._height)

    def minimumSizeHint(self):
        return QSize(120, self._height)

    def setText(self, text):
        super().setText(text)
        self._fit()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class NumberBox(QDoubleSpinBox):
    """Field for a number, where the decimal mark is a point or a comma

    The value is the same on every computer: a comma is never a separator
    of thousands, as it is in the spin box of Qt in some languages.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setGroupSeparatorShown(False)

    def validate(self, text, position):
        return super().validate(text.replace(",", "."), position)

    def valueFromText(self, text):
        return super().valueFromText(text.replace(",", "."))


def make_hint(text):
    """A small grey text which explains a field"""
    return Hint(text)


def parse_number(text, kind=float, optional=False, name="The value"):
    """The number in a text field

    The decimal mark is a point or a comma. Raises a ValueError with a
    message for the user if it is not a finite number.
    """
    typed = text.strip()
    if typed == "":
        if optional:
            return None
        raise ValueError("{0} is missing".format(name))
    try:
        value = float(typed.replace(",", "."))
        if not -float("inf") < value < float("inf"):  # Also nan
            raise ValueError
        if kind is int:
            if value != int(value):
                raise ValueError
            return int(value)
        return value
    except ValueError:
        raise ValueError("{0} must be {1}, not {2!r}".format(
            name, "a whole number" if kind is int else "a number",
            typed)) from None


def parse_integers(text, name="The value"):
    """A list of whole numbers separated by commas or spaces, or None"""
    parts = text.replace(",", " ").split()
    if not parts:
        return None
    return [parse_number(part, int, name=name) for part in parts]


class ParameterForm(QWidget):
    """Fields for a list of parameters, each with an explanation

    Arguments
    ---------
    parameters : list[Parameter]
        See strid.gui._preprocess.Parameter
    values : Optional[dict]
        The values to start with, by default the default values

    Properties
    ----------
    values : dict
        The values in the fields. A ValueError with a message for the user
        is raised if a field is not valid.
    """
    def __init__(self, parameters, values=None, parent=None):
        super().__init__(parent)
        self._parameters = parameters
        self._fields = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        values = values or {}
        for p in parameters:
            value = values.get(p.name, p.default)
            if p.choices is not None:
                field = QComboBox()
                for choice in p.choices:
                    field.addItem(str(choice), choice)
                field.setCurrentIndex(max(field.findData(value), 0))
            elif isinstance(p.default, bool):
                field = QCheckBox()
                field.setChecked(bool(value))
            else:
                if isinstance(value, (list, tuple)):
                    text = ", ".join(map(str, value))
                else:
                    text = "" if value is None else "{0:g}".format(
                        value) if isinstance(value, float) else str(value)
                field = QLineEdit(text)
                if p.optional:
                    field.setPlaceholderText("(empty)")
            field.setToolTip(p.doc)
            self._fields[p.name] = field
            layout.addRow(p.label, field)
            layout.addRow("", make_hint(p.doc))

    def field(self, name):
        return self._fields[name]

    @property
    def values(self):
        out = {}
        for p in self._parameters:
            field = self._fields[p.name]
            if p.choices is not None:
                out[p.name] = field.currentData()
            elif isinstance(p.default, bool):
                out[p.name] = field.isChecked()
            elif p.name == "channels":
                out[p.name] = parse_integers(field.text(), p.label)
            else:
                kind = int if isinstance(p.default, int) else float
                out[p.name] = parse_number(
                    field.text(), kind, p.optional, p.label)
        return out


class FormDialog(QDialog):
    """Dialog with fields, which shows what is wrong instead of closing

    The subclasses add their fields to `self.form` (a QVBoxLayout) and
    implement `make_command`, which returns the Python code to run or raises
    a ValueError with a message for the user.

    Properties
    ----------
    command : str
        The code, after the dialog is accepted
    """
    def __init__(self, title, parent=None):
        super().__init__(parent, windowTitle=title)
        self.command = ""
        self.fits_content = True  # False to keep the height which is set
        layout = QVBoxLayout(self)
        self.form = QVBoxLayout()
        layout.addLayout(self.form)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet(
            "color: {0};".format(get_color("error")))
        self.message.hide()
        layout.addWidget(self.message)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def make_command(self):
        raise NotImplementedError

    def showEvent(self, event):
        super().showEvent(event)
        # Twice, the hints find their heights after the first layout
        QTimer.singleShot(0, self._fit)
        QTimer.singleShot(50, self._fit)

    def _fit(self):
        """Make room for the wrapped lines of the hints"""
        # The forms do not notice that the hints have got new heights
        for layout in self.findChildren(QLayout):
            layout.invalidate()
        self.layout().activate()
        height = self.minimumSizeHint().height()
        if height > self.height() or self.fits_content:
            self.resize(self.width(), height)

    def show_message(self, text):
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def accept(self):
        try:
            self.command = self.make_command()
        except (ValueError, KeyError) as error:
            self.show_message(str(error).strip("'\""))
            return
        self.show_message("")
        super().accept()
