# -*- coding: utf-8 -*-
"""Forms for the parameters of preprocessing steps and methods"""
from PySide6.QtCore import QEvent, QLocale, QPoint, QSize, QTimer, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
    QLabel, QLayout, QLineEdit, QScrollArea, QSizePolicy, QVBoxLayout,
    QWidget)
from ._colors import get_color


def get_hint_style():
    return "color: {0}; font-size: 11px;".format(get_color("hint"))


def _sort_by_place(widgets, parent):
    """The widgets from the top, and from the left in each row"""
    places = {}
    for widget in widgets:
        place = widget.mapTo(parent, QPoint(0, 0))
        places[widget] = (place.y(), place.x())
    rows = []
    for widget in sorted(widgets, key=lambda x: places[x]):
        # In the row if it starts above the middle of the first in the row
        if rows and places[widget][0] < places[rows[-1][0]][0] + min(
                rows[-1][0].height(), widget.height())/2:
            rows[-1].append(widget)
        else:
            rows.append([widget])
    return [x for row in rows for x in sorted(row, key=lambda x: places[x][1])]


class WrappedLabel(QLabel):
    """A text where the lines are wrapped

    The label tells the layouts the height of its lines at the width it has,
    since the layouts of forms do not handle widgets where the height
    depends on the width.
    """
    def __init__(self, text=""):
        super().__init__(text)
        self._height = 0
        self.setWordWrap(True)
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


class Hint(WrappedLabel):
    """A small grey text which explains a field"""
    def __init__(self, text=""):
        super().__init__(text)
        self.setStyleSheet(get_hint_style())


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


class _Column(QVBoxLayout):
    """The fields of a dialog

    A scroll area gives a layout where the height depends on the width more
    height than it needs, and shows a scroll bar.
    """
    def hasHeightForWidth(self):
        return False


class FormDialog(QDialog):
    """Dialog with fields, which shows what is wrong instead of closing

    The subclasses add their fields to `self.form` (a QVBoxLayout) and
    implement `make_command`, which returns the Python code to run or raises
    a ValueError with a message for the user. The fields can be scrolled
    when the screen is too small for them, and the buttons are always seen.

    Properties
    ----------
    command : str
        The code, after the dialog is accepted
    """
    def __init__(self, title, parent=None):
        super().__init__(parent, windowTitle=title)
        self.command = ""
        self.fits_content = True  # False to keep the height which is set
        self._fitted = None  # The height which was set by `_fit`
        self._is_chosen = False  # The height, by the user or the dialog
        self._fits = 0  # Number of times `_fit` is called again
        self._passes = 0  # Number of times it was called
        self._timer = QTimer(self, singleShot=True, interval=15)
        self._timer.timeout.connect(self._fit)
        layout = QVBoxLayout(self)
        content = QWidget()
        content.setObjectName("content")
        self.form = _Column(content)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The colour of the dialog, and not that of a list
        self.scroll.viewport().setAutoFillBackground(False)
        self.scroll.setWidget(content)
        content.setAutoFillBackground(False)
        layout.addWidget(self.scroll, 1)
        # One which keeps room for all of its lines
        self.message = WrappedLabel()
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
        self._is_opened = True
        self.fit()

    def _order_focus(self):
        """The fields in the order of the form, and the rest of the dialog

        Returns the widgets which Tab goes through: the fields from the top,
        with the fields of a box together, and then the buttons.
        """
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        content = self.scroll.widget()

        def find(parent):
            return [x for x in parent.findChildren(QWidget)
                    if x.focusPolicy() & Qt.FocusPolicy.TabFocus
                    and x.isVisibleTo(self) and x.isEnabled()
                    and x.focusProxy() is None]
        fields = find(content)
        for field in fields:
            # Tab leaves a table, the arrows move between its cells
            if isinstance(field, QAbstractItemView):
                field.setTabKeyNavigation(False)
        # The fields of a method are made later than those below them, so
        # the order they were made in can not be used
        boxes = {}
        for field in fields:
            box = field.parentWidget()
            while box is not content and not isinstance(box, QGroupBox):
                box = box.parentWidget()
            boxes.setdefault(field if box is content else box, []).append(
                field)
        fields = [x for box in _sort_by_place(list(boxes), content)
                  for x in _sort_by_place(boxes[box], content)]
        buttons = [x for x in self.buttons.buttons()
                   if x.isVisibleTo(self) and x.isEnabled()]
        others = [x for x in find(self)
                  if x not in fields and x not in buttons]
        return fields + buttons + others

    def focusNextPrevChild(self, next):
        """Tab and Shift+Tab, in the order of `_order_focus`

        The order is not given to Qt by setTabOrder, which leaves Tab
        between the buttons in Qt 6.6.0.
        """
        chain = self._order_focus()
        widget = self.focusWidget()
        while widget is not None and widget is not self and (
                widget not in chain):
            widget = widget.parentWidget()
        if widget not in chain:
            return super().focusNextPrevChild(next)
        index = (chain.index(widget) + (1 if next else -1)) % len(chain)
        chain[index].setFocus(Qt.FocusReason.TabFocusReason if next
                              else Qt.FocusReason.BacktabFocusReason)
        return True

    def fit(self):
        """Adjust the height, after the fields have changed"""
        if not self.isVisible():
            return
        if self._fits == 0:
            # Now, since Qt also makes a dialog higher for new fields
            self._is_chosen = not self.fits_content or (
                self._fitted is not None and self.height() != self._fitted)
        # Several times, the hints find their heights after a layout
        self._fits, self._passes = 3, 0
        self._timer.start(0)

    def _find_room(self):
        """The largest height of the dialog on its screen"""
        frame = self.frameGeometry().height() - self.height()
        return self.screen().availableGeometry().height() - frame

    def _fit(self):
        """Make room for the fields and the wrapped lines of the hints"""
        content, before = self.scroll.widget(), self.height()
        # A wheel over a list or a number scrolls, and changes no value
        for kind in (QComboBox, QAbstractSpinBox):
            for field in content.findChildren(kind):
                field.installEventFilter(self)
        # The forms do not notice that the hints have got new heights
        for layout in self.findChildren(QLayout):
            layout.invalidate()
        self.scroll.setMinimumHeight(1)
        self.layout().activate()
        size, room = content.minimumSizeHint(), self._find_room()
        others = self.minimumSizeHint().height() - 1
        self.scroll.setMinimumHeight(
            max(min(size.height(), room - others), 1))
        self.scroll.setMinimumWidth(size.width())
        self.layout().activate()
        height = self.minimumSizeHint().height()
        if self._is_chosen:
            height = max(height, self.height())
        self.resize(self.width(), min(height, room))
        if not self._is_chosen:
            self._fitted = self.height()
        self._move_inside()
        self._passes += 1
        if self.height() == before:
            self._fits -= 1
        if self._fits > 0 and self._passes < 20 and self.isVisible():
            self._timer.start(15)
        else:
            self._fits = 0
            # Now the fields are in their places
            fields = self._order_focus()
            if getattr(self, "_is_opened", False):
                self._is_opened = False
                # Start in the first field which can be changed
                fields = [x for x in fields if not (
                    hasattr(x, "isReadOnly") and x.isReadOnly())] or fields
                if fields:
                    fields[0].setFocus(Qt.FocusReason.OtherFocusReason)

    def _move_inside(self):
        """Keep the buttons on the screen"""
        screen, frame = self.screen().availableGeometry(), self.frameGeometry()
        y = max(min(frame.y(), screen.bottom() + 1 - frame.height()),
                screen.y())
        if y != frame.y():
            self.move(frame.x(), y)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Wheel:
            area = watched.parent()
            while area is not None and area is not self:
                if isinstance(area, QScrollArea) and (
                        area.verticalScrollBar().maximum() > 0):
                    QApplication.sendEvent(area.verticalScrollBar(), event)
                    return True
                area = area.parent()
        return super().eventFilter(watched, event)

    def show_message(self, text):
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self.fit()

    def accept(self):
        try:
            self.command = self.make_command()
        except (ValueError, KeyError) as error:
            self.show_message(str(error).strip("'\""))
            return
        self.show_message("")
        super().accept()
