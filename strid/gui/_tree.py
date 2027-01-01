# -*- coding: utf-8 -*-
"""Tree with the recordings, identifications and picked modes of a project"""
import json
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QInputDialog, QMenu, QTreeWidget, QTreeWidgetItem
from ._code import format_call
from ._colors import get_color
from ._preprocess import STEPS

_ROLE = Qt.ItemDataRole.UserRole


def _get_brush(kind):
    return QBrush(QColor(get_color(kind)))


class ProjectTree(QTreeWidget):
    """Shows what the project has, and chooses what the panels show

    Signals
    -------
    recording_chosen(str), identification_chosen(str)
        The name of the item which was clicked
    mode_chosen(str, str)
        Names of the identification, or the reference, and the mode
    command_requested(str)
        Python code to run in the console
    identification_requested(str)
        Open the form for a new identification of a recording
    edit_requested(str)
        Open the form of an identification
    run_requested(str)
        Run an identification
    """
    recording_chosen = Signal(str)
    identification_chosen = Signal(str)
    mode_chosen = Signal(str, str)
    command_requested = Signal(str)
    identification_requested = Signal(str)
    edit_requested = Signal(str)
    run_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setMinimumWidth(220)
        self._project = None
        self._shown = None
        self._collapsed = set()
        self.itemClicked.connect(self._on_clicked)
        self.itemDoubleClicked.connect(self._on_double_clicked)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu)
        self.itemCollapsed.connect(
            lambda item: self._collapsed.add(self._key(item)))
        self.itemExpanded.connect(
            lambda item: self._collapsed.discard(self._key(item)))

    @staticmethod
    def _key(item):
        return json.dumps(item.data(0, _ROLE))

    def sizeHint(self):
        return QSize(250, 400)  # Narrow beside the other panels

    def focus(self):
        self.setFocus()

    def update_content(self, project, running=()):
        """Show the project

        Arguments
        ---------
        project : Optional[Project]
        running : list[str]
            Names of the identifications which are running
        """
        self._project = project
        if project is None:
            self._shown = None
            self.clear()
            return
        state = (id(project), project._dump()[0], tuple(running), tuple(
            id(x.result) for x in project.identifications.values()))
        if state == self._shown:
            return
        self._shown = state
        current = self.currentItem()
        current = None if current is None else self._key(current)
        self.blockSignals(True)
        self.clear()
        group = self._add(None, "Recordings", ("group", "recordings"))
        group.setToolTip(0, "The measurements. Add them by File > Import "
                         "data, or project.add_recording in the console.")
        for recording in project.recordings.values():
            samples = recording.data.shape[1]
            item = self._add(group, recording.name,
                             ("recording", recording.name))
            item.setToolTip(0, "{0} channels, {1} samples at {2:g} Hz, "
                            "{3:.4g} s".format(len(recording.channels),
                                               samples, recording.fs,
                                               recording.duration))
            if recording.check():
                item.setForeground(0, _get_brush("warning"))
                item.setToolTip(0, item.toolTip(0) + "\n" + "\n".join(
                    recording.check()))
            for number, step in enumerate(recording.steps):
                child = self._add(item, step.describe(),
                                  ("step", recording.name, number))
                child.setToolTip(0, STEPS[step.kind].doc)
                if not step.enabled:
                    child.setForeground(0, _get_brush("inactive"))
                    child.setText(0, step.describe() + " (off)")
        group = self._add(None, "Identifications",
                          ("group", "identifications"))
        group.setToolTip(0, "Each identification is one method with its "
                         "settings, and has its own picked modes.")
        for name, x in project.identifications.items():
            recording = project.recordings.get(x.recording)
            if name in running:
                status = "running"
            elif x.result is None:
                status = "not run"
            elif recording is not None and x.is_outdated(recording):
                status = "outdated"
            else:
                status = "{0} modes".format(len(x.picked))
            item = self._add(group, "{0}  ({1})".format(name, status),
                             ("identification", name))
            item.setToolTip(0, "{0} of {1}, orders {2}".format(
                x.title, x.recording, x.describe_orders()))
            if status in ("not run", "outdated"):
                item.setForeground(0, _get_brush("warning"))
            for picked in x.picked:
                self._add(item, "{0}   {1:.3f} Hz   {2:.2f} %".format(
                    picked.name, picked.mode.f, picked.mode.xi*100),
                    ("mode", name, picked.name))
        if project.references:
            group = self._add(None, "Reference modes",
                              ("group", "references"))
            group.setToolTip(0, "Modes which are merged from several "
                             "recordings, or read from files.")
        for name, x in project.references.items():
            status = "{0} modes".format(len(x.modes))
            item = self._add(group, name, ("reference", name))
            item.setToolTip(0, "Merged from {0}".format(", ".join(x.parts))
                            if x.parts else x.source or "")
            if project.is_outdated(name):
                status = "outdated"
                item.setForeground(0, _get_brush("warning"))
                item.setToolTip(0, item.toolTip(0) + "\nThe picked modes "
                                "were changed after they were merged")
            item.setText(0, "{0}  ({1})".format(name, status))
            for mode_name, mode in zip(x.names, x.modes):
                text = "{0}   {1:.3f} Hz".format(mode_name, mode.f)
                if mode.xi > 1e-9:  # Most models have no damping
                    text += "   {0:.2f} %".format(mode.xi*100)
                self._add(item, text, ("reference mode", name, mode_name))
        self.expandAll()
        for item in self._all_items():
            key = self._key(item)
            if key in self._collapsed:
                item.setExpanded(False)
            if key == current:
                self.setCurrentItem(item)
        self.blockSignals(False)

    def _add(self, parent, text, data):
        item = QTreeWidgetItem([text])
        item.setData(0, _ROLE, list(data))
        if parent is None:
            self.addTopLevelItem(item)
            font = item.font(0)
            font.setBold(True)
            item.setFont(0, font)
        else:
            parent.addChild(item)
        return item

    def _all_items(self):
        stack = [self.topLevelItem(i)
                 for i in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack += [item.child(i) for i in range(item.childCount())]

    def find_item(self, *data):
        """The item with this data, e.g. ("recording", name), or None"""
        return next((item for item in self._all_items()
                     if item.data(0, _ROLE) == list(data)), None)

    def _on_clicked(self, item):
        kind, *names = item.data(0, _ROLE)
        if kind in ("recording", "step"):
            self.recording_chosen.emit(names[0])
        elif kind == "identification":
            self.identification_chosen.emit(names[0])
        elif kind in ("mode", "reference mode"):
            self.mode_chosen.emit(*names)
        elif kind == "reference":
            self.mode_chosen.emit(
                names[0], self._project.references[names[0]].names[0])

    def _on_double_clicked(self, item):
        kind, *names = item.data(0, _ROLE)
        if kind == "identification":
            self.edit_requested.emit(names[0])

    def _rename(self, kind, name):
        new, accepted = QInputDialog.getText(
            self, "Rename", "New name of {0}".format(name), text=name)
        new = new.strip()
        if accepted and new and new != name:
            self.command_requested.emit(format_call(
                "project.rename_" + kind, name, new))

    def keyPressEvent(self, event):
        """Enter shows the item as a click does, Delete removes it and F2
        gives it a new name, as its menu does"""
        texts = {Qt.Key.Key_Delete: "Remove", Qt.Key.Key_F2: "Rename..."}
        item = self.currentItem()
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (
                item is not None):
            # Not by itemActivated, which Enter does not give on macOS
            self._on_clicked(item)
            return
        if event.key() in texts and item is not None and (
                not event.modifiers()):
            menu = self._make_menu(item)
            for action in ([] if menu is None else menu.actions()):
                if action.text() == texts[event.key()]:
                    action.trigger()
                    break
            if menu is not None:
                menu.deleteLater()
            return
        super().keyPressEvent(event)

    def _open_menu(self, position):
        item = self.itemAt(position)
        menu = None if item is None else self._make_menu(item)
        if menu is not None:
            menu.exec(self.viewport().mapToGlobal(position))

    def _make_menu(self, item):
        """What can be done with an item, None if nothing"""
        kind, *names = item.data(0, _ROLE)
        menu = QMenu(self)
        run = self.command_requested.emit
        if kind == "recording":
            name = names[0]
            menu.addAction("New identification...",
                           lambda: self.identification_requested.emit(name))
            steps = menu.addMenu("Add preprocessing step")
            for key, description in STEPS.items():
                if not description.parameters:
                    steps.addAction(description.title, lambda key=key: run(
                        format_call("project.add_step", name, key)))
            if len(self._project.recordings) > 1:
                menu.addAction("Copy steps to all recordings", lambda: run(
                    format_call("project.copy_steps", name)))
                menu.addAction("Copy channels to all recordings", lambda: run(
                    format_call("project.copy_channels", name)))
            menu.addSeparator()
            menu.addAction("Rename...",
                           lambda: self._rename("recording", name))
            menu.addAction("Remove", lambda: run(format_call(
                "project.remove_recording", name)))
        elif kind == "step":
            name, number = names
            step = self._project.recordings[name].steps[number]
            menu.addAction(
                "Switch on" if not step.enabled else "Switch off",
                lambda: run(format_call("project.set_step", name, number,
                                        enabled=not step.enabled)))
            menu.addAction("Remove", lambda: run(format_call(
                "project.remove_step", name, number)))
        elif kind == "identification":
            name = names[0]
            menu.addAction("Run", lambda: self.run_requested.emit(name))
            menu.addAction("Change...",
                           lambda: self.edit_requested.emit(name))
            menu.addAction("Copy to all recordings", lambda: run(
                format_call("project.copy_identification", name)))
            menu.addAction("Pick the same modes in the others", lambda: run(
                format_call("project.pick_same", name)))
            menu.addSeparator()
            menu.addAction("Rename...",
                           lambda: self._rename("identification", name))
            menu.addAction("Remove all picked modes", lambda: run(
                format_call("project.unpick_all", name)))
            menu.addAction("Remove", lambda: run(format_call(
                "project.remove_identification", name)))
        elif kind == "mode":
            name, mode = names
            menu.addAction("Remove", lambda: run(format_call(
                "project.unpick", name, mode)))
        elif kind == "reference":
            name = names[0]
            parts = self._project.references[name].parts
            if parts:
                menu.addAction("Merge again", lambda: run(format_call(
                    "project.merge_modes", name, parts)))
            menu.addAction("Rename...",
                           lambda: self._rename("reference", name))
            menu.addAction("Remove", lambda: run(format_call(
                "project.remove_reference", name)))
        else:
            return None
        return menu
