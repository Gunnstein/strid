# -*- coding: utf-8 -*-
"""Layout, recent files and the log file in the main window"""
from ._text_dialog import show_text_file
from PySide6.QtCore import QByteArray
import os

# Change it when the panels are changed, a saved layout is then not used
LAYOUT_VERSION = 2  # Raised when the panels are changed


class ConfigActions(object):
    """The part of MainWindow which uses the Config and the ProgramLog"""
    def show_log(self):
        path = self.log.path
        if path is None or not os.path.exists(path):
            self.set_notice(self.log.problem or "There is no log file")
            return
        show_text_file(path, "Log file of strid", self)

    # Layout

    def restore_layout(self):
        """Use the layout of the last session, returns False if there is none"""
        window = self.config.state["window"]
        geometry, layout = (QByteArray.fromBase64(window[name].encode())
                            for name in ("geometry", "layout"))
        if not layout.isEmpty():
            self._restored = self.restoreState(layout, LAYOUT_VERSION)
        return not geometry.isEmpty() and self.restoreGeometry(geometry)

    def reset_layout(self):
        """Place the panels as they are the first time"""
        self.restoreState(self._first_layout, LAYOUT_VERSION)

    def _save_layout(self):
        self.config.state["window"] = {
            "geometry": bytes(self.saveGeometry().toBase64()).decode(),
            "layout": bytes(
                self.saveState(LAYOUT_VERSION).toBase64()).decode()}
        self.config.save_state()

    # Recent files

    def fill_recent(self, menu):
        """Make the content of the menu with recent files"""
        menu.clear()
        for path in self.config.find_recent():
            text = "{0}  ({1})".format(
                os.path.basename(path), os.path.dirname(path))
            menu.addAction(text.replace("&", "&&"), (
                lambda path=path: self.open_file(path)))
        if menu.isEmpty():
            menu.addAction("None").setEnabled(False)

    def _remember_project(self):
        """The project may be opened or saved from the console"""
        path = getattr(self.project, "path", None)
        if path != self._project_path:
            self._project_path = path
            if path is not None and os.path.exists(path):
                self.config.add_recent(path)
