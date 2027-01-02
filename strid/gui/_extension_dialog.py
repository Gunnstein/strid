# -*- coding: utf-8 -*-
"""Window with the extensions, where others are installed by the console"""
import logging
import os
import tempfile
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout)
from . import _extension_list as ext
from ._extension_list import ExtensionError
from ._extensions import is_off

logger = logging.getLogger("strid.gui")
_WRONG = QBrush(QColor("#c0392b"))
_START = ("Select an extension to install it or to read about it. Others are "
          "found by From a folder, e.g. in the unpacked zip file of a "
          "repository.")
_OFF = ("The program was started without extensions, by --no-extensions. "
        "Start it again without this to use them.")
_QUESTION = """Install {name} {version} from {folder}?

{requires}An extension is a program, and can do everything you can do on \
this computer, also read, change and send your files. strid can not check \
that it is safe or that its results are right. Only install it if you trust \
who you got it from.

The window does not respond until it is finished."""


class ExtensionDialog(QDialog):
    """The extensions which are installed, and those which can be

    Arguments
    ---------
    window : MainWindow
    """
    def __init__(self, window):
        super().__init__(window, windowTitle="Extensions")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(820, 420)
        self.window_ = window
        self.sources, self.rows, self._running = [], [], None
        self.tree = QTreeWidget(rootIsDecorated=False)
        self.tree.setHeaderLabels(
            ["Extension", "Version", "State", "Description"])
        self.tree.setAlternatingRowColors(True)
        for column, width in enumerate((150, 80, 120)):
            self.tree.setColumnWidth(column, width)
        self.tree.currentItemChanged.connect(lambda *_: self._show_row())
        self.text = QLabel(_START, wordWrap=True)
        # It may have text from an extension
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setMinimumHeight(70)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.install_button = QPushButton("&Install...", enabled=False)
        self.install_button.setToolTip(
            "Install the selected extension from its folder. The program "
            "asks first, and for the folder if it is not known.")
        self.install_button.setMinimumWidth(130)  # For both of its texts
        self.install_button.clicked.connect(self.install)
        self.folder_button = QPushButton("From a &folder...")
        self.folder_button.setToolTip(
            "Choose a folder with an extension, or with several of them, "
            "such as the unpacked zip file of a repository")
        self.folder_button.clicked.connect(lambda: self.choose_folder())
        self.restart_button = QPushButton("&Restart strid")
        self.restart_button.setToolTip(
            "Close the program and start it again, to use what was "
            "installed. It asks to save the project first.")
        self.restart_button.clicked.connect(window.restart)
        close = QPushButton("&Close")
        close.clicked.connect(self.close)
        for button in (self.install_button, self.folder_button,
                       self.restart_button, close):
            button.setAutoDefault(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.install_button)
        buttons.addWidget(self.folder_button)
        buttons.addStretch(1)
        buttons.addWidget(self.restart_button)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.text)
        layout.addLayout(buttons)
        folder = ext.find_standard_folder()
        if folder is not None:
            self.sources = ext.find_sources(folder)
        self.update_list()
        if is_off():
            self.text.setText(_OFF)

    @property
    def row(self):
        """The one which is selected, or None"""
        index = self.tree.indexOfTopLevelItem(self.tree.currentItem())
        return self.rows[index] if index >= 0 else None

    def update_list(self, name=None):
        """Show the present state, and select an extension"""
        states = self.window_.extension_states
        self.tree.blockSignals(True)  # Until the rows are the same again
        self.tree.clear()
        self.rows = ext.list_extensions(
            states, self.sources, self.window_.new_extensions)
        for row in self.rows:
            item = QTreeWidgetItem(self.tree, [
                ext.to_title(row.name), row.version, row.state,
                row.description])
            item.setToolTip(3, row.description)
            if row.state == ext.FAILED:
                item.setForeground(2, _WRONG)
            if name is not None and ext.to_key(row.name) == ext.to_key(name):
                self.tree.setCurrentItem(item)
        self.tree.blockSignals(False)
        self.restart_button.setVisible(bool(self.window_.new_extensions))
        self._show_row()

    def _show_row(self):
        row = self.row
        self.install_button.setEnabled(
            row is not None and self._running is None)
        self.install_button.setText(
            "&Install..." if row is None or row.state == ext.MISSING
            else "&Install again...")
        if row is None:
            return
        if row.problem:
            text = row.problem + "\nFile > Show log file has the whole error."
        elif row.state == ext.NEW:
            text = "It is installed, and is used after a restart."
        elif row.source is None and row.state == ext.MISSING:
            text = "{0}\nInstall asks for its folder, or for the folder of " \
                   "strid, which has it in extensions.".format(
                       row.description)
        elif row.source is None:
            text = row.description
        else:
            text = "{0}\nVersion {1} is in {2}".format(
                row.description, row.source.version or "?", row.source.folder)
        # Also when a row is selected, which macOS does when the window opens
        self.text.setText(text + ("\n" + _OFF if is_off() else ""))

    def choose_folder(self, name=None):
        """Browse to a folder, and install what is in it

        Arguments
        ---------
        name : Optional[str]
            The extension to install. Otherwise, it is the one in the folder,
            and the user chooses from the list if there are several.
        """
        folder = QFileDialog.getExistingDirectory(
            self, "Folder with an extension, or several" if name is None
            else "Folder with the extension " + ext.to_title(name))
        if not folder:
            return
        found = {ext.to_key(x.name): x for x in ext.find_sources(folder)}
        if not found:
            self.tree.setCurrentItem(None)
            self.text.setText("There is no extension of strid in {0}, or in "
                              "the folders below it.".format(folder))
            return
        self.sources = [x for x in self.sources
                        if ext.to_key(x.name) not in found] + [*found.values()]
        if name is not None and ext.to_key(name) not in found:
            self.update_list(name)
            self.text.setText("{0} is not in {1}. It has {2}.".format(
                ext.to_title(name), folder, ", ".join(
                    map(ext.to_title, found))))
            return
        self.update_list(name or next(iter(found)))
        if name is not None or len(found) == 1:
            self.install()

    def install(self):
        """Ask, and run the command in the console"""
        row = self.row
        if row is None or self._running is not None:
            return
        if row.source is None:
            self.choose_folder(row.name)
            return
        source, obstacle = row.source, ext.find_obstacle()
        if obstacle:
            self.text.setText(obstacle + ".")
            return
        folder = tempfile.TemporaryDirectory(prefix="strid-")
        path = os.path.join(folder.name, "constraints.txt")
        try:
            with open(path, "w", encoding="utf-8") as file:
                file.write(ext.make_constraints(source))
            command = ext.make_command(source, path)
        except ExtensionError as error:
            folder.cleanup()
            self.text.setText("{0}.".format(error))
            return
        buttons = QMessageBox.StandardButton
        if QMessageBox.question(
                self, "Install an extension", _QUESTION.format(
                    name=source.name, version=source.version,
                    folder=source.folder, requires=(
                        "It requires {0}. What is missing is downloaded from "
                        "PyPI.\n\n".format(", ".join(source.requires))
                        if source.requires else "")),
                buttons.Yes | buttons.Cancel,
                buttons.Cancel) != buttons.Yes:
            folder.cleanup()
            return
        logger.info("Install the extension %s %s from %s", source.name,
                    source.version, source.folder)
        self._running = source, folder, ext.find_stamp(source.name)
        self.install_button.setEnabled(False)
        self.text.setText("Installs {0}, see the console.".format(source.name))
        self.text.repaint()
        self.window_.console.run_recorded(command, self._on_finished)

    def _on_finished(self, output, failed):
        (source, folder, stamp), self._running = self._running, None
        folder.cleanup()
        new = ext.find_stamp(source.name)
        if new is None or new == stamp:
            logger.warning("The extension %s was not installed:\n%s",
                           source.name, output)
            self.update_list(source.name)
            self.text.setText("{0} was not installed, and nothing is changed. "
                              "The console tells why.".format(source.name))
            return
        self.window_.new_extensions.add(ext.to_key(source.name))
        problem = ext.check_installed(source.name)
        self.update_list(source.name)
        if problem:
            logger.warning("The extension %s: %s", source.name, problem)
            self.text.setText(
                "{0} is installed, but can not be used: {1}\nRemove it by "
                "this command in the console: {2}".format(
                    source.name, problem, ext.make_removal(source.name)))
