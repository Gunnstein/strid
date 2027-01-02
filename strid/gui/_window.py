# -*- coding: utf-8 -*-
"""The main window"""
from ._colors import get_color
from ._commands import Commands
from ._compare_panel import ComparePanel
from ._tracking_panel import MergeDialog, TrackingPanel
from ._config import Config
from ._config_actions import ConfigActions, LAYOUT_VERSION
from ._code import Code, format_call, format_path
from ._console import Console
from ._data_panel import DataPanel
from ._dialogs import IdentificationDialog, ImportDialog
from ._files import choose_file
from ._guide import URL as GUIDE_URL, build_guide
from ._icon import make_icon
from ._jobs import JobList
from ._log_panel import LogPanel
from ._menus import make_menus
from ._modes_panel import ModesPanel
from ._panels import FigurePanel
from ._program_log import ProgramLog
from ._project import Project, ProjectError
from . import _readers
from ._readers import find_filters, sort_names
from ._recovery import Recovery
from ._settings_dialog import SettingsDialog
from ._stabilization import StabilizationPanel
from ._tree import ProjectTree
from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import (
    QAction, QDesktopServices, QKeySequence, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QInputDialog, QLabel,
    QMainWindow, QMenu, QMessageBox, QProgressDialog, QTabWidget, QWidget)
import logging
import numpy as np
import os
import strid

logger = logging.getLogger(__name__)
PROJECT_FILTER = "strid project (*.strid)"
MANY_RECORDINGS = 5  # The report asks which to describe if there are more


def move_focus(panel):
    """Move the keyboard into a panel

    To its `focus_target` if it has one, else to the first of its widgets
    which takes the keyboard.
    """
    target = getattr(panel, "focus_target", None)
    if target is None:
        target = next((
            x for x in panel.findChildren(QWidget)
            if x.focusPolicy() & Qt.FocusPolicy.TabFocus and x.isEnabled()
            and x.isVisibleTo(panel) and x.focusProxy() is None), panel)
    target.setFocus(Qt.FocusReason.ShortcutFocusReason)


class MainWindow(ConfigActions, QMainWindow):
    """Window which shows the variable `project` of its console

    Arguments
    ---------
    config : Optional[strid.gui._config.Config]
        Settings, nothing is remembered without it
    log : Optional[strid.gui._program_log.ProgramLog]

    Attributes
    ----------
    console : Console
        Everything which changes the project is run here
    tree, data, stabilization, log_panel
        The panels
    jobs : JobList
        The work in the background
    """
    def __init__(self, config=None, log=None):
        super().__init__()
        self.setAcceptDrops(True)
        self.config = config or Config()
        self.log = log or ProgramLog()
        self.setWindowTitle("strid")
        self.setWindowIcon(make_icon())
        self.resize(1400, 880)
        self._closed = self._shown = self._restored = False
        self._is_old_notice = False  # Was shown before the last command
        self._project_path = None  # The last one in the recent files
        self._last_project = None

        self.log_panel = LogPanel()
        self.tree = ProjectTree()
        self.data = DataPanel()
        self.stabilization = StabilizationPanel()
        self.modes = ModesPanel()
        self.compare = ComparePanel()
        self.tracking = TrackingPanel()
        self.recovery = Recovery(
            None if self.config.directory is None else os.path.join(
                self.config.directory, "recovery"))
        self._recovery_timer = QTimer(self)
        self._recovery_timer.timeout.connect(
            lambda: self.save_recovery(wait=False))
        self._apply_settings()
        self.jobs = JobList()
        # Jobs which were started before all were finished
        self._batch, self._batch_failed = 0, []
        self._refresh_timer = QTimer(self, singleShot=True)
        self._refresh_timer.timeout.connect(self.refresh)
        # See _extensions.load_extensions and _extension_dialog
        self.extension_states, self.new_extensions = {}, set()
        self.restart_requested = False
        self.console = Console({
            "project": Project(), "Project": Project, "gui": Commands(self),
            "strid": strid, "np": np})
        self.shell = self.console.shell
        self._make_docks()
        self.actions_by_name = make_menus(self)
        self._first_layout = self.saveState(LAYOUT_VERSION)

        self.notice = QLabel()
        self.notice.setStyleSheet(
            "color: {0};".format(get_color("error")))
        self.statusBar().addPermanentWidget(self.jobs)
        self.statusBar().addPermanentWidget(self.notice)
        self._connect()
        self.refresh()
        problems = self.config.problems + [self.log.problem or ""]
        if any(problems):
            self.set_notice("\n".join(problems).strip())
        self.log.on_error = self.set_notice

    @property
    def project(self):
        """The variable `project` of the console, None if it is not one"""
        project = self.shell.user_ns.get("project")
        return project if isinstance(project, Project) else None

    # Settings and recovery

    def _apply_settings(self):
        settings = self.config.settings
        self.data.nperseg = self.stabilization.nperseg = (
            settings["spectra"]["nperseg"])
        self.data.segment.setCurrentText(str(self.data.nperseg))
        self.stabilization.background.setCurrentText(
            settings["spectra"]["background"])
        logging.getLogger("strid").setLevel(settings["log"]["level"])
        self._recovery_timer.stop()
        if settings["recovery"]["enabled"]:
            self._recovery_timer.start(
                1000*max(settings["recovery"]["interval"], 10))
        else:
            self.recovery.clear()

    def open_settings(self):
        if SettingsDialog(self.config, self).exec():
            self._apply_settings()
            for panel in (self.data, self.stabilization):
                panel.redraw()

    def save_recovery(self, wait=True):
        """Save a copy of a project with changes, for `check_recovery`"""
        if self.config.settings["recovery"]["enabled"] and (
                not self.jobs.running):
            self.recovery.save(self.project, wait)

    def check_recovery(self):
        """Offer the projects which were not saved when the program stopped"""
        buttons = QMessageBox.StandardButton
        for path, info in self.recovery.find_lost():
            name = "a project which was never saved"
            if info["path"]:
                name = "the project {0}".format(os.path.basename(info["path"]))
            answer = QMessageBox.question(
                self, "Recover project",
                "The program stopped with changes which were not saved in "
                "{0}{1}. Open the recovered project?\n\nDiscard removes the "
                "recovered project.".format(name, " ({0})".format(
                    info["time"]) if info["time"] else ""),
                buttons.Open | buttons.Discard | buttons.Ignore,
                buttons.Open)
            if answer == buttons.Open and self._confirm("Recover project"):
                self.recover(path, info["path"])
                break
            if answer == buttons.Discard:
                self.recovery.discard(path)

    def recover(self, path, original=None):
        """Open a recovery file as the project of its original file"""
        try:
            project = Project.open(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Recover project", "The recovered "
                                "project can not be read: {0}".format(error))
            return
        # Not saved yet, and under the name of the original file
        project.path, project._saved = original, Project()._saved
        self.shell.user_ns["project"] = project
        # The copy is kept until there is another, the program may stop again
        if self.recovery.save(project):
            self.recovery.discard(path)
        logger.info("Recovered the project %s", original or "without a file")
        self.refresh()
        self.set_notice("The project is recovered, save it to keep it")

    # Panels

    def _make_docks(self):
        # The panels fill the window, as tabs which can be moved
        center = QWidget()
        center.setMaximumSize(0, 0)
        self.setCentralWidget(center)
        self.setDockNestingEnabled(True)
        left = Qt.DockWidgetArea.LeftDockWidgetArea
        right = Qt.DockWidgetArea.RightDockWidgetArea
        self._add_dock("Project", self.tree, left, 250, "Alt+P",
                       self.tree.focus)
        self._add_dock("Data", self.data, right, 1100, "Alt+D",
                       lambda: move_focus(self.data))
        self._add_dock("Stabilization", self.stabilization, right, 1100,
                       "Alt+S", lambda: move_focus(self.stabilization))
        self._add_dock("Mode shapes", self.modes, right, 1100, "Alt+M",
                       lambda: move_focus(self.modes))
        self._add_dock("Comparison", self.compare, right, 1100, "Alt+C",
                       lambda: move_focus(self.compare))
        self._add_dock("Tracking", self.tracking, right, 1100, "Alt+T",
                       lambda: move_focus(self.tracking))
        self._add_dock("Console", self.console, right, 1100, "Alt+X",
                       self.console.focus)
        self._add_dock("Log", self.log_panel, right, 1100, "Alt+L",
                       lambda: move_focus(self.log_panel))
        first, *others = (self.findChild(QDockWidget, name) for name in (
            "Data", "Stabilization", "Mode shapes", "Comparison", "Tracking",
            "Console", "Log"))
        for dock in others:
            self.tabifyDockWidget(first, dock)
        first.raise_()
        self.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas,
                            QTabWidget.TabPosition.North)

    def _add_dock(self, title, widget, area, size, shortcut, focus):
        """Add a panel, and a shortcut which moves the keyboard to it"""
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        if hasattr(widget, "set_in_front"):
            dock.visibilityChanged.connect(widget.set_in_front)
        self.addDockWidget(area, dock)
        self.resizeDocks([dock], [size], Qt.Orientation.Horizontal)

        def activate():
            dock.show()  # It may be closed
            dock.raise_()
            focus()
        if shortcut is not None:
            QShortcut(QKeySequence(shortcut), self, activated=activate)
        return activate

    # For extensions, see strid.gui._extensions

    def add_panel(self, title, widget, shortcut=None):
        """Add a panel as a tab beside the others

        Arguments
        ---------
        title : str
            Shown on the tab and in the menu View, it must differ from the
            titles of the other panels.
        widget : QWidget
        shortcut : Optional[str]
            Keys which show the panel, e.g. "Alt+B"

        Returns
        -------
        QDockWidget
        """
        if self.findChild(QDockWidget, title) is not None:
            raise ValueError("There is a panel named {0!r}".format(title))
        self._add_dock(title, widget,
                       Qt.DockWidgetArea.RightDockWidgetArea, 1100, shortcut,
                       lambda: move_focus(widget))
        dock = self.findChild(QDockWidget, title)
        self.tabifyDockWidget(self.findChild(QDockWidget, "Data"), dock)
        menu = self.panels_menu
        menu.insertAction(menu.actions()[-2], dock.toggleViewAction())
        return dock

    def add_action(self, menu, text, function, tip="", shortcut=None):
        """Add an entry to a menu

        Arguments
        ---------
        menu : str
            Title of the menu, e.g. "Data". A new menu is made before
            Help if there is no menu with the title.
        text : str
        function : function
            Called without arguments when the entry is chosen
        tip : str
            Shown in the status bar
        shortcut : Optional[str]

        Returns
        -------
        QAction
        """
        title = menu.replace("&", "")
        if title not in self.menus:
            self.menus[title] = QMenu(menu, self)
            self.menuBar().insertMenu(
                self.menus["Help"].menuAction(), self.menus[title])
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(shortcut)
        action.setStatusTip(tip)
        action.triggered.connect(lambda checked=False: function())
        self.menus[title].addAction(action)
        return action

    def show_panel(self, title):
        dock = self.findChild(QDockWidget, title)
        dock.show()
        dock.raise_()

    def _connect(self):
        self.console.command_finished.connect(self._on_command_finished)
        self.console.command_started.connect(self._on_command_started)
        self.console.command_failed.connect(self._on_command_failed)
        for panel in (self.tree, self.data, self.stabilization, self.modes,
                      self.compare, self.tracking):
            panel.command_requested.connect(self.run_command)
        for panel in (self.data, self.stabilization, self.modes,
                      self.compare, self.tracking):
            panel.failed.connect(self.set_notice)
        self.modes.variable_requested.connect(self.choose_spatial_model)
        self.stabilization.mode_selected.connect(
            lambda mode: self.modes.update_content(
                self.project, self.stabilization.identification, mode))
        self.tree.recording_chosen.connect(self.show_item)
        self.tree.identification_chosen.connect(self.show_item)
        self.tree.mode_chosen.connect(self.show_mode)
        self.tree.identification_requested.connect(
            lambda name: self.open_identification_dialog(recording=name))
        self.tree.edit_requested.connect(
            lambda name: self.open_identification_dialog(name, change=True))
        self.tree.run_requested.connect(
            lambda name: self.run_command(format_call("gui.run", name)))
        self.stabilization.run_requested.connect(
            lambda name: self.run_command(format_call("gui.run", name)))
        self.jobs.finished.connect(self._on_job_finished)
        self.jobs.failed.connect(self._on_job_failed)
        self.jobs.cancelled.connect(lambda job: self._refresh_soon())

    def show_item(self, name):
        """Show a recording or an identification, see Commands.show"""
        project = self.project
        if project is None:
            return
        if name in project.identifications:
            self.stabilization.update_content(project, name)
            self.show_panel("Stabilization")
        elif name in project.recordings:
            self.data.update_content(project, name)
            self.show_panel("Data")
        elif name in project.references:
            self.show_mode(name, project.references[name].names[0])
        else:
            raise ProjectError(
                "There is no recording or identification named {0!r}".format(
                    name))

    def show_mode(self, identification, mode):
        """Show the shape of a picked mode"""
        self.modes.update_content(self.project, identification, mode)
        self.show_panel("Mode shapes")

    def choose_spatial_model(self):
        """Use a spatial model which is a variable of the console"""
        names = [name for name, value in self.shell.user_ns.items()
                 if isinstance(value, strid.spatial.SpatialModel)
                 and not name.startswith("_")]
        if not names:
            QMessageBox.information(
                self, "Spatial model", "There is no spatial model among "
                "the variables of the console. Make one with strid.spatial "
                "there, or run the script which makes it by File > Open.")
            return
        name, accepted = QInputDialog.getItem(
            self, "Spatial model", "Variable of the console", names, 0,
            False)
        if accepted:
            self.run_command("project.set_spatial_model({0})".format(name))

    # Commands

    def run_command(self, command):
        """Run a command in the console, see Console.run_command"""
        self.console.run_command(command)

    def set_notice(self, text, details=None):
        """Show a message in the status bar until the next command"""
        text = text.strip()
        self._is_old_notice = False
        first = text.split("\n")[0]
        self.notice.setText(first if len(first) < 160 else first[:157] + "...")
        self.notice.setToolTip(details or text)

    def _on_command_started(self):
        # A notice is shown until the next command is finished
        self._is_old_notice = True
        if self._refresh_timer.isActive() and self.project is not None:
            # Results from the background are not a part of this command
            self.project.record()

    def _on_command_failed(self, text):
        self.set_notice(text)
        # What was typed or ticked in a table was not used
        self.data.restore_tables()
        self.stabilization.table.restore()

    def _on_command_finished(self):
        self.refresh()
        if self._is_old_notice:
            self.set_notice("")

    def refresh(self):
        """Show the project as it is now, and add the change to its history"""
        if self._closed:
            return
        project = self.project
        if project is None:
            self.set_notice("The variable `project` is not a Project, make "
                            "a new one by: project = Project()")
        else:
            project.record()
            if project is not self._last_project:
                if self._last_project is not None:
                    self.jobs.cancel_all(wait=False)
                self._last_project = project
                if project.warnings:
                    self.set_notice("\n".join(project.warnings))
        running = [job.identification for job in self.jobs.running]
        self.tree.update_content(project, running)
        self.data.update_content(project)
        self.stabilization.update_content(project)
        self.modes.update_content(project)
        self.compare.update_content(project)
        self.tracking.update_content(project)
        self._update_actions()
        self._update_title()
        self._remember_project()

    def _update_actions(self):
        project, actions = self.project, self.actions_by_name
        for name in ("undo", "redo"):
            label = getattr(project, name + "_label", None)
            title = name.capitalize()
            actions[name].setEnabled(label is not None)
            actions[name].setText("&{0}{1}".format(
                title, "" if label is None else ": " + label))
            actions[name].setToolTip("<b>{0}</b><br>{1}".format(
                title, label or "Nothing to {0}".format(name)))
        has_data = bool(getattr(project, "recordings", None))
        has_items = bool(getattr(project, "identifications", None))
        for name in ("steps", "identify", "decay"):
            actions[name].setEnabled(has_data)
        for name in ("change", "run", "run_all", "save_modes", "suggest",
                     "pick_same"):
            actions[name].setEnabled(has_items)
        for name in ("copy_steps", "copy_channels"):
            actions[name].setEnabled(
                has_data and len(project.recordings) > 1)
        actions["copy_identification"].setEnabled(
            has_items and len(project.recordings) > 1)
        actions["cancel"].setEnabled(bool(self.jobs.running))
        has_model = getattr(project, "spatial_model", None) is not None
        for name in ("sensors", "save_model"):
            actions[name].setEnabled(has_model)

    def _update_title(self):
        """The name of the file, with a mark if there are changes"""
        project = self.project
        path = getattr(project, "path", None)
        name = "New project" if path is None else os.path.basename(path)
        self.setWindowTitle("{0}[*] - strid".format(name))
        self.setWindowModified(project is not None and project.is_changed)

    # Background work

    def start_identification(self, name):
        """Run an identification in the background, see Commands.run"""
        project = self.project
        if project is None:
            raise ProjectError("There is no project")
        item = project._get_identification(name)
        recording = project._get_recording(item.recording)
        if item.name in [job.identification for job in self.jobs.running]:
            raise ProjectError("{0} is already running".format(item.name))
        job = self.jobs.submit(
            "Identification {0}".format(item.name),
            lambda on_progress, is_cancelled: item.compute(
                recording, on_progress, is_cancelled))
        job.identification, job.project = item.name, project
        unfinished = len(self.jobs.running)
        if unfinished == 1:
            self._batch, self._batch_failed = 0, []
        self._batch += 1
        logger.info("Started identification %s", item.name)
        self._refresh_soon()
        return job

    def _refresh_soon(self):
        """Update the window once for many jobs, it takes time to draw"""
        if not self._refresh_timer.isActive():
            self._refresh_timer.start(1000 if self.jobs.running else 0)
        elif not self.jobs.running:
            self._refresh_timer.start(0)

    def _on_job_finished(self, job):
        project = self.project
        if project is not job.project or (
                job.identification not in project.identifications):
            logger.info("The result of %s is not used, the identification "
                        "is gone", job.identification)
        else:
            project.set_result(job.identification, job.result)
            if self._batch == 1:
                self.stabilization.update_content(
                    project, job.identification)
                self.show_panel("Stabilization")
        if self._batch == 1:
            self.refresh()
        else:
            self._refresh_soon()
            self._describe_batch()

    def _describe_batch(self):
        """A message when many jobs are finished, also of those which failed"""
        if self.jobs.running or self._batch == 1:
            return
        failed = self._batch_failed
        if failed:
            self.set_notice("{0} of {1} identifications failed: {2}".format(
                len(failed), self._batch, ", ".join(x.identification
                                                    for x in failed)),
                "\n".join("{0}: {1}".format(x.identification, x.error)
                          for x in failed))
        else:
            self.set_notice("The identifications are finished")

    def _on_job_failed(self, job):
        logger.error("%s failed: %s", job.name, job.error)
        self.set_notice("{0} failed: {1}".format(
            job.name, job.error.strip().split("\n")[-1]), job.error)
        self._batch_failed.append(job)
        self._describe_batch()
        self._refresh_soon()

    def run_current(self):
        name = self.stabilization.identification
        if name is not None:
            self.run_command(format_call("gui.run", name))

    # Dialogs

    def import_data(self, path=None):
        """Choose files with measurements, and how to read them

        Arguments
        ---------
        path : Optional[str or list[str]]
            Many files are read in the same way
        """
        project = self.project
        if project is None:
            return
        files = self.config.state["files"]
        if path is None:
            path, _ = QFileDialog.getOpenFileNames(
                self, "Import data", files["data_folder"], find_filters())
        if not path:
            return
        path, *others = [path] if isinstance(path, str) else sort_names(path)
        files["data_folder"] = os.path.dirname(os.path.abspath(path))
        try:
            dialog = ImportDialog(
                path, list(project.recordings),
                self.config.settings["data"]["embed"], self, others)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Import data", str(error))
            return
        if dialog.exec() and dialog.command:
            self._import([path] + others, dialog.command)

    def _import(self, paths, command):
        """Run the command of the import dialog, and tell how it goes

        A window shows which file is read and which recording is checked,
        with a bar and a button to cancel. It is shown at once for large
        files, and after a second for others. The status bar tells what
        was imported.
        """
        project = self.project
        before = set(project.recordings)
        try:
            size = sum(os.path.getsize(path) for path in paths)
        except OSError:
            size = 0

        def check(show):
            # The checks which the panel Data shows, they are kept
            new = [x for name, x in self.project.recordings.items()
                   if name not in before]
            for i, recording in enumerate(new):
                show(i/len(new), "Checking {0} for missing values, "
                     "clipping and spikes".format(recording.name))
                recording.check()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            finished = self._run_with_progress(
                command, "Import data", "Reading", then=check,
                delay=0 if size > _readers.LARGE_FILE else 1000)
        finally:
            QApplication.restoreOverrideCursor()
        new = [x for name, x in self.project.recordings.items()
               if name not in before]
        if new and finished:
            first = new[0]
            self.statusBar().showMessage(
                "Imported {0}: {1} channels, {2} samples at {3:.6g} Hz"
                .format(first.name, *first.data.shape, first.fs)
                if len(new) == 1 else "Imported {0} recordings, {1} to {2}"
                .format(len(new), first.name, new[-1].name), 15000)
        self.show_panel("Data")

    def copy_to_all(self, function):
        """Use the steps or channels of the shown recording for all others

        Arguments
        ---------
        function : str
            "copy_steps" or "copy_channels"
        """
        name = self.data.recording
        if self.project is not None and name in self.project.recordings:
            self.run_command(format_call("project." + function, name))

    def add_step(self, kind):
        self.show_panel("Data")
        self.data.side.setCurrentWidget(self.data.steps)
        self.data.steps.add_step(kind)

    def open_decay_dialog(self):
        """Find frequency and damping from a free decay"""
        from ._decay_dialog import DecayDialog
        project, panel = self.project, self.data
        if project is None or panel.recording not in project.recordings:
            self.set_notice("Import data first: File > Import data")
            return
        # The part and the channel which are shown in the time series
        limits = panel.limits if panel.view.currentText() in (
            "Time series", "Spectrogram") else None
        selected = panel.channels.selected
        try:
            dialog = DecayDialog(
                project, panel.recording, selected[0] if selected else None,
                limits, self)
        except ValueError as error:  # The preprocessing fails
            self.set_notice(str(error))
            return
        if dialog.exec() and dialog.command:
            self.run_command(dialog.command)
            self.show_panel("Console")

    def open_identification_dialog(self, name=None, change=False,
                                   recording=None):
        project = self.project
        if project is None or not project.recordings:
            self.set_notice("Import data first: File > Import data")
            return
        old = None
        if change:
            old = project.identifications.get(
                name or self.stabilization.identification)
            if old is None:
                return
        stability = self.config.settings["stability"]
        dialog = IdentificationDialog(
            project, recording or self.data.recording, old,
            dict(self.config.settings["identification"], stability={
                "f": stability["frequency"], "xi": stability["damping"],
                "mac": stability["mac"]}), self)
        if dialog.exec() and dialog.command:
            self.run_command(dialog.command)

    def load_reference(self):
        self.show_panel("Comparison")
        self.compare.load_reference()

    def save_modes(self):
        """Save the picked modes of the identification which is shown"""
        name = self.stabilization.identification
        project = self.project
        if self.modes.is_shown and self.modes.identification is not None:
            name = self.modes.identification  # Can also be merged modes
        if project is None or (name not in project.identifications
                               and name not in project.references):
            self.set_notice("There is no identification with picked modes")
            return
        path = choose_file(
            self, "Save picked modes", self.config.state["files"]["folder"],
            "Modes as JSON (*.json);;Modes as CSV (*.csv)")
        if path:
            self.run_command(format_call(
                "project.save_modes", name, Code(format_path(path))))

    def _ask_path(self, title, filters, suffix):
        folder = self.config.state["files"]["folder"]
        project = self.project
        if getattr(project, "path", None):
            folder = os.path.splitext(project.path)[0] + suffix
        return choose_file(self, title, folder, filters)

    def save_report(self, path=None):
        """Save the report, and show it"""
        show = path is None
        if path is None:
            path = self._ask_path(
                "Save report", "Report as HTML (*.html);;Report as PDF "
                "(*.pdf)", ".html")
        if not path:
            return
        options = {}
        count = len(self.project.recordings) if self.project else 0
        if show and count > MANY_RECORDINGS:
            name = self._ask_recording(count)
            if name is None:
                return
            if name:
                options["recordings"] = [name]
        if self.stabilization.nperseg != 2048:
            options["nperseg"] = self.stabilization.nperseg
        background = self.stabilization.background.currentText()
        if background != "Singular values":
            options["background"] = background
        command = format_call(
            "project.save_report", Code(format_path(path)), **options)
        if self._run_with_progress(command, "Save report", "Writing") and (
                show):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def add_example(self, load=False):
        """Add simulated measurements, and show them"""
        self.run_command("project.add_example({0})".format(
            "load=True" if load else ""))
        self.show_panel("Data")

    def open_extensions(self):
        """Show the extensions, where others are installed from a folder"""
        from ._extension_dialog import ExtensionDialog
        dialog = ExtensionDialog(self)
        dialog.show()
        return dialog

    def restart(self):
        """Close the window and start the program again

        `strid.gui.main` starts it again, with the extensions which were
        installed since it started.
        """
        self.restart_requested = True
        self.close()
        if not self._closed:  # The user kept the window
            self.restart_requested = False

    def show_guide(self):
        """Open the guide in the browser, from the files of the package"""
        try:
            url = QUrl.fromLocalFile(build_guide())
        except OSError as error:
            logger.warning("The guide is opened from the web: %s", error)
            url = QUrl(GUIDE_URL)
        if not QDesktopServices.openUrl(url):
            self.set_notice("The guide could not be opened, it is at "
                            + GUIDE_URL)

    def _ask_recording(self, count):
        """Which recording to describe, "" for all, or None to cancel"""
        shown = self.data.recording
        item = self.project.identifications.get(
            self.stabilization.identification)
        if item is not None and item.recording in self.project.recordings:
            shown = item.recording
        box = QMessageBox(
            QMessageBox.Icon.Question, "Save report",
            "The project has {0} recordings. A report with the figures and "
            "tables of all of them is long.\n\nThe modes from recording to "
            "recording are included in both cases.".format(count),
            parent=self)
        one = box.addButton("Only {0}".format(shown),
                            QMessageBox.ButtonRole.AcceptRole)
        every = box.addButton("All recordings",
                              QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(one)
        box.exec()
        return {one: shown, every: ""}.get(box.clickedButton())

    def _run_with_progress(self, command, title, verb, then=None,
                           delay=1000):
        """Run a command which can be cancelled

        Arguments
        ---------
        command : str
        title : str
            Title of the window with the progress
        verb : str
            Before what the command tells that it works on, e.g. "Reading"
        then : Optional[function]
            Work after the command, which is the second half of the bar. It
            is called with a function `show(share, text)`, and is stopped
            by Cancel.
        delay : int
            The window is shown if the work lasts longer than this (ms)

        Returns
        -------
        bool
            True if the command was finished
        """
        project = self.project
        if project is None:
            self.run_command(command)
            return False
        dialog = QProgressDialog("", "Cancel", 0, 100, self)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumWidth(360)
        dialog.setMinimumDuration(delay)
        dialog.setValue(0)
        if delay == 0:
            dialog.show()
        parts = 1 if then is None else 2

        def show(share, text):
            dialog.setLabelText(text)
            # The dialog is closed by 100, and shows its state by this call
            dialog.setValue(min(int(100*share), 99))
            if dialog.isVisible():
                # It is drawn before the work starts, which the window
                # waits for
                dialog.repaint()
                QApplication.processEvents()
            if dialog.wasCanceled():
                raise ProjectError("{0} was cancelled".format(title))

        project._on_progress = lambda share, text: show(
            share/parts, "{0} {1}".format(verb, text))
        finished = False
        try:
            self.run_command(command)
            finished = bool(self.shell.last_execution_succeeded)
            if finished and then is not None:
                try:
                    then(lambda share, text: show(.5 + .5*share, text))
                except ProjectError:  # Cancelled, the command is done
                    pass
        finally:
            del project._on_progress
            dialog.reset()
            dialog.deleteLater()
        return finished

    def save_script(self, path=None):
        if path is None:
            path = self._ask_path(
                "Save session as script", "Python script (*.py)", ".py")
        if path:
            self.run_command(format_call(
                "project.save_script", Code(format_path(path))))

    def copy_identification(self):
        """The identification which is shown, for all the recordings"""
        name = self.stabilization.identification
        if name is not None:
            self.run_command(format_call("project.copy_identification", name))
            self.show_panel("Tracking")

    def pick_same(self):
        """Pick the modes of the identification which is shown in the others"""
        name = self.stabilization.identification
        if name is not None:
            self.run_command(format_call("project.pick_same", name))
            self.show_panel("Tracking")

    def merge_modes(self):
        """Merge the modes of recordings with sensors in other places"""
        if self.project is None:
            return
        dialog = MergeDialog(self.project, self)
        if dialog.exec() and dialog.command:
            self.run_command(dialog.command)
            if dialog.name in self.project.references:
                self.modes.update_content(self.project, dialog.name)
                self.show_panel("Mode shapes")

    def save_figure(self):
        for panel in (self.stabilization, self.modes, self.compare,
                      self.tracking, self.data):
            if isinstance(panel, FigurePanel) and panel.is_shown:
                panel.save_figure()
                return
        self.set_notice("Show the panel with the figure first")

    # Files

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Open a project or a script, or import files with measurements"""
        paths = [url.toLocalFile() for url in event.mimeData().urls()
                 if url.isLocalFile()]
        event.acceptProposedAction()
        if len(paths) == 1 and paths[0].lower().endswith((".strid", ".py")):
            function = self.open_file
            paths = paths[0]
        else:
            function = self.import_data
        # After the drop, otherwise the other program waits for the dialog
        QTimer.singleShot(0, lambda: function(paths))

    def _confirm(self, action):
        """Ask to save the changes, returns False to cancel the action"""
        project = self.project
        if project is None or not project.is_changed:
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, action, "The project has changes which are not saved. "
            "Save them?", buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save)
        if answer == buttons.Save:
            return self.save_project(wait=True)
        return answer == buttons.Discard

    def new_project(self):
        if self._confirm("New project"):
            self.run_command("project = Project()")

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open", self.config.state["files"]["folder"],
            "Projects and scripts (*.strid *.py);;All files (*)")
        if path:
            self.open_file(path)

    def open_file(self, path):
        """Open a project file, or run a Python script in the console"""
        path = os.path.abspath(path)
        self.config.state["files"]["folder"] = os.path.dirname(path)
        if path.lower().endswith(".py"):
            self.run_command("%run -i {0}".format(
                '"{0}"'.format(path.replace("\\", "/"))))
        elif self._confirm("Open"):
            # Files with measurements which are not in the project file are
            # read again, which can take some seconds
            self.statusBar().showMessage(
                "Opening {0} ...".format(os.path.basename(path)))
            self.statusBar().repaint()
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.run_command("project = Project.open({0})".format(
                    format_path(path)))
            finally:
                QApplication.restoreOverrideCursor()
                self.statusBar().clearMessage()
            project = self.project
            if self.shell.last_execution_succeeded and project is not None:
                self.statusBar().showMessage(
                    "Opened {0}: {1} recordings, {2} identifications".format(
                        os.path.basename(path), len(project.recordings),
                        len(project.identifications)), 15000)

    def save_project(self, ask=False, wait=False):
        """Save the project, returns False if it was not saved

        The command is written to the console, except when the window waits
        for the file before it closes or opens another project.
        """
        project = self.project
        if project is None:
            return False
        path = None
        if ask or project.path is None:
            path = choose_file(
                self, "Save project", project.path
                or self.config.state["files"]["folder"], PROJECT_FILTER)
            if not path:
                return False
            self.config.state["files"]["folder"] = os.path.dirname(path)
        if not wait:
            self.run_command(format_call("project.save", *(
                [] if path is None else [Code(format_path(path))])))
            return True
        try:
            project.save(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Save project", "The project was not "
                                "saved: {0}".format(error))
            return False
        self.refresh()
        return True

    def closeEvent(self, event):
        if not self._closed:
            if not self._confirm("Close"):
                event.ignore()
                return
            self._closed = True
            self.log.on_error = None
            self._save_layout()
            self.jobs.cancel_all()
            self.modes.view.pause()
            self.compare.view.pause()
            self._recovery_timer.stop()
            self.recovery.close()
            self.log_panel.stop()
            self.console.stop()
        super().closeEvent(event)
