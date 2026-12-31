# -*- coding: utf-8 -*-
"""The Python console, in the same process as the user interface"""
import os
os.environ.setdefault("QT_API", "pyside6")

import logging
import strid
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from qtconsole.inprocess import QtInProcessKernelManager
from qtconsole.rich_jupyter_widget import RichJupyterWidget
import re
from ._colors import is_dark

logger = logging.getLogger(__name__)
_BANNER = """\
strid {version}
The variable `project` is shown in the window, and the menus write their
commands here. Examples:

    project.add_recording("test", y, fs)      # y has one row for each sensor
    project.add_step("test", "detrend")
    project.add_identification("ssi", "test", orders=range(2, 61, 2))
    gui.run("ssi")                            # In the background
    project.pick("ssi", order=40, f=2.6)

Press Ctrl+I between the parentheses of a function to see its documentation.

"""


class Console(RichJupyterWidget):
    """Console with the project, where strid is imported

    Properties
    ----------
    shell : InteractiveShell
        The variables are in `shell.user_ns`.
    """
    command_started = Signal()
    command_finished = Signal()
    command_failed = Signal(str)  # Short description, before command_finished

    def __init__(self, variables):
        """
        Arguments
        ---------
        variables : dict
            Variables to start with
        """
        super().__init__()
        if is_dark():
            self.set_default_style("linux")
        self._typed = ""  # Text of the user, before the last command
        self._suggestion = None  # Command which is written, but not yet run
        self._recorder = None
        manager = QtInProcessKernelManager()
        manager.start_kernel(show_banner=False)
        client = manager.client()
        client.start_channels()
        self.banner = _BANNER.format(version=strid.__version__)
        self.kernel_manager = manager
        self.kernel_client = client
        # The same as when an opening parenthesis is typed
        shortcut = QShortcut(QKeySequence("Ctrl+I"), self)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(lambda: self._call_tip())
        self.shell = manager.kernel.shell
        # The shell is shared by all windows in the process
        self.shell.reset(new_session=False)
        if is_dark():  # The colors of the messages of errors
            self.shell.run_line_magic("colors", "linux")
        self.shell.push(variables, interactive=False)
        self.shell.events.register("pre_run_cell", self._on_command_started)
        self.shell.events.register("post_run_cell", self._on_command_finished)
        self.executed.connect(lambda message: self._restore_typed_text())
        client.iopub_channel.message_received.connect(self._on_message)

    def stop(self):
        self.shell.events.unregister(
            "pre_run_cell", self._on_command_started)
        self.shell.events.unregister(
            "post_run_cell", self._on_command_finished)
        self.kernel_client.stop_channels()
        self.kernel_manager.shutdown_kernel()

    def focus(self):
        self._control.setFocus()

    def _on_command_started(self, info):
        self.command_started.emit()
        command = (getattr(info, "raw_cell", "") or "").strip()
        if command:
            logger.info("Command: %s", command)

    def _on_command_finished(self, result):
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            logger.error("The command failed, %s: %s", type(error).__name__,
                         error)
            text = str(error)
            if not isinstance(error, (ValueError, KeyError)):
                text = "{0}: {1}".format(type(error).__name__, text)
            QTimer.singleShot(0, lambda: self.command_failed.emit(text))
        # Wait for the command to finish, such that its output comes first
        QTimer.singleShot(0, self.command_finished.emit)

    def run_command(self, command):
        """Run a command, as if it was typed by the user

        Text which the user has typed, but not run, is kept.
        """
        text = self.input_buffer
        if text.strip() and text != self._suggestion:
            self._typed = text
        self.execute(command)

    def _restore_typed_text(self):
        """Called when there is a new prompt"""
        text, self._typed = self._typed, ""
        if text and not self.input_buffer:
            self.input_buffer = text

    def suggest_command(self, target, value):
        """Write `target = value`, for the user to change and run

        Returns False if there is another command which is not finished.
        """
        if self.input_buffer.strip() not in ("", self._suggestion):
            return False
        self._suggestion = "{0} = {1}".format(target, value)
        self.input_buffer = self._suggestion
        # Select the value, to replace it by typing
        cursor = self._get_end_cursor()
        end = cursor.position()
        cursor.setPosition(end - len(value))
        cursor.setPosition(end, cursor.MoveMode.KeepAnchor)
        self._control.setTextCursor(cursor)
        return True

    def run_recorded(self, code, on_finished):
        """Run a command, and call on_finished(output, failed) afterwards"""
        def finish(text, is_error):
            self._recorder = None
            # After the window is updated
            QTimer.singleShot(0, lambda: on_finished(text, is_error))
        self._recorder = OutputRecorder(finish)
        self.run_command(code)

    def _on_message(self, message):
        if self._recorder is not None:
            self._recorder.add(message)


_ESCAPES = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class OutputRecorder(object):
    """Collects the output from a command, by the messages from the console

    Arguments
    ---------
    on_finished : function
        Called with the text and if the command failed.
    """
    def __init__(self, on_finished):
        self._on_finished = on_finished
        self._parts, self._failed, self._id = [], False, None

    def add(self, message):
        kind, content = message["msg_type"], message["content"]
        if kind == "execute_input" and self._id is None:
            self._id = message["parent_header"].get("msg_id")
        elif self._id is None:
            return
        elif kind == "stream":
            self._parts.append(content["text"])
        elif kind in ("execute_result", "display_data"):
            self._parts.append(
                str(content["data"].get("text/plain", "")) + "\n")
        elif kind == "error":
            self._failed = True
            self._parts.append("\n".join(content["traceback"]) + "\n")
        elif kind == "status" and content["execution_state"] == "idle" and (
                message["parent_header"].get("msg_id") == self._id):
            self._on_finished(_ESCAPES.sub(
                "", "".join(self._parts)).strip(), self._failed)
