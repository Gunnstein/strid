# -*- coding: utf-8 -*-
"""The variable `gui` in the console"""
from PySide6.QtCore import QEventLoop, QTimer
import time


class Commands(object):
    """What the window can do for the commands in the console

    The project itself is the variable `project`. This object starts the
    slow work in the background, such that the window can be used while it
    runs.

    Attributes
    ----------
    window : MainWindow
    """
    def __init__(self, window):
        self.window = window

    def __repr__(self):
        return "The user interface of strid, with the methods: run, wait, " \
            "cancel, show"

    @property
    def running(self):
        """Names of the identifications which are running"""
        return [job.identification for job in self.window.jobs.running]

    def run(self, name=None):
        """Run an identification in the background

        The stabilization diagram is shown when the poles are ready. The
        same poles are found by `project.run(name)`, which waits.

        Arguments
        ---------
        name : Optional[str]
            Name of the identification, by default all which have not been
            run or are outdated
        """
        project = self.window.project
        if name is None:
            names = [key for key, item in project.identifications.items()
                     if item.result is None or project.is_outdated(key)]
        else:
            names = [name]
        for name in names:
            self.window.start_identification(name)

    def wait(self, timeout=None):
        """Wait until the work in the background is finished

        Use it in a script after `gui.run`, before the modes are picked.

        Arguments
        ---------
        timeout : Optional[float]
            Longest time to wait in seconds

        Returns
        -------
        bool
            True if all the work is finished
        """
        start = time.perf_counter()
        loop = QEventLoop()
        # It repeats since macOS can miss a call when a job finishes
        timer = QTimer(interval=20)
        timer.timeout.connect(loop.quit)
        timer.start()
        while self.window.jobs.running:
            if timeout is not None and (
                    time.perf_counter() - start > timeout):
                return False
            loop.exec()
        return True

    def cancel(self):
        """Stop the work in the background"""
        self.window.jobs.cancel_all(wait=False)

    def show(self, name):
        """Show a recording, an identification or reference modes"""
        self.window.show_item(name)
