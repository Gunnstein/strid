# -*- coding: utf-8 -*-
"""Slow work which runs in the background, while the window is in use

The work runs in a thread of the same process. The calculations of numpy and
scipy release the interpreter, such that the window stays responsive, and
the data is not copied to another process.
"""
import logging
import traceback
from PySide6.QtCore import QElapsedTimer, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QProgressBar, QToolButton, QWidget)
from ._identify import Cancelled

logger = logging.getLogger("strid.gui")


class Job(QThread):
    """A function which runs in another thread

    Arguments
    ---------
    name : str
        Shown in the status bar
    function : callable
        Called with the functions `on_progress(fraction)` and
        `is_cancelled()`. It raises `Cancelled` to stop when the latter
        returns True.

    Properties
    ----------
    status : str
        "running", "finished", "failed" or "cancelled"
    progress : float or None
        Completed fraction
    result, error
        What the function returned, or a description of what went wrong

    Signals
    -------
    changed()
        New progress or status
    """
    changed = Signal()

    def __init__(self, name, function, parent=None):
        super().__init__(parent)
        self.name, self._function = name, function
        self.status, self.progress = "running", None
        self.result = self.error = self.details = None
        self._cancelled = False
        self._clock = QElapsedTimer()
        self._clock.start()
        self.finished.connect(self._on_finished)

    @property
    def elapsed(self):
        """Seconds since the start"""
        return self._clock.elapsed() / 1e3

    def run(self):
        # In the other thread
        try:
            self.result = self._function(self._report, lambda: self._cancelled)
            self._outcome = "finished"
        except Cancelled:
            self._outcome = "cancelled"
        except Exception as error:
            self.error = str(error)
            if not isinstance(error, (ValueError, KeyError)):
                self.error = "{0}: {1}".format(type(error).__name__, error)
            self.details = traceback.format_exc()
            self._outcome = "failed"

    def _report(self, fraction):
        self.progress = fraction
        self.changed.emit()

    def _on_finished(self):
        self.status = "cancelled" if self._cancelled else self._outcome
        if self.status == "failed":
            logger.error("%s failed after %.2f s: %s\n%s", self.name,
                         self.elapsed, self.error, self.details)
        else:
            logger.info("%s %s after %.2f s", self.name, self.status,
                        self.elapsed)
        self.changed.emit()

    def cancel(self):
        """Ask the function to stop, which it does before its next part"""
        self._cancelled = True
        self.changed.emit()


class JobList(QWidget):
    """The jobs which are running or have failed, for the status bar

    Signals
    -------
    finished(job)
        The result is ready
    failed(job)
    """
    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._rows = {}
        self._timer = QTimer(self, interval=500)  # Update the elapsed time
        self._timer.timeout.connect(self._update)

    @property
    def running(self):
        return [job for job in self._rows if job.status == "running"]

    def submit(self, name, function):
        """Start a function in the background, see `Job`"""
        job = Job(name, function, self)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        text, bar, button = QLabel(), QProgressBar(), QToolButton()
        bar.setMaximumWidth(140)
        bar.setMaximumHeight(14)
        bar.setTextVisible(False)
        button.setText("\u2715")
        button.setAutoRaise(True)
        button.setToolTip("Cancel")
        button.clicked.connect(lambda: self._on_button(job))
        for widget in (text, bar, button):
            layout.addWidget(widget)
        self._layout.addWidget(row)
        self._rows[job] = row, text, bar, button
        # A method of this object, such that it is called in its thread
        job.changed.connect(self._on_job_changed)
        self._timer.start()
        self._update()
        job.start()
        return job

    def _update(self):
        for job, (_, text, bar, _) in self._rows.items():
            if job.status == "running":
                text.setText("{0}{1}, {2:.0f} s".format(
                    "Cancelling " if job._cancelled else "", job.name,
                    job.elapsed))
                bar.setRange(0, 0 if job.progress is None else 1000)
                if job.progress is not None:
                    bar.setValue(int(1000*job.progress))
        if not self.running:
            self._timer.stop()

    def _on_button(self, job):
        if job.status == "running":
            job.cancel()
        else:
            self._remove(job)

    def _remove(self, job):
        row = self._rows.pop(job, (None,))[0]
        if row is not None:
            row.hide()
            row.deleteLater()

    def _on_job_changed(self):
        self._on_changed(self.sender())

    def _on_changed(self, job):
        if job not in self._rows:
            return
        if job.status == "failed":  # Stays until it is dismissed
            _, text, bar, button = self._rows[job]
            text.setText("{0} failed".format(job.name))
            text.setToolTip(job.error)
            bar.hide()
            button.setToolTip("Dismiss")
            self.failed.emit(job)
        elif job.status != "running":
            self._remove(job)
            if job.status == "finished":
                self.finished.emit(job)
        self._update()

    def cancel_all(self, wait=True):
        """Stop all jobs, e.g. when the window is closed"""
        jobs = self.running
        for job in jobs:
            job.cancel()
        if wait:
            for job in jobs:
                job.wait(10000)
