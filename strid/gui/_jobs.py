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

# Each has its own copy of the data, and the linear algebra uses several
# threads already
MAX_RUNNING = 3
MAX_FAILED = 2  # Messages of failed jobs in the status bar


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
        "waiting", "running", "finished", "failed" or "cancelled"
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
        self.status, self.progress = "waiting", None
        self.result = self.error = self.details = None
        self._cancelled = False
        self._clock = QElapsedTimer()
        self.finished.connect(self._on_finished)

    @property
    def elapsed(self):
        """Seconds since the start"""
        return self._clock.elapsed() / 1e3 if self._clock.isValid() else 0.

    def start(self):
        self.status = "running"
        self._clock.start()
        super().start()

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
        if self.status == "waiting":
            self.status = "cancelled"
        self.changed.emit()


class JobList(QWidget):
    """The jobs which are running or have failed, for the status bar

    A few jobs run at the same time, and the others wait for them.

    Signals
    -------
    finished(job)
        The result is ready
    failed(job)
    cancelled(job)
    """
    finished = Signal(object)
    failed = Signal(object)
    cancelled = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._rows, self._waiting = {}, []
        self._rest = QLabel()  # The jobs which wait
        self._cancel_rest = QToolButton(text="\u2715", autoRaise=True)
        self._cancel_rest.setToolTip("Cancel all")
        self._cancel_rest.clicked.connect(
            lambda: self.cancel_all(wait=False))
        for widget in (self._rest, self._cancel_rest):
            self._layout.addWidget(widget)
            widget.hide()
        self._timer = QTimer(self, interval=500)  # Update the elapsed time
        self._timer.timeout.connect(self._update)

    @property
    def running(self):
        """The jobs which are not finished, also those which wait"""
        return [job for job in self._rows
                if job.status == "running"] + self._waiting

    def submit(self, name, function):
        """Start a function in the background, see `Job`"""
        job = Job(name, function, self)
        # A method of this object, such that it is called in its thread
        job.changed.connect(self._on_job_changed)
        self._waiting.append(job)
        self._start_next()
        return job

    def _start_next(self):
        """Start the jobs which have waited the longest"""
        while self._waiting and sum(
                job.status == "running" for job in self._rows) < MAX_RUNNING:
            job = self._waiting.pop(0)
            self._add_row(job)
            job.start()
        self._timer.start()
        self._update()

    def _add_row(self, job):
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
        self._layout.insertWidget(len(self._rows), row)
        self._rows[job] = row, text, bar, button

    def _update(self):
        for job, (_, text, bar, _) in self._rows.items():
            if job.status == "running":
                text.setText("{0}{1}, {2:.0f} s".format(
                    "Cancelling " if job._cancelled else "", job.name,
                    job.elapsed))
                bar.setRange(0, 0 if job.progress is None else 1000)
                if job.progress is not None:
                    bar.setValue(int(1000*job.progress))
        self._rest.setText("{0} waiting".format(len(self._waiting)))
        for widget in (self._rest, self._cancel_rest):
            widget.setVisible(bool(self._waiting))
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
        if job in self._waiting and job.status == "cancelled":
            self._waiting.remove(job)
            self.cancelled.emit(job)
        if job not in self._rows:
            return
        if job.status == "failed":  # Stays until it is dismissed
            failed = [x for x in self._rows if x.status == "failed"]
            for other in failed[:-MAX_FAILED]:
                self._remove(other)
            _, text, bar, button = self._rows[job]
            text.setText("{0} failed".format(job.name))
            text.setToolTip(job.error)
            bar.hide()
            button.setToolTip("Dismiss")
            self._start_next()
            self.failed.emit(job)
        elif job.status != "running":
            self._remove(job)
            self._start_next()
            if job.status == "finished":
                self.finished.emit(job)
            else:
                self.cancelled.emit(job)
        self._update()

    def cancel_all(self, wait=True):
        """Stop all jobs, e.g. when the window is closed"""
        waiting, self._waiting = self._waiting, []
        for job in waiting:
            job.cancel()
        jobs = self.running
        for job in jobs:
            job.cancel()
        self._update()
        if wait:
            for job in jobs:
                job.wait(10000)
