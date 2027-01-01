# -*- coding: utf-8 -*-
"""Copies of projects with changes which are not saved

A window saves a copy of its project at intervals. The copy is removed when
the project is saved or the window is closed. A copy which is left by a
window which stopped, is offered when the program starts the next time.
"""
import json
import logging
import os
import threading
import time
import uuid
from PySide6.QtCore import QLockFile

logger = logging.getLogger(__name__)


class Recovery(object):
    """The recovery file of one window

    Arguments
    ---------
    directory : Optional[str]
        Folder of the recovery files, nothing is saved without it
    """
    def __init__(self, directory=None):
        self.directory = directory
        self.path = self._lock = self._saved = self._thread = None
        if directory is None:
            return
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError:
            self.directory = None
            return
        self.path = os.path.join(
            directory, "{0}.strid".format(uuid.uuid4().hex[:12]))
        # Tells the other windows that this file is in use
        self._lock = QLockFile(self.path + ".lock")
        self._lock.setStaleLockTime(0)
        self._lock.tryLock(0)

    def save(self, project, wait=True):
        """Save a copy of the project if it has changes

        Arguments
        ---------
        project : Project
        wait : bool
            Otherwise the file is written by a thread, since it takes
            seconds with a lot of data

        Returns
        -------
        bool
            True if a copy is saved, or is being saved by the thread
        """
        if self.path is None or project is None:
            return False
        if self._thread is not None and self._thread.is_alive():
            if not wait:
                return False
            self._thread.join()
        if not project.is_changed:
            self.clear()
            return False
        # The arrays are never changed, and are written as they are now
        text, arrays = project._dump()
        if text == self._saved:
            return False
        self._saved = text
        info = {"path": project.path, "time": time.strftime("%Y-%m-%d %H:%M")}
        args = project._write_state, text, arrays, info
        if wait:
            self._write(*args)
            return self._saved is not None
        self._thread = threading.Thread(target=self._write, args=args)
        self._thread.start()
        return True

    def _write(self, write, text, arrays, info):
        try:
            write(self.path, text, arrays)
            with open(self.path + ".json", "w", encoding="utf-8") as fp:
                json.dump(info, fp)
        except Exception as error:
            self._saved = None  # Try again the next time
            logger.warning("The recovery file was not saved: %s", error)
        else:
            logger.debug("Saved the recovery file %s", self.path)

    def clear(self):
        """Remove the copy, the project is saved"""
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._saved = None
        if self.path is not None:
            _remove(self.path)

    def close(self):
        self.clear()
        if self._lock is not None:
            self._lock.unlock()
            self._lock = None

    def find_lost(self):
        """The copies which were left by windows which stopped

        Returns
        -------
        list[tuple[str, dict]]
            The recovery file, and a dict with the file of the project
            ("path", None if it was never saved) and the "time" of the copy
        """
        found = []
        if self.directory is None:
            return found
        for name in sorted(os.listdir(self.directory)):
            path = os.path.join(self.directory, name)
            # A program which stopped while it wrote leaves "x.strid.1.tmp"
            is_part = name.endswith(".tmp") and ".strid." in name
            if is_part:
                path = path[:path.rindex(".strid.")] + ".strid"
            if not (is_part or name.endswith(".strid")) or path == self.path:
                continue
            lock = QLockFile(path + ".lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                continue  # Another window uses it
            lock.unlock()
            if is_part:
                _remove(os.path.join(self.directory, name))
                continue
            info = {"path": None, "time": ""}
            try:
                with open(path + ".json", encoding="utf-8") as fp:
                    info.update(json.load(fp))
            except (OSError, TypeError, ValueError):
                pass
            found.append((path, info))
        return found

    @staticmethod
    def discard(path):
        """Remove a copy which was left by another window"""
        _remove(path)
        try:
            os.remove(path + ".lock")
        except OSError:
            pass


def _remove(path):
    for name in (path, path + ".json"):
        try:
            os.remove(name)
        except OSError:
            pass
