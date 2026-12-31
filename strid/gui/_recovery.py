# -*- coding: utf-8 -*-
"""Copies of projects with changes which are not saved

A window saves a copy of its project at intervals. The copy is removed when
the project is saved or the window is closed. A copy which is left by a
window which stopped, is offered when the program starts the next time.
"""
import json
import logging
import os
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
        self.path = self._lock = self._saved = None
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

    def save(self, project):
        """Save a copy of the project if it has changes, True if it did"""
        if self.path is None or project is None:
            return False
        if not project.is_changed:
            self.clear()
            return False
        text = project._dump()[0]
        if text == self._saved:
            return False
        try:
            project.save_copy(self.path)
            with open(self.path + ".json", "w", encoding="utf-8") as fp:
                json.dump({"path": project.path,
                           "time": time.strftime("%Y-%m-%d %H:%M")}, fp)
        except (OSError, ValueError) as error:
            logger.warning("The recovery file was not saved: %s", error)
            return False
        self._saved = text
        logger.debug("Saved the recovery file %s", self.path)
        return True

    def clear(self):
        """Remove the copy, the project is saved"""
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
            if not name.endswith(".strid") or path == self.path:
                continue
            lock = QLockFile(path + ".lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                continue  # Another window uses it
            lock.unlock()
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
