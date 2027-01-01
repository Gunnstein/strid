# -*- coding: utf-8 -*-
"""The log file of the user interface

This module does not depend on Qt.
"""
from logging.handlers import RotatingFileHandler
import faulthandler
import logging
import os
import platform
import sys

logger = logging.getLogger("strid.gui")
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def describe_error(error):
    """Text for the user about an error"""
    if isinstance(error, MemoryError):
        return ("The computer does not have enough memory for this. Close "
                "other programs, or use less data: cut or decimate the "
                "recording, or switch off channels.")
    if isinstance(error, (ValueError, KeyError)):
        return str(error)
    return "{0}: {1}".format(type(error).__name__, error)


def describe_versions():
    """The versions of strid, Python and the packages which are used"""
    import matplotlib
    import numpy
    import scipy
    import strid
    parts = ["strid {0}".format(strid.__version__),
             "Python {0}".format(platform.python_version()),
             "numpy {0}".format(numpy.__version__),
             "scipy {0}".format(scipy.__version__),
             "matplotlib {0}".format(matplotlib.__version__)]
    try:
        import PySide6
        parts.append("PySide6 {0}".format(PySide6.__version__))
    except ImportError:
        pass
    return ", ".join(parts + [platform.platform()])


class ProgramLog(object):
    """Writes the messages from strid, and errors in the program, to a file

    Arguments
    ---------
    directory : Optional[str]
        Folder for strid.log, and crash.log which gets where in the code it
        was if a library stopped the program. Nothing is written without it.
    level : str
        The least important messages to write, e.g. "INFO"
    """
    def __init__(self, directory=None, level="INFO"):
        self.path = self.problem = self._handler = self._crash = None
        self._hook = None
        self.on_error = None  # Called with the text of an unexpected error
        self.open(directory, level)

    def open(self, directory, level):
        """Continue with another folder or level"""
        self._close_files()
        self.problem = None
        if directory is None:
            return
        self.path = os.path.join(directory, "strid.log")
        try:
            os.makedirs(directory, exist_ok=True)
            self._handler = RotatingFileHandler(
                self.path, maxBytes=1000000, backupCount=1, encoding="utf-8")
            self._crash = open(os.path.join(directory, "crash.log"), "a")
        except OSError as error:
            self._close_files()
            self.problem = "The log can not be written: {0}".format(error)
            return
        self._handler.setFormatter(logging.Formatter(FORMAT))
        parent = logging.getLogger("strid")
        parent.addHandler(self._handler)
        parent.setLevel(level)
        faulthandler.enable(self._crash)
        logger.info("Started, %s", describe_versions())

    def catch_errors(self):
        """Also write errors which nothing else takes care of

        Qt gives the errors in the functions it calls to sys.excepthook.
        """
        self._hook = sys.excepthook
        sys.excepthook = self._on_error

    def _on_error(self, kind, error, trace):
        if issubclass(kind, KeyboardInterrupt):
            self._hook(kind, error, trace)
            return
        logger.critical("Error in the program", exc_info=(kind, error, trace))
        self._hook(kind, error, trace)
        if self.on_error is not None:
            try:
                self.on_error("Error in the program, see File > Show log: "
                              "{0}: {1}".format(kind.__name__, error))
            except Exception:  # The window may be closed
                logger.exception("The error could not be shown")

    def _close_files(self):
        if self._handler is not None:
            parent = logging.getLogger("strid")
            parent.removeHandler(self._handler)
            parent.setLevel(logging.NOTSET)
            self._handler.close()
        if self._crash is not None:
            faulthandler.disable()
            self._crash.close()
        self.path = self._handler = self._crash = None

    def close(self):
        if self._hook is not None:
            sys.excepthook, self._hook = self._hook, None
        self._close_files()
