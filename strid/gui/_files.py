# -*- coding: utf-8 -*-
"""Dialogs for the files which are saved"""
from PySide6.QtWidgets import QFileDialog, QMessageBox
from pathlib import Path
import re


def choose_file(parent, title, name, filters):
    """Ask for a file to save

    Arguments
    ---------
    parent : QWidget
    title, name : str
        Title of the dialog, and the name which is suggested
    filters : str
        See QFileDialog, e.g. "PNG (*.png);;PDF (*.pdf)". The first extension
        of the chosen one is added to a name without any of the extensions.

    Returns
    -------
    str
        The path, which is empty if it is cancelled
    """
    path, chosen = QFileDialog.getSaveFileName(parent, title, name, filters)
    if not path or Path(path).suffix.lower() in _find_extensions(filters):
        return path
    path += (_find_extensions(chosen) or _find_extensions(filters))[0]
    if Path(path).exists() and QMessageBox.question(
            parent, title, "{0} exists already. Replace it?".format(
                Path(path).name)) != QMessageBox.StandardButton.Yes:
        return ""
    return path


def _find_extensions(filters):
    return re.findall(r"\*(\.\w+)", filters or "")


def save_file(parent, title, filters, save):
    """Ask for a file, and call `save` with the path

    There is a message if it is not possible, e.g. since the file is open in
    another program.
    """
    path = choose_file(parent, title, "", filters)
    if not path:
        return
    try:
        save(path)
    except (OSError, ValueError) as error:
        QMessageBox.warning(parent, title, "The file was not saved: "
                            "{0}".format(error))
