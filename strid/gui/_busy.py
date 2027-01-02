# -*- coding: utf-8 -*-
"""Slow work which the window waits for, with a sign that it is busy"""
import threading
import time
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication, QProgressDialog

__all__ = ["run_busy"]

_closed = [0.]  # When a bar was closed, it is shown at once after that


def run_busy(parent, title, text, function, delay=400):
    """Call a function, and show a moving bar if it takes long

    The function is called in a thread, so the window is drawn and the bar
    moves while it works. It must not use the window.

    Arguments
    ---------
    parent : QWidget
        Window which the bar belongs to, it can not be used meanwhile
    title, text : str
        Title and text with the bar
    function : function
        Called without arguments
    delay : int
        The bar is shown if the function lasts longer than this (ms). With
        0, it is shown and drawn before the function is called, which is
        for work that is known to be slow: the thread can keep Python busy,
        and the bar is then late.

    Returns
    -------
    object
        What the function returned. An error in it is raised here.
    """
    result, shown = {}, []

    def show():
        dialog = QProgressDialog(text, "", 0, 0, parent)
        dialog.setCancelButton(None)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        dialog.setMinimumWidth(360)
        dialog.show()
        shown.append(dialog)
    if delay <= 0 or time.time() - _closed[0] < .5:
        show()
        shown[0].repaint()
        QApplication.processEvents()

    def work():
        try:
            result["value"] = function()
        except BaseException as error:  # Raised in the thread of the window
            result["error"] = error
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(.05)  # Most files are read in this time
    if thread.is_alive():
        loop, timer, start = QEventLoop(), QTimer(), time.time()

        def check():
            if not thread.is_alive():
                loop.quit()
            elif not shown and time.time() - start > delay/1000.:
                show()
        timer.timeout.connect(check)
        timer.start(20)
        loop.exec()
        timer.stop()
    for dialog in shown:
        dialog.close()
        dialog.deleteLater()
        _closed[0] = time.time()
    if "error" in result:
        raise result["error"]
    return result["value"]
