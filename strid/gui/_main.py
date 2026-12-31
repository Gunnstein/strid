# -*- coding: utf-8 -*-
"""Start of the program"""
import os
import sys


def run(argv=None):
    """Open the main window, see strid.gui.main"""
    argv = sys.argv[1:] if argv is None else list(argv)
    os.environ.setdefault("QT_API", "pyside6")
    import matplotlib
    try:
        # Figures which are made in the console get their own windows
        matplotlib.use("QtAgg")
    except ImportError:  # Without a screen
        pass
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from ._config import Config, find_directory
    from ._extensions import load_extensions
    from ._icon import set_application_icon
    from ._program_log import ProgramLog
    from ._threads import limit_threads
    from ._window import MainWindow
    if sys.platform == "win32":
        # Show the icon of the window in the taskbar, instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("strid")
    app = QApplication.instance() or QApplication(["strid"])
    set_application_icon(app)
    config = Config(find_directory())
    log = ProgramLog(config.log_directory, config.settings["log"]["level"])
    limit_threads()
    window = MainWindow(config=config, log=log)
    log.catch_errors()
    load_extensions(window)
    if window.restore_layout():
        window.show()
    else:
        window.showMaximized()
    if argv:
        window.open_file(argv[0])
    if not argv or not argv[0].lower().endswith(".py"):
        QTimer.singleShot(200, window.check_recovery)
    code = app.exec()
    log.close()
    return code
