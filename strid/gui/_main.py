# -*- coding: utf-8 -*-
"""Start of the program"""
import os
import subprocess
import sys

_RESTART = 75  # Exit code which asks the first process for a restart
_RESTARTED = "STRID_GUI_RESTARTED"


def make_splash():
    """A picture with the icon, shown while the program starts

    The window needs some seconds, and much longer on a computer where
    the files of the packages are slow to open.
    """
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
    from PySide6.QtWidgets import QSplashScreen
    from .. import __version__
    from ._icon import make_icon
    picture = QPixmap(380, 150)
    picture.fill(QColor("#ffffff"))
    painter = QPainter(picture)
    painter.setPen(QColor("#bbbbbb"))
    painter.drawRect(0, 0, picture.width() - 1, picture.height() - 1)
    painter.drawPixmap(24, 27, make_icon().pixmap(96, 96))
    font = QFont(painter.font())
    font.setPointSize(16)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor("#111111"))
    painter.drawText(QRect(144, 34, 220, 36), Qt.AlignmentFlag.AlignLeft
                     | Qt.AlignmentFlag.AlignVCenter,
                     "strid {0}".format(__version__))
    font.setPointSize(10)
    font.setBold(False)
    painter.setFont(font)
    painter.setPen(QColor("#555555"))
    painter.drawText(QRect(144, 74, 220, 44), Qt.AlignmentFlag.AlignLeft
                     | Qt.AlignmentFlag.AlignTop, "Starting ...")
    painter.end()
    return QSplashScreen(picture)


def run(argv=None):
    """Open the main window, see strid.gui.main"""
    argv = sys.argv[1:] if argv is None else list(argv)
    directory = os.getcwd()  # May be changed in the console
    os.environ.setdefault("QT_API", "pyside6")
    from PySide6.QtWidgets import QApplication
    from ._icon import set_application_icon
    if sys.platform == "win32":
        # Show the icon of the window in the taskbar, instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("strid")
    app = QApplication.instance() or QApplication(["strid"])
    set_application_icon(app)
    # Something to look at while the rest is loaded
    splash = make_splash()
    splash.show()
    app.processEvents()
    import matplotlib
    try:
        # Figures which are made in the console get their own windows
        matplotlib.use("QtAgg")
    except ImportError:  # Without a screen
        pass
    from PySide6.QtCore import QTimer
    from ._config import Config, find_directory
    from ._extensions import load_extensions
    from ._program_log import ProgramLog
    from ._threads import limit_threads
    from ._window import MainWindow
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
    splash.finish(window)
    if argv:
        window.open_file(argv[0])
    if not argv or not argv[0].lower().endswith(".py"):
        QTimer.singleShot(200, window.check_recovery)
    code = app.exec()
    log.close()
    if not window.restart_requested:
        return code
    if _RESTARTED in os.environ:
        return _RESTART
    # A new process has the packages which were installed. The first process
    # waits, to stay connected to the terminal, and starts any later
    # restarts as well.
    code = _RESTART
    while code == _RESTART:
        code = subprocess.call([sys.executable, "-m", "strid.gui"],
                               cwd=directory,
                               env={**os.environ, _RESTARTED: "1"})
    return code
