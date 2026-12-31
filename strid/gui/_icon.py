# -*- coding: utf-8 -*-
"""The icon of the program, in the window and in the taskbar

Windows and macOS show the icon which is set by the program. Linux desktops
with Wayland, e.g. GNOME, only show the icon of a launcher in the start menu,
which has the same name as the program.
"""
import os
import shutil
import sys

NAME = "strid"
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.svg")
_LAUNCHER = """[Desktop Entry]
Type=Application
Name=strid
Comment=System identification of structures
Exec={0} -m strid.gui
Icon={1}
StartupWMClass=strid
Categories=Science;Engineering;
Terminal=false
"""


def make_icon():
    """The icon with fixed sizes, since not all desktops can scale it"""
    from PySide6.QtGui import QIcon
    drawing, icon = QIcon(_PATH), QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(drawing.pixmap(size, size))
    return icon


def _find_data_directory():
    return os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")


def _find_launcher():
    return os.path.join(
        _find_data_directory(), "applications", NAME + ".desktop")


def set_application_icon(app):
    """Use the icon for the application, i.e. for all of its windows"""
    app.setWindowIcon(make_icon())
    if sys.platform.startswith("linux") and os.path.exists(_find_launcher()):
        app.setDesktopFileName(NAME)


def install_launcher():
    """Add strid to the start menu on Linux

    The files are only made for the present user, and the launcher uses the
    Python environment which this is called from.

    Returns
    -------
    list[str]
        The files which were written
    """
    if not sys.platform.startswith("linux"):
        raise OSError("The launcher is only used on Linux")
    icon = os.path.join(_find_data_directory(), "icons", "hicolor", "scalable",
                        "apps", NAME + ".svg")
    launcher = _find_launcher()
    for path in (icon, launcher):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(_PATH, icon)
    program = sys.executable
    for x in '\\"`$':  # Special characters within quotes
        program = program.replace(x, "\\" + x)
    # The backslashes are read twice, first as a part of any text
    program = '"{0}"'.format(program).replace("\\", "\\\\").replace("%", "%%")
    with open(launcher, "w", encoding="utf-8") as fp:
        fp.write(_LAUNCHER.format(program, icon.replace("\\", "\\\\")))
    return [launcher, icon]
