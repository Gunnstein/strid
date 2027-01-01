# -*- coding: utf-8 -*-
"""Extensions of the user interface from other packages

A package adds to the user interface by an entry point in the group
"strid.gui.extensions", which names a function. The function is called
with the main window when the program starts:

    # pyproject.toml of the other package
    [project.entry-points."strid.gui.extensions"]
    my_tools = "my_package.gui:setup"

    # my_package/gui.py
    def setup(window):
        window.add_action("Tools", "Remove the mean of all recordings",
                          lambda: window.run_command("remove_means(project)"))
        window.shell.user_ns["remove_means"] = remove_means

The window has `add_action` and `add_panel` for this, `run_command` to run
code in the console, `project` and `shell.user_ns`, the variables of the
console. The function can also add a file format to the import, by
`strid.gui.add_file_format`.
"""
import logging
from importlib.metadata import entry_points

__all__ = ["GROUP", "load_extensions"]

GROUP = "strid.gui.extensions"
logger = logging.getLogger("strid.gui")


def load_extensions(window, points=None):
    """Call the extensions which are installed

    An extension which fails is logged and shown as a notice, the program
    starts without it.

    Arguments
    ---------
    window : MainWindow
    points : Optional[list]
        Entry points, by default those of the group "strid.gui.extensions"
        of the installed packages.

    Returns
    -------
    list[str]
        Names of the extensions which were loaded
    """
    if points is None:
        points = entry_points(group=GROUP)
    loaded = []
    for point in sorted(points, key=lambda point: point.name):
        try:
            point.load()(window)
        except Exception as error:  # Whatever the other package does
            logger.exception("The extension %s failed", point.name)
            window.set_notice("The extension {0} failed: {1}".format(
                point.name, error))
        else:
            logger.info("Loaded the extension %s", point.name)
            loaded.append(point.name)
    return loaded
