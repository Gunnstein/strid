# -*- coding: utf-8 -*-
"""Graphical user interface for system identification with strid

The packages for the user interface are optional, install them by

    pip install "strid[gui]"

and start it by the command `strid-gui`, or `python -m strid.gui`, optionally
followed by the name of a project file or a script to run.

The project itself does not need the user interface, and can be made, run,
saved and opened from a script, see `Project`.
"""
import os
import sys
from ._compare import Comparison, Decay, Reference, Tracking
from ._identify import Identification, METHODS, PickedMode, Result
from ._preprocess import Step, STEPS
from ._project import Project, ProjectError
from ._readers import ReadError, add_file_format, read_file
from ._recording import Channel, Recording, check_data

__all__ = ["Channel", "Comparison", "Identification", "METHODS",
           "PickedMode", "Project", "ProjectError", "ReadError", "Recording",
           "Reference", "Result", "Step", "STEPS", "Tracking",
           "add_file_format", "check_data", "main", "read_file"]

_USAGE = """usage: strid-gui [-h] [--version] [--no-extensions] [file]

Graphical user interface for system identification with strid.

  file             project file (.strid) to open, or script (.py) to run
  -h, --help       show this message and exit
  --version        show the version of strid and exit
  --no-extensions  start without the extensions, if one stops the program"""

_MESSAGE = ("The user interface of strid requires optional packages, "
            'install them by: pip install "strid[gui]"')


def main(argv=None):
    """Open the main window

    Arguments
    ---------
    argv : Optional[list[str]]
        Command line arguments, by default those of the program: the name
        of a project file (.strid) to open, or of a script (.py) to run.

    Returns
    -------
    int
        Exit code of the program
    """
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments and arguments[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    if arguments and arguments[0] == "--version":
        from .. import __version__
        print("strid {0}".format(__version__))
        return 0
    if "--no-extensions" in arguments:
        arguments.remove("--no-extensions")
        os.environ["STRID_NO_EXTENSIONS"] = "1"  # Also after a restart
    if arguments and arguments[0].startswith("-"):
        raise SystemExit("{0}\n\nUnknown option: {1}".format(
            _USAGE, arguments[0]))
    try:
        import PySide6  # noqa: F401
        import qtconsole  # noqa: F401
    except ImportError as error:
        raise SystemExit("{0}\n({1})".format(_MESSAGE, error)) from error
    from ._main import run
    return run(arguments)
