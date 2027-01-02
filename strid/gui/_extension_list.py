# -*- coding: utf-8 -*-
"""The installed extensions, and the command which installs another

Nothing in an extension is run here. What is known about it before it is
installed is read from its pyproject.toml.

This module does not depend on Qt.
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from collections import namedtuple
from importlib.metadata import (
    PackageNotFoundError, distribution, distributions)
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname
from ._extensions import GROUP

__all__ = ["ExtensionError", "Row", "Source", "check_installed",
           "find_installed", "find_obstacle", "find_sources",
           "find_standard_folder", "find_stamp", "list_extensions",
           "make_command", "make_constraints", "make_removal", "read_source"]

# The extensions in the repository of strid, and what they add
KNOWN = {"files": "TDMS and HDF5 files in File > Import data"}
IN_USE, FAILED, NEW, UNUSED, MISSING = (
    "In use", "Failed", "After a restart", "Not in use", "Not installed")
MAX_FOLDERS = 5000  # To search, if e.g. the entire disk is chosen
_ROOT = Path(__file__).resolve().parents[2]  # The folder with strid


class ExtensionError(ValueError):
    """An extension can not be read or installed, the text tells why"""


Source = namedtuple("Source", "name version description requires folder")
Source.__doc__ = """An extension in a folder, as it is described there

The requirements are those in addition to strid, as texts.
"""
Row = namedtuple("Row", "name version state description problem source")
Row.__doc__ = """An extension in the list

The state is one of those above. The source is None if there is no folder to
install it from.
"""


def to_key(name):
    """The name of a package, where e.g. My_package is my-package"""
    return re.sub(r"[-_.]+", "-", name).lower()


def to_title(name):
    return to_key(name).removeprefix("strid-")


# In a folder

def read_source(folder):
    """Read pyproject.toml of an extension

    A ExtensionError tells why it is not an extension which can be installed.
    """
    folder = Path(folder)
    try:
        with open(folder/"pyproject.toml", "rb") as file:
            project = tomllib.load(file).get("project", {})
    except FileNotFoundError:
        raise ExtensionError("There is no pyproject.toml in {0}".format(
            folder)) from None
    except (OSError, ValueError) as error:  # Also for a wrong encoding
        raise ExtensionError("{0} can not be read: {1}".format(
            folder/"pyproject.toml", error)) from None
    points = project.get("entry-points", {}) if isinstance(
        project, dict) else {}
    if not isinstance(points, dict) or not points.get(GROUP):
        raise ExtensionError("{0} is not an extension of strid".format(folder))
    name, version = project.get("name"), project.get("version")
    if not isinstance(name, str) or not re.fullmatch(r"\w[\w.-]*", name):
        raise ExtensionError("The extension in {0} has no valid name".format(
            folder))
    requires = project.get("dependencies", [])
    return Source(
        name, version if isinstance(version, str) else "",
        " ".join(str(project.get("description", "")).split()),
        [str(x) for x in requires if to_key(
            re.match(r"[\w.-]*", str(x).strip()).group()) != "strid"]
        if isinstance(requires, list) else [], folder)


def find_sources(folder):
    """The extensions in a folder, or at most three levels below it"""
    found, folder = [], Path(folder)
    for number, (path, names, files) in enumerate(os.walk(folder)):
        if number > MAX_FOLDERS:
            break
        names[:] = sorted(x for x in names if not x.startswith("."))
        if len(Path(path).relative_to(folder).parts) >= 3:
            names.clear()
        if "pyproject.toml" not in files:
            continue
        try:
            found.append(read_source(path))
        except ExtensionError:
            continue
        names.clear()
    return found


def find_standard_folder():
    """The folder with the extensions of strid, or None

    It is beside the source code, or where strid was installed from, which
    pip and uv write in direct_url.json.
    """
    folders = [_ROOT]
    try:
        text = distribution("strid").read_text("direct_url.json")
        url = urlsplit(json.loads(text or "{}").get("url", ""))
        if url.scheme == "file":
            folders.append(Path(url2pathname(
                "//{0}{1}".format(url.netloc, url.path) if url.netloc
                else url.path)))
    except (PackageNotFoundError, ValueError, AttributeError):
        pass
    for path in folders:
        if (path/"strid"/"__init__.py").is_file() and (
                path/"extensions").is_dir():
            return path/"extensions"
    return None


# What is installed

def find_installed():
    """The packages with extensions, by `to_key` of the name of each"""
    importlib.invalidate_caches()
    out = {}
    for x in distributions():
        name = x.metadata["Name"]
        if name and to_key(name) not in out and any(
                point.group == GROUP for point in x.entry_points):
            out[to_key(name)] = x
    return out


def list_extensions(states, sources=(), new=()):
    """Those which are installed, the others in strid, and those in folders

    Arguments
    ---------
    states : dict
        What was wrong with each which is loaded, or an empty text, by the
        name of its entry point
    sources : list[Source]
    new : set[str]
        Names of those which have been installed since the program started

    Returns
    -------
    list[Row]
    """
    found = {to_key(x.name): x for x in sources}
    installed, rows = find_installed(), []
    for key, item in installed.items():
        points = [x.name for x in item.entry_points if x.group == GROUP]
        problem = "\n".join(dict.fromkeys(
            states[x] for x in points if states.get(x)))
        if key in new:
            state, problem = NEW, ""
        elif problem:
            state = FAILED
        else:
            state = IN_USE if all(x in states for x in points) else UNUSED
        rows.append(Row(
            item.metadata["Name"], item.version, state,
            KNOWN.get(to_title(key)) or item.metadata.get("Summary") or "",
            problem, found.get(key)))
    for key, source in found.items():
        if key not in installed:
            rows.append(Row(source.name, source.version, MISSING,
                            KNOWN.get(to_title(key)) or source.description,
                            "", source))
    for name, text in KNOWN.items():
        if "strid-" + name not in {*installed, *found}:
            rows.append(Row("strid-" + name, "", MISSING, text, "", None))
    return sorted(rows, key=lambda x: to_title(x.name))


# The installation

def find_obstacle():
    """Why nothing can be installed in this environment, or an empty text"""
    if getattr(sys, "frozen", False):
        return "This program is without Python packages"
    try:
        distribution("strid")
    except PackageNotFoundError:
        # Otherwise strid from PyPI is installed beside this one
        return ("strid is used from its source code. Install it first, by "
                "pip install \".[gui]\" in its folder")
    if sys.prefix == sys.base_prefix and os.path.exists(os.path.join(
            sysconfig.get_path("stdlib"), "EXTERNALLY-MANAGED")):
        return ("This Python belongs to the operating system. Install strid "
                "in a virtual environment")
    try:
        with tempfile.TemporaryFile(dir=sysconfig.get_path("purelib")):
            pass
    except OSError:
        return "You can not write in the folder where Python has its packages"
    if find_spec("pip") is None and shutil.which("uv") is None:
        return ("Neither pip nor uv is found. Run this in the console first: "
                "!\"{0}\" -m ensurepip".format(sys.executable))
    return ""


def make_constraints(source):
    """Text which makes pip and uv keep all the packages as they are

    New ones can be added. Otherwise, numpy can be replaced while it is
    used, or strid by another version.
    """
    versions = {}
    for x in distributions():
        name = x.metadata["Name"]
        if name and re.fullmatch(r"\d[\w.!+-]*", x.version or ""):
            versions.setdefault(to_key(name), x.version)
    key = to_key(source.name)
    if key in versions and key not in find_installed():
        raise ExtensionError("There is a package named {0} already, which "
                             "is not an extension".format(source.name))
    versions.pop(key, None)
    return "".join("{0}=={1}\n".format(*x) for x in sorted(versions.items()))


def _quote(path):
    """The path is a part of a command in a shell, and in IPython"""
    path = str(path)
    if re.search(r"[\"'$`{}%!^\n\r]", path):
        raise ExtensionError(
            "The path {0} has a character which can not be used in the "
            "command. Move or rename the folder".format(path))
    return '"{0}"'.format(path)


def make_command(source, constraints):
    """The command for the console

    Arguments
    ---------
    source : Source
    constraints : path
        File with the text from `make_constraints`
    """
    folder = _quote(os.path.abspath(source.folder))
    if find_spec("pip") is not None:
        return "%pip install --no-input -c {0} {1}".format(
            _quote(constraints), folder)
    # Without --no-sources, strid is also replaced by the one in the folder
    return ("!uv pip install --no-progress --no-sources --python {0} -c {1} "
            "{2}").format(_quote(sys.executable), _quote(constraints), folder)


def find_stamp(name):
    """Changes when a package is installed again, and None without it

    The command does not tell if it failed, see %pip in IPython.
    """
    item = find_installed().get(to_key(name))
    if item is None:
        return None
    for file in item.files or ():
        if file.name == "RECORD":
            try:
                return item.version, os.stat(
                    item.locate_file(file)).st_mtime_ns
            except OSError:
                break
    return item.version, None


_CHECK = """\
import sys
from importlib.metadata import distribution
for x in distribution(sys.argv[1]).entry_points:
    if x.group in sys.argv[2:]:
        x.load()
"""


def check_installed(name):
    """Import an extension in another process

    Returns what was wrong, or an empty text.
    """
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    path = os.environ.get("PYTHONPATH")
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CHECK, name, GROUP],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=120, env={
                **os.environ, "PYTHONPATH": os.pathsep.join(
                    [str(_ROOT)] + ([path] if path else []))}, **kwargs)
    except subprocess.TimeoutExpired:
        return "It does not finish when it is imported"
    if done.returncode == 0:
        return ""
    lines = done.stderr.strip().splitlines()
    return lines[-1] if lines else "It stops Python when it is imported"


def make_removal(name):
    """The command which removes an extension, for the console"""
    if find_spec("pip") is not None:
        return "%pip uninstall -y {0}".format(name)
    return "!uv pip uninstall --python {0} {1}".format(
        _quote(sys.executable), name)
