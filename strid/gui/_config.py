# -*- coding: utf-8 -*-
"""Settings of the user interface, which are kept until the next session

Nothing here changes the result of an identification, since the same project
must give the same result on another computer. That belongs in the project or
the script. This module does not depend on Qt.
"""
from copy import deepcopy
import json
import os
import sys
import tomllib

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
MAX_RECENT = 10

# The settings which the user chooses, in config.toml. The extensions have
# their own sections, see Config.add_section
DEFAULTS = {
    "data": {"embed": True},
    "spectra": {"nperseg": 2048, "background": "Singular values"},
    "identification": {"method": "ssi-cov", "first_order": 2,
                       "last_order": 60, "order_step": 2, "block_rows": 30},
    "stability": {"frequency": 1., "damping": 5., "mac": 2.},
    "recovery": {"enabled": True, "interval": 120},
    "log": {"level": "INFO", "folder": ""}}
# What is remembered by itself, in state.toml
STATE = {"files": {"recent": [], "folder": "", "data_folder": ""},
         "window": {"geometry": "", "layout": ""}}
BACKGROUNDS = ("Singular values", "PSD (trace)", "Picked modes and PSD",
               "None")
METHOD_NAMES = ("ssi-cov", "ssi-data", "csi", "plscf-frf", "plscf-psd")
_CHOICES = {("log", "level"): LEVELS,
            ("spectra", "background"): BACKGROUNDS,
            ("identification", "method"): METHOD_NAMES}
_LOWEST = {("spectra", "nperseg"): 16, ("identification", "first_order"): 1,
           ("identification", "last_order"): 1,
           ("identification", "order_step"): 1,
           ("identification", "block_rows"): 2, ("stability", "frequency"): 0.,
           ("stability", "damping"): 0., ("stability", "mac"): 0.}


def find_directory():
    """The folder for settings, which depends on the operating system"""
    home = os.path.expanduser("~")
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.join(
            home, "AppData", "Roaming")
    elif sys.platform == "darwin":
        base = os.path.join(home, "Library", "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            home, ".config")
    return os.path.join(base, "strid")


def _format_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[{0}]".format("".join(
            "\n    {0},".format(_format_value(x)) for x in value)
            + "\n"*bool(value))
    # The text formats of JSON and TOML are the same, except for this character
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def to_toml(sections, title):
    lines = ["# " + title]
    for section, values in sections.items():
        lines += ["", "[{0}]".format(section)]
        lines += ["{0} = {1}".format(name, _format_value(value))
                  for name, value in values.items()]
    return "\n".join(lines) + "\n"


def _is_valid(section, name, value, default, choices):
    if type(value) is not type(default):
        return False
    if isinstance(value, list):
        return all(isinstance(x, str) for x in value)
    lowest = _LOWEST.get((section, name))
    if lowest is not None and not lowest <= value < float("inf"):
        return False
    return value in choices.get((section, name), (value,))


def _can_write(value):
    """True for the values which `to_toml` can write"""
    return isinstance(value, (str, int, float)) or isinstance(
        value, list) and all(map(_can_write, value))


class Config(object):
    """Settings and state of the user interface

    Arguments
    ---------
    directory : Optional[str]
        Folder with the files, which are read if they exist. Nothing is read
        or saved without it.

    Attributes
    ----------
    settings, state : dict[str, dict]
        See DEFAULTS and STATE
    problems : list[str]
        What was wrong in the files, where the default values are used
    """
    def __init__(self, directory=None):
        self.directory, self.problems = directory, []
        self._damaged = set()
        self._choices = dict(_CHOICES)
        self._others = {}  # Sections of extensions which are not in use
        self.settings = self._read("config.toml", DEFAULTS)
        self.state = self._read("state.toml", STATE)

    def get_path(self, name="config.toml"):
        return os.path.join(self.directory, name)

    def add_section(self, section, defaults, choices=None):
        """Settings of an extension, see Extension.add_settings

        Returns the saved values, which are also in `settings`.
        """
        if section in self.settings:
            raise ValueError(
                "There are other settings named {0!r}".format(section))
        self._choices.update({
            (section, key): x for key, x in (choices or {}).items()})
        values = self.settings[section] = deepcopy(defaults)
        self._update("config.toml", section, values,
                     self._others.pop(section, {}))
        return values

    def _update(self, name, section, values, items):
        """Use the items which are valid"""
        for key, value in items.items():
            if type(value) is int and type(values.get(key)) is float:
                value = float(value)  # Written by hand, e.g. 1 for 1.0
            if key in values and _is_valid(
                    section, key, value, values[key], self._choices):
                values[key] = value
            else:
                self._add_problem(name, "{0}.{1}".format(section, key))

    def _read(self, name, defaults):
        values = deepcopy(defaults)
        if self.directory is None:
            return values
        try:
            with open(self.get_path(name), "rb") as file:
                data = tomllib.load(file)
        except FileNotFoundError:
            return values
        except (OSError, ValueError) as error:  # Also for a wrong encoding
            self.problems.append("{0} can not be read: {1}".format(
                name, error))
            self._damaged.add(name)
            return values
        for section, items in data.items():
            if isinstance(items, dict) and section in defaults:
                self._update(name, section, values[section], items)
            elif name == "config.toml" and isinstance(items, dict) and all(
                    map(_can_write, items.values())):
                self._others[section] = items
            else:
                self._add_problem(name, section)
        return values

    def _add_problem(self, name, item):
        self._damaged.add(name)
        self.problems.append("{0} in {1} is not valid, and is not used".format(
            item, name))

    def _write(self, name, values, title):
        """Returns False if it was not possible"""
        if self.directory is None:
            return False
        path = self.get_path(name)
        temporary = "{0}.{1}.tmp".format(path, os.getpid())
        try:
            text = to_toml(values, title).encode("utf-8")
            os.makedirs(self.directory, exist_ok=True)
            if name in self._damaged and os.path.exists(path):
                os.replace(path, path + ".old")  # It may be corrected by hand
                self._damaged.remove(name)
            with open(temporary, "wb") as file:
                file.write(text)
            os.replace(temporary, path)
        except (OSError, UnicodeError):
            return False
        return True

    def save_settings(self):
        return self._write("config.toml", {**self.settings, **self._others},
                           "Settings of strid, also changed by File > "
                           "Settings in the program")

    def save_state(self):
        return self._write("state.toml", self.state,
                           "Written by strid when it is used")

    def add_recent(self, path):
        """Place a file first in the list of recent files"""
        path = os.path.abspath(path)
        # Another window may have opened files since the last time
        if self.directory is not None and "state.toml" not in self._damaged:
            files = self._read("state.toml", STATE)["files"]
        else:
            files = self.state["files"]
        recent = [path] + [x for x in files["recent"] if x != path]
        if recent == self.state["files"]["recent"]:
            return
        self.state["files"]["recent"] = recent[:MAX_RECENT]
        self.save_state()

    def find_recent(self):
        """The recent files which still exist"""
        return [x for x in self.state["files"]["recent"]
                if os.path.exists(x)]

    @property
    def log_directory(self):
        return self.settings["log"]["folder"] or self.directory
