# -*- coding: utf-8 -*-
"""Python code for the commands which the menus and dialogs run

This module does not depend on Qt.
"""
import os

__all__ = ["format_call", "format_path", "format_value"]


def format_value(value):
    """Python code for a value, as short as possible"""
    if isinstance(value, float):
        text = repr(value)
        if "e" not in text and "." in text:
            short = "{0:.10g}".format(value)
            if float(short) == value:
                text = short if "." in short or "e" in short else short + "."
        return text
    if isinstance(value, (list, tuple)):
        text = ", ".join(format_value(x) for x in value)
        if isinstance(value, tuple):
            return "({0}{1})".format(text, "," if len(value) == 1 else "")
        return "[{0}]".format(text)
    if isinstance(value, Code):
        return value.text
    return repr(value)


class Code(object):
    """Text which is written as it is, e.g. `range(2, 41)`"""
    def __init__(self, text):
        self.text = text


def format_path(path):
    """Python code for the name of a file

    Forward slashes are used, which are easier to read than doubled
    backslashes and work on all systems.
    """
    return repr(os.path.abspath(path).replace("\\", "/"))


def format_call(function, *args, **kwargs):
    """Python code which calls a function, e.g. "project.add_step"

    Keyword arguments which are None are left out.
    """
    parts = [format_value(x) for x in args]
    parts += ["{0}={1}".format(key, format_value(value))
              for key, value in kwargs.items() if value is not None]
    return "{0}({1})".format(function, ", ".join(parts))
