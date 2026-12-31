# -*- coding: utf-8 -*-
"""Read and write modes as JSON or CSV files"""
import csv
import json
import re
import numpy as np

from .utils import Mode


__all__ = ["load_modes", "save_modes"]

MODES_FORMAT = "strid-modes"
MODES_VERSION = 1
_COLUMNS = ["name", "frequency", "damping"]


def _find_eigenvalue(f, xi):
    """Eigenvalue (continuous time) from frequency (Hz) and damping ratio"""
    f, xi = float(f), float(xi or 0.)
    if not (np.isfinite(f) and f > 0):
        raise ValueError("the frequency must be a positive number")
    if not abs(xi) <= 1:
        raise ValueError(
            "the damping ratio is {0:g}, but it must be a fraction of the "
            "critical damping, e.g. 0.02 for 2 %".format(xi))
    w = 2*np.pi*f
    return complex(-xi*w, w*np.sqrt(1 - xi**2))


def _format_number(x):
    """Text of a number, which is read back to exactly the same number"""
    x = complex(x)
    if x.imag == 0:
        return repr(x.real)
    return "{0!r}{1}{2!r}j".format(x.real, "+" if x.imag >= 0 else "-",
                                   abs(x.imag))


def _parse_number(text):
    original = str(text)
    text = original.strip().replace(" ", "")
    if not text:
        raise ValueError("a value is missing")
    if text.endswith("%"):
        return _parse_number(text[:-1])/100
    # A decimal comma, e.g. from a spreadsheet
    for candidate in (text, text.replace(",", ".")):
        for unit in ("j", "i"):
            try:
                return complex(candidate.replace(unit, "j"))
            except ValueError:
                continue
    raise ValueError("{0!r} is not a number".format(original))


def _make_mode(name, f, xi, shape):
    """Mode from the values of a file, which are checked"""
    try:
        shape = np.array([_parse_number(x) if isinstance(x, str) else
                          complex(*x) if isinstance(x, (list, tuple)) else x
                          for x in shape])
        if not np.isfinite(shape).all():
            raise ValueError("the mode shape has values which are missing")
        if np.all(shape.imag == 0):
            shape = shape.real
        f, xi = [_parse_number(x).real if isinstance(x, str) else x
                 for x in (f, xi)]
        return Mode(_find_eigenvalue(f, xi), shape)
    except ValueError as error:
        raise ValueError("{0}: {1}".format(name, error)) from None


def save_modes(path, modes, channels=None, names=None):
    """Save modes to a JSON or CSV file

    The file holds the name, the natural frequency (Hz), the damping ratio
    and the mode shape of each mode, together with the names of the
    channels (dofs) of the mode shapes. Other programs can write the same
    files, e.g. to compare the modes of a finite element model with the
    identified modes.

    The JSON file is

        {"format": "strid-modes", "version": 1,
         "channels": ["a1", "a2"],
         "modes": [{"name": "Mode 1", "frequency": 1.43, "damping": 0.02,
                    "shape": [[0.5, 0.01], [1.0, 0.0]]}]}

    where each component of the shape is [real part, imaginary part], or
    one number for a real mode shape.

    The CSV file has one row for each mode, below a row with the headers
    name, frequency, damping and the names of the channels:

        name,frequency,damping,a1,a2
        Mode 1,1.43,0.02,0.5+0.01j,1.0

    Arguments
    ---------
    path : str
        Name of the file. The format is CSV if the name ends with ".csv",
        and JSON otherwise.
    modes : list[strid.Mode]
        The modes
    channels : Optional[list[str]]
        Name of each component of the mode shapes, by default "ch1",
        "ch2", ...
    names : Optional[list[str]]
        Name of each mode, by default "Mode 1", "Mode 2", ...
    """
    modes = list(modes)
    size = len(modes[0].eigenvector) if modes else 0
    if channels is None:
        channels = ["ch{0}".format(i+1) for i in range(size)]
    if names is None:
        names = ["Mode {0}".format(i+1) for i in range(len(modes))]
    channels, names = [str(x) for x in channels], [str(x) for x in names]
    if len(names) != len(modes):
        raise ValueError("Give one name for each mode")
    for mode in modes:
        if len(mode.eigenvector) != len(channels):
            raise ValueError(
                "The mode shapes must have one component for each of the "
                "{0} channels".format(len(channels)))
    if str(path).lower().endswith(".csv"):
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(_COLUMNS + channels)
            for name, mode in zip(names, modes):
                writer.writerow(
                    [name, repr(float(mode.f)), repr(float(mode.xi))]
                    + [_format_number(x) for x in mode.eigenvector])
        return
    is_real = all(np.isrealobj(mode.eigenvector) for mode in modes)
    content = {
        "format": MODES_FORMAT, "version": MODES_VERSION,
        "channels": channels,
        "modes": [
            {"name": name, "frequency": float(mode.f),
             "damping": float(mode.xi),
             "shape": [float(x) if is_real else [float(np.real(x)),
                                                 float(np.imag(x))]
                       for x in mode.eigenvector]}
            for name, mode in zip(names, modes)]}
    with open(path, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=1)


def _load_json(text):
    content = json.loads(text)
    if not isinstance(content, dict) or content.get(
            "format") != MODES_FORMAT:
        raise ValueError('The file does not have "format": "strid-modes"')
    if content.get("version", 1) > MODES_VERSION:
        raise ValueError("The file was saved by a newer version of strid")
    modes, names = [], []
    for number, item in enumerate(content["modes"]):
        name = str(item.get("name", "Mode {0}".format(number+1)))
        modes.append(_make_mode(name, item["frequency"], item.get("damping"),
                                item["shape"]))
        names.append(name)
    channels = content.get("channels")
    return modes, channels, names


def _load_csv(text):
    lines = [line for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("The file is empty")
    delimiter = max(",;\t", key=lines[0].count)
    rows = [[x.strip() for x in row]
            for row in csv.reader(lines, delimiter=delimiter)]
    # A spreadsheet can add empty rows and columns
    rows = [row for row in rows if any(row)]
    header = rows[0] if rows else []
    while header and not header[-1]:
        header.pop()
    # The unit may be given, e.g. "frequency [Hz]"
    columns = [re.sub(r"\s*[\[(].*", "", x).lower() for x in header[:3]]
    if columns != _COLUMNS:
        raise ValueError(
            "The first row must start with name, frequency and damping, "
            "followed by the names of the channels")
    channels = header[3:]
    is_percent = "%" in header[2]
    modes, names = [], []
    for row in rows[1:]:
        while len(row) > len(header) and not row[-1]:
            row.pop()
        if len(row) != len(header):
            raise ValueError(
                "The row of {0!r} has {1} values, but there are {2} "
                "headers".format(row[0], len(row), len(header)))
        damping = row[2] or "0"
        if is_percent and not damping.endswith("%"):
            damping += "%"
        name = row[0] or "Mode {0}".format(len(modes)+1)
        modes.append(_make_mode(name, row[1], damping, row[3:]))
        names.append(name)
    return modes, channels, names


def load_modes(path):
    """Read modes from a JSON or CSV file, see `save_modes`

    Arguments
    ---------
    path : str
        Name of the file, a CSV file if the name ends with ".csv".

    Returns
    -------
    modes : list[strid.Mode]
        The modes, where the eigenvalue is found from the natural frequency
        and the damping ratio. The damping is zero if it is not given.
    channels : list[str]
        Name of each component of the mode shapes
    names : list[str]
        Name of each mode

    Raises
    ------
    ValueError
        If the file is not valid, e.g. a value is missing, or the damping
        ratio is larger than 1
    """
    with open(path, "rb") as file:
        data = file.read()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:  # E.g. CSV from a spreadsheet
            text = data.decode("latin-1")
    try:
        if str(path).lower().endswith(".csv"):
            modes, channels, names = _load_csv(text)
        else:
            modes, channels, names = _load_json(text)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("The file with modes is not valid: {0!r}".format(
            error)) from None
    size = len(modes[0].eigenvector) if modes else 0
    if channels is None:
        channels = ["ch{0}".format(i+1) for i in range(size)]
    channels = [str(x) for x in channels]
    for mode in modes:
        if len(mode.eigenvector) != len(channels):
            raise ValueError(
                "The mode shapes must have one component for each of the "
                "{0} channels".format(len(channels)))
    return modes, channels, names
