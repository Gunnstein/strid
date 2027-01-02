# -*- coding: utf-8 -*-
"""Read measurements from text, numpy, MATLAB and Excel files

Other packages add formats by `add_file_format`.

This module does not depend on Qt.
"""
import collections
import csv
import datetime
import itertools
import os
import re
import numpy as np

__all__ = ["ReadError", "add_file_format", "detect_options", "find_filters",
           "preview_file", "read_file"]

FORMATS = {
    ".csv": "text", ".txt": "text", ".dat": "text", ".tsv": "text",
    ".asc": "text", ".npy": "npy", ".npz": "npz", ".mat": "mat",
    ".xlsx": "excel", ".xlsm": "excel"}

# The window tells at once that it reads files above this size (bytes)
LARGE_FILE = 1e6
# Formats from other packages: the function which reads the arrays, by name
_EXTRA = {}
# Files which are never text, and the extension of strid which reads them
_EXTENSIONS = {suffix: "strid-files" for suffix in (
    ".tdms", ".h5", ".hdf5", ".hdf", ".he5")}


def add_file_format(name, suffixes, find_variables):
    """Add a file format which `read_file` and the import dialog can read

    For formats where the measurements are arrays with names, as in a
    MATLAB file. The arrays are chosen and put together as for the numpy
    and MATLAB files: all arrays with one channel each and the same
    length, or the largest array with all the channels. An array named
    "t" or "time" is the time, and a value named "fs" the sampling rate.
    With groups which have different rates, name the values by the group:
    "a.fs" is the sampling rate of "a.acc1".
    A name such as "acc [m/s2]" gives the unit of the channel.

    Arguments
    ---------
    name : str
        Name of the format, for the option `format` of `read_file`
    suffixes : list[str]
        Extensions of the files, e.g. [".h5", ".hdf5"]
    find_variables : function
        Called with the path of a file, and returns a dictionary with the
        arrays of the file by name. A name with dots, e.g. "group.acc1",
        is shown in full when the array is chosen, and the part after the
        last dot is the name of the channel. Raise `ReadError` with a
        message for the user if the file can not be read.
    """
    if name in ("text", "npy", "npz", "mat", "excel"):
        raise ValueError("The format {0!r} is a part of strid".format(name))
    suffixes = [suffix.lower() if suffix.startswith(".")
                else "." + suffix.lower() for suffix in suffixes]
    if not suffixes:
        raise ValueError("Give the extensions of the files")
    for suffix, other in list(FORMATS.items()):
        if other == name:  # Added again, with other extensions
            del FORMATS[suffix]
    _EXTRA[name] = find_variables
    for suffix in suffixes:
        FORMATS[suffix] = name


def find_filters():
    """The filters of a file dialog, with all the formats which are read"""
    return "Measurements ({0});;All files (*)".format(
        " ".join("*" + suffix for suffix in FORMATS))


def has_variables(format):
    """True if the measurements of the format are arrays with names"""
    return format in ("npz", "mat") or format in _EXTRA


# The options of `read_file`, with their default values
DEFAULTS = dict(
    format=None, delimiter=None, decimal=None, skip_rows=0, header=None,
    time_column=None, fs=None, orientation=None, variable=None, sheet=None,
    columns=None, scale=1., unit="")


_UNEVEN = ("Uneven sampling: the time step varies between {0:.4g} and {1:.4g} s. "
           "The data is used as if it was sampled evenly at {2:.4g} Hz.")


class ReadError(ValueError):
    """The file could not be read as measurements"""


class Data(object):
    """Content of a file

    Attributes
    ----------
    data : 2darray
        Each row is a channel
    fs : float
        Sampling rate (Hz)
    names, units, kinds : list[str]
        Name, unit and kind ("output" or "input") of each channel
    warnings : list[str]
        Problems with the sampling
    options : dict
        The options which were used, including those which were detected
    """
    def __init__(self, data, fs, names, units, kinds, warnings, options):
        self.data, self.fs, self.names = data, fs, names
        self.units, self.kinds = units, kinds
        self.warnings, self.options = warnings, options


def is_slow(paths):
    """True if it takes about half a second or more to read the files

    An Excel file takes ten times longer than other files of its size.
    """
    size = 0.
    for path in paths:
        try:
            size += os.path.getsize(path)*(
                10. if path.lower().endswith((".xlsx", ".xlsm")) else 1.)
        except OSError:
            pass
    return size > LARGE_FILE


def find_format(path, format=None):
    if format is not None:
        if format not in set(FORMATS.values()):
            raise ReadError("Unknown format {0!r}, use one of: {1}".format(
                format, ", ".join(sorted(set(FORMATS.values())))))
        return format
    suffix = os.path.splitext(path)[1].lower()
    if suffix in _EXTENSIONS and suffix not in FORMATS:
        raise ReadError(
            "Files of the type {0} are read by the extension {1}, which is "
            "not installed. See Extensions in the guide.".format(
                suffix, _EXTENSIONS[suffix]))
    return FORMATS.get(suffix, "text")


# Cells of text files and Excel sheets

# Date and time, only a date, or only a time of the day. The day is before the
# month when the year is last, unless that is not possible.
_DATE = re.compile(
    r"(?:(?:(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"
    r"|(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2}))(?:[T\s]+|$))?"
    r"(?:(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?\s*([AaPp][Mm])?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)?")
_UNIT = re.compile(
    r"(-|%|°?c|g|m?gal|m?v|k?hz|m?rad|deg|°|[kmµu]?s|sec|seconds|min|"
    r"[kmµuc]?m|[kmµuc]?m/s|[kmµuc]?m/s(\^|\*\*)?[2²]|[kmµuc]?m/s/s|"
    r"[mµu]g|m/sec2|(deg|m?rad)/s|[km]?n|[km]?nm|[kmg]?pa|[µu]?(strain|e|ε))",
    re.IGNORECASE)
_MISSING = ("nan", "na", "n/a", "null", "-")


class _Cells(object):
    """Values of the cells of a table

    Date and time become seconds, from the first day which is met.
    """
    def __init__(self, decimal="."):
        self.decimal, self._day = decimal, None

    def find_seconds(self, cell):
        """Seconds of a cell with date or time, None if it has not"""
        if isinstance(cell, datetime.datetime):
            cell = cell.isoformat(" ")
        elif isinstance(cell, (datetime.date, datetime.time)):
            cell = cell.isoformat()
        elif not isinstance(cell, str):
            return None
        match = _DATE.fullmatch(cell.strip())
        if match is None or not match.group(0):
            return None
        y, m, d, d2, m2, y2, hour, minute, second, part, half = match.groups()
        day = 0
        if y is None and y2 is not None:
            y, m, d = y2 if len(y2) == 4 else "20" + y2, m2, d2
            if int(m) > 12:
                m, d = d, m
        try:
            if y is not None:
                day = datetime.date(int(y), int(m), int(d)).toordinal()
                self._day = day if self._day is None else self._day
                day -= self._day
        except ValueError:  # Not a date
            return None
        hour = int(hour or 0)
        if half:
            hour = hour % 12 + (12 if half.lower() == "pm" else 0)
        return (86400*day + 3600*hour + 60*int(minute or 0)
                + int(second or 0) + float("0." + (part or "0")))

    def to_number(self, cell):
        """The value, nan if it is missing. Raises a ValueError for text"""
        if cell is None:
            return np.nan
        if isinstance(cell, (int, float)):
            return float(cell)
        text = str(cell).strip().strip('"').strip()
        if text == "" or text.lower() in _MISSING:
            return np.nan
        try:
            return float(text.replace(",", ".") if self.decimal == ","
                         else text)
        except ValueError:
            seconds = self.find_seconds(cell)
            if seconds is None:
                raise
            return seconds

    def is_value(self, cell):
        """True for a number, a date or a time, also nan"""
        try:
            return not np.isnan(self.to_number(cell)) or (
                str(cell).strip().lower() in _MISSING)
        except ValueError:
            return False

    def is_data(self, row):
        """True for a row with measurements, which may have some text"""
        filled = [x for x in row if not _is_empty(x)]
        values = [x for x in filled if self.is_value(x)]
        return (len(values) > 0 and 2*len(values) >= len(filled)
                and (_is_empty(row[0]) or self.is_value(row[0]))
                and any(not np.isnan(self.to_number(x)) for x in values))

    def find_start(self, rows, width=None):
        """Number of the first of two rows with data, None without any"""
        def is_good(row):
            return self.is_data(row) and (width is None or len(row) == width)
        # Only the rows down to the start are looked at, there may be many
        first = None
        for i, row in enumerate(rows):
            if all(map(_is_empty, row)):
                continue
            if not is_good(row):
                first = None
            elif first is None:
                first = i
            else:
                return first
        return first


def _is_empty(cell):
    return cell is None or (isinstance(cell, str) and not cell.strip())


def _is_units(row):
    """True for a row such as "s, m/s2, m/s2" below the names"""
    cells = [str(x).strip().strip("[]()").strip() for x in row
             if not _is_empty(x)]
    return len(cells) > 0 and all(map(_UNIT.fullmatch, cells))


def _find_header(rows, start):
    """Number of the row with the names, above the data, None without one"""
    above = [i for i in range(start) if not all(map(_is_empty, rows[i]))]
    if not above:
        return None
    if len(above) > 1 and _is_units(rows[above[-1]]) and (
            len(rows[above[-2]]) == len(rows[above[-1]])
            and not _is_units(rows[above[-2]])):
        return above[-2]
    return above[-1]


def _find_names(header, below, width):
    """Names from the header, with the units from a row below it

    There are no names if their number does not fit the data, since they could
    belong to other channels.
    """
    names = ["" if x is None else str(x).strip() for x in header]
    while len(names) > width and not names[-1]:
        names.pop()
    if len(names) == width - 1:  # A separator after the values only
        names.append("")
    if len(names) != width:
        return None
    for row in below:
        if _is_units(row) and len(row) <= width:
            units = ["" if x is None else str(x).strip().strip("[]()")
                     for x in row]
            names = [name if not unit or not name or _split_unit(name)[1]
                     else "{0} [{1}]".format(name, unit)
                     for name, unit in zip(
                         names, units + [""]*(width - len(units)))]
            break
    return names


def _make_table(rows, numbers, width, cells, warnings):
    """Array from the cells, where text is missing values"""
    if {type(x) for row in rows for x in row} <= {float, int}:
        return np.array(rows, dtype=float)  # Fast, for many rows
    table, texts = np.full((len(rows), width), np.nan), []
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            try:
                table[i, j] = cells.to_number(cell)
            except ValueError:
                texts.append((i, j))
    # A column of only text is left out later
    is_text = np.isnan(table).all(axis=0)
    texts = [(i, j) for i, j in texts if not is_text[j]]
    if texts:
        i, j = texts[0]
        warnings.append(
            "{0} values are text and are read as missing, the first is {1!r} "
            "in row {2}.".format(len(texts), str(rows[i][j]), numbers[i]+1))
    return table


def sort_names(names):
    """Sort names of files with numbers, e.g. "day 2" before "day 10\""""
    def find_key(name):
        parts = re.split(r"(\d+)", str(name).lower())
        return [int(x) if x.isdecimal() else x for x in parts]
    return sorted(names, key=find_key)


def _drop_last_rows(rows, is_complete, warnings):
    """Leave out text after the data, or a last row which was cut off"""
    count = len(rows)
    while count > 1 and len(rows) - count < 20 and not is_complete(
            rows[count-1]):
        count -= 1
    dropped = len(rows) - count
    if dropped == 0 or not is_complete(rows[count-1]):
        return len(rows)
    warnings.append(
        "The last row is not complete, and is left out." if dropped == 1 else
        "The last {0} rows are not complete, and are left out.".format(
            dropped))
    return count


# Text files

def _read_lines(path, limit=None):
    with open(path, "rb") as fp:
        start = fp.read(2)
    encodings = ("utf-16",) if start in (b"\xff\xfe", b"\xfe\xff") else (
        "utf-8-sig", "latin-1")
    for encoding in encodings:
        try:
            with open(path, encoding=encoding) as fp:
                if limit is None:
                    return fp.read().split("\n")
                return [line.rstrip("\n")
                        for line in itertools.islice(fp, limit)]
        except UnicodeError:
            continue
    raise ReadError("The file is not a text file")


def _split(line, delimiter):
    if delimiter == " ":
        return line.split()
    return [x.strip() for x in next(csv.reader(
        [line], delimiter=delimiter, skipinitialspace=True), [])]


def _find_width(rows):
    """The most common number of cells in a row, and how common it is"""
    if not rows:
        return 0, 0.
    width, count = collections.Counter(map(len, rows)).most_common(1)[0]
    return width, count/len(rows)


def _find_decimal(rows):
    cells = [x for row in rows for x in row
             if _Cells().find_seconds(x) is None]
    return "," if any("," in x for x in cells) and not any(
        "." in x for x in cells) else "."


def _find_delimiter(lines, decimal):
    for limit in (.9, .3):  # The lowest part of the cells with values
        for delimiter in (";", "\t", ",", " "):
            rows = [_split(line, delimiter) for line in lines]
            width, common = _find_width(rows)
            if width < 2 or common < .8:
                continue
            cells = _Cells(decimal or _find_decimal(rows))
            values = [_is_empty(x) or cells.is_value(x)
                      for row in rows for x in row if len(row) == width]
            if np.mean(values) >= limit:
                return delimiter
    return " "


def detect_text_options(lines, delimiter=None, decimal=None, skip_rows=None,
                        header=None):
    """Find the delimiter, decimal mark, lines to skip and header of a text

    Arguments
    ---------
    lines : list[str]
        The first lines of the file
    delimiter, decimal, skip_rows, header
        Values which are known, the others are detected

    Returns
    -------
    dict
        With "delimiter", "decimal", "skip_rows" and "header"
    """
    sample = [line for line in lines if line.strip()][-20:]
    if delimiter is None:
        delimiter = _find_delimiter(sample, decimal)
    rows = [_split(line, delimiter) for line in sample]
    if decimal is None:
        decimal = _find_decimal(rows)
    cells, width = _Cells(decimal), _find_width(rows)[0]
    if skip_rows is None:
        rows = [_split(line, delimiter) for line in lines]
        first = cells.find_start(rows, width)
        first = len(rows) if first is None else first
        names = None if header is False else _find_header(rows, first)
        if header is None:
            header = names is not None
        skip_rows = first if names is None else names
    elif header is None:
        header = skip_rows < len(lines) and not cells.is_data(
            _split(lines[skip_rows], delimiter) or [""])
    return dict(delimiter=delimiter, decimal=decimal, skip_rows=skip_rows,
                header=bool(header))


def _split_header(line, delimiter, width):
    """Names in a line, which may be a comment"""
    match = re.match(r"\s*[#%]+\s*", line)
    if match and not re.search("[#%]", line[match.end():]):
        line = line[match.end():]
    if delimiter != " ":
        return _split(line, delimiter)
    # Names with spaces, or with the unit after a space
    for pattern in (r"\s+", r"\s+(?=[^\[(])", r"\s{2,}|\t"):
        names = re.split(pattern, line.strip())
        if len(names) == width:
            return names
    return line.split()


def _read_text(path, options, warnings):
    lines = _read_lines(path)
    known = [options[key] for key in ("delimiter", "decimal", "skip_rows",
                                      "header")]
    known[2] = known[2] or None
    for count in (200, 5000):  # The text before the data may be long
        found = detect_text_options(lines[:count], *known)
        if _Cells(found["decimal"]).find_start(
                [_split(x, found["delimiter"]) for x in lines[:count]]
                ) is not None:
            break
    options.update(found)
    decimal, delimiter = options["decimal"], options["delimiter"]
    cells = _Cells(decimal)
    numbers = [i for i in range(options["skip_rows"], len(lines))
               if lines[i].strip()]
    header = None
    if options["header"] and numbers:
        header, numbers = lines[numbers[0]], numbers[1:]
    head = [_split(lines[i], delimiter) for i in numbers[:200]]
    width = _find_width(head[-20:])[0]
    start = cells.find_start(head, width)
    if start is None:
        raise ReadError("There are no rows with numbers in the file")
    below, numbers = head[:start], numbers[start:]
    names = None if header is None else _find_names(
        _split_header(header, delimiter, width), below, width)

    def is_complete(number):
        row = _split(lines[number], delimiter)
        return len(row) == width and cells.is_data(row)
    numbers = numbers[:_drop_last_rows(numbers, is_complete, warnings)]
    rows = [lines[i] for i in numbers]
    if delimiter != " " and all(
            row.rstrip(" ").endswith(delimiter) for row in rows) and (
                names is None or not names[-1]):
        # A separator after the last value
        rows, width = [row.rstrip(" ")[:-1] for row in rows], width - 1
        names = names and names[:-1]
    first = _split(rows[0], delimiter)
    dates = [i for i, x in enumerate(first)
             if cells.find_seconds(x) is not None]
    try:
        # Fast, but only when all cells have values
        if decimal == "," and delimiter == ",":
            raise ValueError
        table = np.loadtxt(
            [row.replace(",", ".") for row in rows] if decimal == ","
            else rows, delimiter=None if delimiter == " " else delimiter,
            quotechar='"', comments=None, ndmin=2,
            converters={i: cells.to_number for i in dates} or None)
    except ValueError:
        rows = [_split(row, delimiter) for row in rows]
        for number, row in zip(numbers, rows):
            while len(row) > width and not row[-1]:
                row.pop()
            if len(row) != width:
                raise ReadError(
                    "The rows do not have the same number of columns: line "
                    "{0} has {1}, and the others {2}".format(
                        number+1, len(row), width))
        table = _make_table(rows, numbers, width, cells, warnings)
    return table, names, dates


# Arrays in numpy and MATLAB files

def _find_fields(name, value):
    """The numeric arrays in a MATLAB variable, also inside structures"""
    if not isinstance(value, np.ndarray):
        return {}
    if value.dtype.names and value.size == 1:
        out = {}
        for field in value.dtype.names:
            out.update(_find_fields("{0}.{1}".format(name, field),
                                    value.ravel()[0][field]))
        return out
    return {name: value} if value.dtype.kind in "fiubc" else {}


def _find_datasets(group):
    """The same for a file of version 7.3"""
    import h5py
    out = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset) and item.dtype.kind in "fiu" and (
                not name.startswith("#")  # The cells of cell arrays
                and item.attrs.get("MATLAB_class") != b"char"
                and not item.attrs.get("MATLAB_empty")):
            # MATLAB stores the arrays with the axes in the opposite order
            out[name.replace("/", ".")] = np.array(item).T
    group.visititems(visit)
    return out


def _find_variables(path, format):
    """The numeric arrays in a file, by name

    The fields of a MATLAB structure have names such as "data.acc".
    """
    if format in _EXTRA:
        return {str(name): np.asarray(value)
                for name, value in _EXTRA[format](path).items()}
    if format == "npy":
        return {"": np.load(path, allow_pickle=False)}
    if format == "npz":
        with np.load(path, allow_pickle=False) as fp:
            out = {}
            for name in fp.files:
                try:
                    out[name] = fp[name]
                except ValueError:  # Objects, which need pickle
                    continue
            return out
    import scipy.io
    try:
        content = scipy.io.loadmat(path, squeeze_me=False)
    except NotImplementedError as error:
        try:
            import h5py
        except ImportError:
            raise ReadError(
                "This is a MATLAB file of version 7.3, which needs the "
                "package h5py: pip install h5py") from error
        with h5py.File(path, "r") as fp:
            return _find_datasets(fp)
    out = {}
    for name, value in content.items():
        if not name.startswith("__"):
            out.update(_find_fields(name, value))
    return out


def _last_part(name):
    return name.split(".")[-1]


_TIMES = ("t", "time")  # Names of arrays with the time


def _choose_variables(variables, chosen):
    """Names of the arrays with the measurements"""
    if chosen is not None:
        names = [chosen] if isinstance(chosen, str) else list(chosen)
        missing = [name for name in names if name not in variables]
        if missing:
            raise ReadError(
                "There is no variable {0!r} in the file, it has: {1}".format(
                    missing[0], ", ".join(sorted(variables)) or "none"))
        return names
    arrays = {name: value for name, value in variables.items()
              if value.ndim in (1, 2) and value.size > 1}
    if not arrays:
        raise ReadError("There are no arrays with measurements in the file")
    # The names which are used in the examples of strid
    if "y" in arrays:
        return ["u", "y"] if "u" in arrays else ["y"]
    largest = max(arrays, key=lambda name: arrays[name].size)
    size = arrays[largest].size
    if max(arrays[largest].shape) < size:
        return [largest]
    # One array for each channel
    names = [name for name, value in arrays.items()
             if value.size == max(value.shape) == size
             and _last_part(name).lower() not in _TIMES]
    return names or [largest]


def _find_scalar(variables, names, chosen=""):
    """A value of the file by its name, e.g. the sampling rate

    With values of the name in several groups, such as "a.fs" and "b.fs",
    the one of the group of the chosen array is used ("a.fs" for "a.y").
    A value of another group is only used if there is no doubt: if all the
    values of the name are equal.
    """
    for name in names:
        found = {}
        for key, value in variables.items():
            if _last_part(key) == name and np.size(value) == 1:
                found[key[:-len(name)]] = float(np.real(np.ravel(value)[0]))
        above = [group for group in found if chosen.startswith(group)]
        if above:
            return found[max(above, key=len)]
        if len(set(found.values())) == 1:
            return found.popitem()[1]
    return None


# Excel

def _read_excel(path, options, warnings):
    try:
        import openpyxl
    except ImportError as error:
        raise ReadError("Excel files need the package openpyxl: "
                        "pip install openpyxl") from error
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if options["sheet"] is None:
            options["sheet"] = book.sheetnames[0]
        if options["sheet"] not in book.sheetnames:
            raise ReadError(
                "There is no sheet {0!r} in the file, it has: {1}".format(
                    options["sheet"], ", ".join(book.sheetnames)))
        rows = [list(row) for row in book[options["sheet"]].iter_rows(
            values_only=True)]
    finally:
        book.close()
    cells = _Cells()
    numbers = [i for i in range(options["skip_rows"], len(rows))
               if not all(map(_is_empty, rows[i]))]
    rows = [rows[i] for i in numbers]
    width = max((max((j+1 for j, x in enumerate(row) if not _is_empty(x)),
                     default=0) for row in rows), default=0)
    rows = [(row + [None]*width)[:width] for row in rows]
    start = cells.find_start(rows)
    if start is None:
        raise ReadError("There are no rows with numbers in the sheet")
    header = None if options["header"] is False else _find_header(rows, start)
    if options["header"] and header is None:  # Names which are numbers
        header, start = 0, 1
    options["header"] = header is not None
    names = None if header is None else _find_names(
        rows[header], rows[header+1:start], width)
    rows, numbers = rows[start:], numbers[start:]
    count = _drop_last_rows(rows, cells.is_data, warnings)
    rows, numbers = rows[:count], numbers[:count]
    if not rows:
        raise ReadError("There are no rows with numbers in the sheet")
    table = _make_table(rows, numbers, width, cells, warnings)
    dates = [i for i, x in enumerate(rows[0])
             if cells.find_seconds(x) is not None]
    return table, names, dates


def list_sheets(path):
    """Names of the sheets in an Excel file"""
    try:
        import openpyxl
    except ImportError as error:
        raise ReadError("Excel files need the package openpyxl: "
                        "pip install openpyxl") from error
    book = openpyxl.load_workbook(path, read_only=True)
    try:
        return list(book.sheetnames)
    finally:
        book.close()


def list_variables(path, format=None):
    """Names and shapes of the arrays in a numpy or MATLAB file"""
    format = find_format(path, format)
    if format != "npy" and not has_variables(format):
        return {}
    return {name: value.shape for name, value in _find_variables(
        path, format).items()}


def find_sampling(time):
    """Sampling rate (Hz) from the time of the samples

    Returns
    -------
    fs : float
    is_even : bool
        False if the time step varies, apart from few digits in the time

    Raises
    ------
    ReadError
        If the time does not increase
    """
    dt = np.diff(time)
    if not np.isfinite(dt).all():
        raise ReadError("The time column has missing values")
    mean, median = dt.mean(), np.median(dt)
    # The deviation is at least half a step if samples are missing. It can be
    # larger when the time has few digits, but then many of the steps differ.
    grid = time[0] + mean*np.arange(len(time))
    many = np.mean(np.abs(dt - median) > .01*mean) > .05
    is_grid = mean > 0 and dt.min() >= 0 and (
        np.abs(time - grid).max() < (1.5 if many else .25)*mean)
    if not is_grid and median <= 0:
        raise ReadError(
            "The time column does not increase, or has too few digits. Give "
            "the sampling rate instead, without a time column.")
    is_even = is_grid and (
        np.abs(dt - mean).max() <= .01*mean
        or len(np.unique(np.round(dt/mean, 3))) <= 2)
    # The mean step is more exact when the time has few digits, the median is
    # not disturbed by gaps
    return float("{0:.6g}".format(1/(mean if is_grid else median))), is_even


def _find_steps(time):
    dt = np.diff(time)
    return dt.min(), dt.max()


def _split_unit(name):
    """Name and unit from a heading such as "acc1 [m/s2]" or "acc1 (g)" """
    name = name.strip()
    for opening, closing in ("[]", "()"):
        if name.endswith(closing) and opening in name:
            start = name.rindex(opening)
            if start > 0:
                return name[:start].strip(), name[start+1:-1].strip()
    return name, ""


def read_file(path, **options):
    """Read measurements from a file

    The format is found from the extension of the file: text (.csv, .txt,
    .dat, .tsv), numpy (.npy, .npz), MATLAB (.mat) and Excel (.xlsx).

    Arguments
    ---------
    path : str
    format : Optional[str]
        "text", "npy", "npz", "mat" or "excel", instead of the extension.
        Other packages can add formats, see `add_file_format`.
    delimiter : Optional[str]
        Between the values of a text file, e.g. ",", ";", "\\t" or " " for
        any number of spaces. It is detected by default.
    decimal : Optional[str]
        Decimal mark of a text file, "." or ",". It is detected by default.
    skip_rows : int
        Number of rows before the header or the data. Rows of text before
        the data are skipped by default.
    header : Optional[bool]
        True if the first row has the names of the channels, such as
        "acc1 [m/s2]". It is detected by default.
    time_column : Optional[int]
        Number of the column (or row) with the time in seconds, from 0. The
        sampling rate is found from it, and it is not a channel. It can also
        have the date and time, e.g. "2024-05-01 12:00:00.02".
    fs : Optional[float]
        Sampling rate (Hz), needed without a time column. A numpy or MATLAB
        file may have it as a variable named "fs".
    orientation : Optional[str]
        "columns" if each channel is a column and "rows" if each is a row.
        By default columns in text and Excel files, and the longest axis is
        time in arrays.
    variable : Optional[str or list[str]]
        Names of the arrays in a numpy or MATLAB file. By default "y", and
        "u" as inputs if it exists, else the largest array, or all the
        arrays with one channel each. An array in a MATLAB structure is
        named by both, e.g. "data.acc".
    sheet : Optional[str]
        Name of the sheet in an Excel file, by default the first
    columns : Optional[list[int]]
        Numbers of the channels to read, from 0 and after the time column
        is removed. All by default.
    scale : float
        All values are multiplied by this
    unit : str
        Unit of the values after scaling, for the channels which have none
        in the header

    Returns
    -------
    Data
        With `data` (one row for each channel), `fs`, `names`, `units`,
        `kinds`, `warnings` and the `options` which were used.

    Raises
    ------
    ReadError
        With a description of what is wrong
    """
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ReadError("Unknown option {0!r}, the options are: {1}".format(
            sorted(unknown)[0], ", ".join(DEFAULTS)))
    options = dict(DEFAULTS, **options)
    if not os.path.exists(path):
        raise ReadError("The file {0} does not exist".format(path))
    format = options["format"] = find_format(path, options["format"])
    fs, names, kinds, dates, warnings = options["fs"], None, None, [], []
    try:
        if format in ("text", "excel"):
            read = _read_text if format == "text" else _read_excel
            table, names, dates = read(path, options, warnings)
            if options["orientation"] is None:
                options["orientation"] = "columns"
            if options["orientation"] == "columns":
                table = table.T
        else:
            variables = _find_variables(path, format)
            chosen = _choose_variables(variables, options["variable"])
            options["variable"] = chosen if len(chosen) > 1 else chosen[0]
            if any(np.iscomplexobj(variables[name]) for name in chosen):
                raise ReadError("The values are complex numbers, and "
                                "measurements must be real")
            arrays = [np.atleast_2d(np.asarray(variables[name], dtype=float))
                      for name in chosen]
            if options["orientation"] is None:
                options["orientation"] = (
                    "rows" if arrays[0].shape[1] >= arrays[0].shape[0]
                    else "columns")
                if all(min(x.shape) == 1 for x in arrays):
                    arrays = [x.reshape(1, -1) for x in arrays]
                    options["orientation"] = "rows"
            if options["orientation"] == "columns":
                arrays = [x.T for x in arrays]
            if len(set(x.shape[1] for x in arrays)) != 1:
                raise ReadError("The variables {0} do not have the same "
                                "number of samples".format(", ".join(chosen)))
            table = np.vstack(arrays)
            if len(chosen) > 1 or chosen[0]:
                names, kinds = [], []
                for name, x in zip(chosen, arrays):
                    # The unit of a matrix is the unit of each channel
                    name, unit = _split_unit(_last_part(name))
                    unit = " [{0}]".format(unit) if unit else ""
                    names += [name + unit] if len(x) == 1 and name not in (
                        "u", "y") else ["{0}{1}{2}".format(name, i+1, unit)
                                        for i in range(len(x))]
                    kinds += ["input" if name == "u" else "output"]*len(x)
            if fs is None:
                fs = _find_scalar(
                    variables, ("fs", "Fs", "sampling_rate"), chosen[0])
                if fs is None:
                    dt = _find_scalar(variables, ("dt", "Ts"), chosen[0])
                    fs = None if not dt else 1/dt
            if fs is None and options["time_column"] is None:
                for name, value in variables.items():
                    if (_last_part(name).lower() in _TIMES and name not in
                            chosen and np.size(value) == table.shape[1]):
                        fs, is_even = find_sampling(
                            np.ravel(value).astype(float))
                        if not is_even:
                            warnings.append(_UNEVEN.format(
                                *_find_steps(np.ravel(value)), fs))
    except ReadError:
        raise
    except (OSError, ValueError, KeyError, IndexError) as error:
        raise ReadError("The file can not be read: {0}".format(
            error)) from error
    if table.ndim != 2 or table.shape[1] < 2:
        raise ReadError("There must be at least two samples in the file")
    time_column = options["time_column"]
    if time_column is not None:
        if not -len(table) <= time_column < len(table):
            raise ReadError("There is no column {0} for the time".format(
                time_column))
        time_column %= len(table)
        time = table[time_column]
        keep = [i for i in range(len(table)) if i != time_column]
        table = table[keep]
        if names is not None:
            names = [names[i] for i in keep if i < len(names)]
        if kinds is not None:
            kinds = [kinds[i] for i in keep]
        rate, is_even = find_sampling(time)
        if options["fs"] is None:
            fs = rate
        if not is_even:
            warnings.append(_UNEVEN.format(*_find_steps(time), fs))
    else:
        keep = range(len(table))
    if fs is None:
        raise ReadError("Give the sampling rate, or the column with the time")
    if not fs > 0:
        raise ReadError("The sampling rate must be positive")
    if format in ("text", "excel") and options["orientation"] == "columns":
        # Columns without numbers, and another column with date or time
        used = [k for k, i in enumerate(keep) if np.isfinite(table[k]).any()
                and (time_column is None or i not in dates)]
        lost = [names[k] for k in range(len(keep))
                if names is not None and len(names) == len(table)
                and k not in used and names[k]]
        if lost and used:
            warnings.append("Left out, since they are not measurements: "
                            "{0}.".format(", ".join(lost)))
        if names is not None:
            names = [names[k] for k in used if k < len(names)]
        table = table[used]
    if len(table) == 0:
        raise ReadError("There are no channels in the file")
    count = len(table)
    if names is None or len(names) != count:
        names = ["ch{0}".format(i+1) for i in range(count)]
    names, units = map(list, zip(*map(_split_unit, names)))
    names = [name or "ch{0}".format(i+1) for i, name in enumerate(names)]
    # The names are used to find the channels, and must be different
    seen = {}
    for i, name in enumerate(names):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[i] = "{0}_{1}".format(name, seen[name])
    units = [unit or options["unit"] for unit in units]
    kinds = kinds or ["output"]*count
    if options["columns"] is not None:
        try:
            columns = [range(count)[i] for i in options["columns"]]
        except IndexError as error:
            raise ReadError("There are only {0} channels in the file".format(
                count)) from error
        table = table[columns]
        names, units, kinds = ([x[i] for i in columns]
                               for x in (names, units, kinds))
    data = np.ascontiguousarray(table*options["scale"])
    return Data(data, float(fs), names, units, kinds, warnings, options)


def preview_file(path, rows=30, **options):
    """The first rows of a file as text, to choose the options from

    Returns
    -------
    list[list[str]] or list[str]
        The first lines of a text file, the first rows of an Excel sheet as
        lists of cells, or the names and shapes of the arrays in a numpy or
        MATLAB file.
    """
    format = find_format(path, options.get("format"))
    if format == "text":
        return _read_lines(path, rows)
    if format == "excel":
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = book[options.get("sheet") or book.sheetnames[0]]
            return ["\t".join("" if x is None else str(x) for x in row)
                    for row in sheet.iter_rows(max_row=rows, values_only=True)]
        finally:
            book.close()
    return ["{0}: {1}".format(
        name or "array", "array with shape {0}".format(shape)
        if np.prod(shape) != 1 else "one value")
        for name, shape in list_variables(path, format).items()]


def detect_options(path, **options):
    """The options which `read_file` uses for a file, also if it fails

    Returns
    -------
    options : dict
    error : str
        What is missing or wrong, empty if the file can be read
    """
    try:
        return read_file(path, **options).options, ""
    except ReadError as error:
        found = dict(DEFAULTS, **options)
        found["format"] = find_format(path, options.get("format"))
        if found["format"] == "text":
            try:
                found.update(detect_text_options(
                    _read_lines(path, 200), found["delimiter"], None,
                    found["skip_rows"] or None, found["header"]))
            except ReadError:
                pass
        return found, str(error)
