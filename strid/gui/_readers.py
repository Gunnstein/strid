# -*- coding: utf-8 -*-
"""Read measurements from text, numpy, MATLAB and Excel files

This module does not depend on Qt.
"""
import csv
import io
import os
import numpy as np

__all__ = ["ReadError", "detect_options", "preview_file", "read_file"]

FORMATS = {
    ".csv": "text", ".txt": "text", ".dat": "text", ".tsv": "text",
    ".asc": "text", ".npy": "npy", ".npz": "npz", ".mat": "mat",
    ".xlsx": "excel", ".xlsm": "excel"}
FILTERS = ("Measurements (*.csv *.txt *.dat *.tsv *.asc *.npy *.npz *.mat "
           "*.xlsx *.xlsm);;All files (*)")

# The options of `read_file`, with their default values
DEFAULTS = dict(
    format=None, delimiter=None, decimal=None, skip_rows=0, header=None,
    time_column=None, fs=None, orientation=None, variable=None, sheet=None,
    columns=None, scale=1., unit="")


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


def find_format(path, format=None):
    if format is not None:
        if format not in set(FORMATS.values()):
            raise ReadError("Unknown format {0!r}, use one of: {1}".format(
                format, ", ".join(sorted(set(FORMATS.values())))))
        return format
    suffix = os.path.splitext(path)[1].lower()
    return FORMATS.get(suffix, "text")


# Text files

def _read_lines(path, limit=None):
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=encoding, newline="") as fp:
                if limit is None:
                    return fp.read().splitlines()
                lines = []
                for line in fp:
                    lines.append(line.rstrip("\r\n"))
                    if len(lines) >= limit:
                        break
                return lines
        except UnicodeDecodeError:
            continue
    raise ReadError("The file is not a text file")


def _split(line, delimiter):
    if delimiter == " ":
        return line.split()
    return [x.strip() for x in next(csv.reader([line], delimiter=delimiter))]


def _to_number(text, decimal):
    text = text.strip().strip('"')
    if decimal == ",":
        text = text.replace(",", ".")
    if text == "" or text.lower() in ("nan", "na", "n/a", "null", "-"):
        return np.nan
    return float(text)


def _is_number(text, decimal):
    try:
        _to_number(text, decimal)
    except ValueError:
        return False
    return text.strip() != ""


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
    rows = [line for line in lines if line.strip()]
    sample = rows[-min(len(rows), 20):]
    if delimiter is None:
        best = (0, " ")
        for candidate in (";", "\t", ",", " "):
            counts = [len(_split(line, candidate)) for line in sample]
            if counts and min(counts) == max(counts) and counts[0] > best[0]:
                # A comma may be the decimal mark, when another delimiter fits
                if candidate == "," and best[0] > 1:
                    continue
                best = (counts[0], candidate)
        delimiter = best[1]
    if decimal is None:
        decimal = "."
        if delimiter != "," and sample and any(
                "," in line for line in sample) and not any(
                    "." in line for line in sample):
            decimal = ","

    def is_data(line):
        fields = _split(line, delimiter)
        return bool(fields) and all(_is_number(x, decimal) or x == ""
                                    for x in fields) and any(
                                        _is_number(x, decimal) for x in fields)
    if skip_rows is None:
        # The data starts after the last line which is not numbers, the line
        # before it is the header
        first = 0
        for number, line in enumerate(lines):
            if line.strip() and not is_data(line):
                first = number + 1
        skip_rows = first
        if header is None:
            header = first > 0 and len(_split(
                lines[first-1], delimiter)) > 0
        if header:
            skip_rows = first - 1
    elif header is None:
        header = skip_rows < len(lines) and not is_data(lines[skip_rows])
    return dict(delimiter=delimiter, decimal=decimal, skip_rows=skip_rows,
                header=bool(header))


def _read_text(path, options):
    lines = _read_lines(path)
    options.update(detect_text_options(
        lines[:200], options["delimiter"], options["decimal"],
        options["skip_rows"] or None, options["header"]))
    rows = [line for line in lines[options["skip_rows"]:] if line.strip()]
    names = None
    if options["header"] and rows:
        names = _split(rows[0], options["delimiter"])
        rows = rows[1:]
    if not rows:
        raise ReadError("There are no rows with numbers in the file")
    decimal, delimiter = options["decimal"], options["delimiter"]
    if decimal == "." and delimiter != " ":
        try:
            table = np.genfromtxt(
                io.StringIO("\n".join(rows)), delimiter=delimiter,
                dtype=float, ndmin=2)
        except ValueError as error:
            raise ReadError("The rows do not have the same number of "
                            "columns: {0}".format(error)) from error
    else:
        try:
            values = [[_to_number(x, decimal) for x in _split(row, delimiter)]
                      for row in rows]
        except ValueError as error:
            raise ReadError(
                "A value is not a number: {0}".format(error)) from error
        if len(set(map(len, values))) != 1:
            raise ReadError("The rows do not have the same number of columns")
        table = np.array(values, dtype=float)
    return table, names


# Arrays in numpy and MATLAB files

def _find_variables(path, format):
    """The numeric arrays in a file, by name"""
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
            # MATLAB stores the arrays with the axes in the opposite order
            return {name: np.array(item).T for name, item in fp.items()
                    if isinstance(item, h5py.Dataset)
                    and item.dtype.kind in "fiu"}
    return {name: value for name, value in content.items()
            if not name.startswith("__") and isinstance(value, np.ndarray)
            and value.dtype.kind in "fiub"}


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
    return [max(arrays, key=lambda name: arrays[name].size)]


def _find_scalar(variables, names):
    for name in names:
        value = variables.get(name)
        if value is not None and np.size(value) == 1:
            return float(np.ravel(value)[0])
    return None


# Excel

def _read_excel(path, options):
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
    rows = rows[options["skip_rows"]:]
    rows = [row for row in rows if any(x is not None for x in row)]
    if not rows:
        raise ReadError("The sheet is empty")

    def is_data(row):
        return all(x is None or isinstance(x, (int, float)) for x in row)
    if options["header"] is None:
        options["header"] = not is_data(rows[0])
    names = None
    if options["header"]:
        names = ["" if x is None else str(x) for x in rows[0]]
        rows = rows[1:]
    width = max(map(len, rows)) if rows else 0
    try:
        table = np.array([[np.nan if x is None else float(x)
                           for x in row + [None]*(width - len(row))]
                          for row in rows], dtype=float)
    except (TypeError, ValueError) as error:
        raise ReadError("A cell is not a number: {0}".format(error)) from error
    # Columns without any numbers, e.g. after the last channel
    keep = ~np.isnan(table).all(axis=0)
    if names is not None:
        names = [name for name, k in zip(names, keep) if k]
    return table[:, keep], names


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
    if format not in ("npy", "npz", "mat"):
        return {}
    return {name: value.shape for name, value in _find_variables(
        path, format).items()}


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
        "text", "npy", "npz", "mat" or "excel", instead of the extension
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
        sampling rate is found from it, and it is not a channel.
    fs : Optional[float]
        Sampling rate (Hz), needed without a time column. A numpy or MATLAB
        file may have it as a variable named "fs".
    orientation : Optional[str]
        "columns" if each channel is a column and "rows" if each is a row.
        By default columns in text and Excel files, and the longest axis is
        time in arrays.
    variable : Optional[str or list[str]]
        Names of the arrays in a numpy or MATLAB file. By default "y", and
        "u" as inputs if it exists, else the largest array.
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
    fs, names, kinds = options["fs"], None, None
    try:
        if format in ("text", "excel"):
            table, names = (_read_text if format == "text" else _read_excel)(
                path, options)
            if options["orientation"] is None:
                options["orientation"] = "columns"
            if options["orientation"] == "columns":
                table = table.T
        else:
            variables = _find_variables(path, format)
            chosen = _choose_variables(variables, options["variable"])
            options["variable"] = chosen if len(chosen) > 1 else chosen[0]
            arrays = [np.atleast_2d(np.asarray(variables[name], dtype=float))
                      for name in chosen]
            if options["orientation"] is None:
                options["orientation"] = (
                    "rows" if arrays[0].shape[1] >= arrays[0].shape[0]
                    else "columns")
            if options["orientation"] == "columns":
                arrays = [x.T for x in arrays]
            if len(set(x.shape[1] for x in arrays)) != 1:
                raise ReadError("The variables {0} do not have the same "
                                "number of samples".format(", ".join(chosen)))
            table = np.vstack(arrays)
            if len(chosen) > 1 or chosen[0]:
                names, kinds = [], []
                for name, x in zip(chosen, arrays):
                    names += ["{0}{1}".format(name, i+1)
                              for i in range(len(x))]
                    kinds += ["input" if name == "u" else "output"]*len(x)
            if fs is None:
                fs = _find_scalar(variables, ("fs", "Fs", "sampling_rate"))
                if fs is None:
                    dt = _find_scalar(variables, ("dt", "Ts"))
                    fs = None if not dt else 1/dt
    except ReadError:
        raise
    except (OSError, ValueError, KeyError, IndexError) as error:
        raise ReadError("The file can not be read: {0}".format(
            error)) from error
    if table.ndim != 2 or table.shape[1] < 2:
        raise ReadError("There must be at least two samples in the file")
    warnings = []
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
        dt = np.diff(time)
        median = np.median(dt)
        if not np.isfinite(dt).all() or median <= 0:
            raise ReadError("The time column does not increase")
        is_even = np.abs(dt - median).max() <= .01*median
        if options["fs"] is None:
            # The mean step is more exact when the time has few digits, the
            # median is not disturbed by gaps
            fs = float("{0:.6g}".format(1/(dt.mean() if is_even else median)))
        if not is_even:
            warnings.append(
                "Uneven sampling: the time step varies between {0:.4g} and "
                "{1:.4g} s. The data is used as if it was sampled evenly at "
                "{2:.4g} Hz.".format(dt.min(), dt.max(), fs))
    if fs is None:
        raise ReadError("Give the sampling rate, or the column with the time")
    if not fs > 0:
        raise ReadError("The sampling rate must be positive")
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
    return ["{0}: array with shape {1}".format(name or "array", shape)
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
