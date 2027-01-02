# -*- coding: utf-8 -*-
"""TDMS and HDF5 files in the user interface of strid

The formats are added when this package is imported, and by `setup` when
strid-gui starts. After that, `strid.gui.read_file`,
`Project.load_recording` and File > Import data read the files.
"""
import re
import numpy as np
from strid.gui import ReadError, add_file_format

__all__ = ["find_hdf5_variables", "find_tdms_variables", "setup"]
__version__ = "0.1.0"

# Names of a value with the sampling rate (Hz), and with the time step (s)
_RATES = ("fs", "Fs", "sampling_rate", "sample_rate", "samplerate")
_STEPS = ("dt", "Ts", "wf_increment")
_UNITS = ("unit", "units", "unit_string", "NI_UnitDescription")
# A number as text, with a unit which tells if it is a rate or a time step
_RATE = re.compile(
    r"\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(k?Hz|ms|s)?\s*$",
    re.IGNORECASE)
_SCALES = {"khz": 1e3, "ms": 1e-3}


def _clean(text):
    """A dot divides a name in its parts, and can not be inside a part"""
    return str(text).strip().replace(".", "_")


def _find_text(properties, names):
    for name in names:
        value = properties.get(name)
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _find_rate(properties):
    """Sampling rate (Hz) from the properties of a channel or a file"""
    for names, is_step in ((_RATES, False), (_STEPS, True)):
        for name in names:
            try:
                value = np.ravel(properties.get(name))[0]
            except IndexError:
                continue
            if isinstance(value, bytes):
                value = value.decode("utf-8", "replace")
            if isinstance(value, str):  # Such as "100 Hz" or "10 ms"
                found = _RATE.match(value)
                if not found:
                    continue
                unit = (found.group(2) or "").lower()
                value = float(found.group(1))*_SCALES.get(unit, 1.)
                is_step = unit.endswith("s") if unit else is_step
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0:
                return 1./value if is_step else value
    return None


def _add_unit(name, unit):
    unit = unit.replace(".", "·").replace("[", "(").replace("]", ")")
    return "{0} [{1}]".format(name, unit) if unit else name


def _add_rates(out, rates):
    """The sampling rate of each group as a value, such as deck.fs"""
    for group, rate in rates.items():
        out["{0}.fs".format(group) if group else "fs"] = np.array(rate)


def find_tdms_variables(path):
    """The channels of a TDMS file, by the names "group.channel [unit]"

    The value "group.fs" is the sampling rate of a group, if its channels
    which have a time step (the property wf_increment) have the same one.
    A channel with date and time is read as seconds from its first value.

    Arguments
    ---------
    path : str

    Returns
    -------
    dict
        One array for each channel with numbers
    """
    try:
        from nptdms import TdmsFile
    except ImportError as error:
        raise ReadError("TDMS files need the package npTDMS: "
                        "pip install npTDMS") from error
    out, rates = {}, {}
    with TdmsFile.open(path) as file:
        for group in file.groups():
            found = set()
            for channel in group.channels():
                kind = np.dtype(channel.dtype).kind
                if len(channel) < 2 or kind not in "fiuM":
                    continue
                name = _add_unit(
                    "{0}.{1}".format(_clean(group.name), _clean(channel.name)),
                    _find_text(channel.properties, _UNITS))
                values = channel[:]
                if kind == "M":  # Date and time, as seconds from the start
                    values = (values - values[0])/np.timedelta64(1, "s")
                out[name] = np.asarray(values, dtype=float)
                found.add(_find_rate(channel.properties))
            found.discard(None)
            if len(found) == 1:
                rates[_clean(group.name)] = found.pop()
    _add_rates(out, rates)
    return out


def find_hdf5_variables(path):
    """The arrays with numbers of an HDF5 file, by the names "group.name"

    An array gets its unit in the name, if it has an attribute named "unit"
    or "units". The value "group.fs" is the sampling
    rate of a group, if the group or an array in it has an attribute named
    e.g. "fs", "sampling_rate" or "dt", or if it has a single value with
    such a name. The value "fs" is the same for the file.

    Arguments
    ---------
    path : str

    Returns
    -------
    dict
        One array for each dataset with numbers, with one or two axes
    """
    try:
        import h5py
    except ImportError as error:
        raise ReadError("HDF5 files need the package h5py: "
                        "pip install h5py") from error
    out, rates = {}, {}

    def visit(name, item):
        parts = [_clean(part) for part in name.split("/")]
        is_dataset = isinstance(item, h5py.Dataset)
        # The attributes of an array are for the arrays beside it as well
        group = ".".join(parts[:-1] if is_dataset else parts)
        rate = _find_rate(item.attrs)
        if rate is not None:
            rates.setdefault(group, rate)
        if not is_dataset or item.dtype.kind not in "fiu" or item.ndim > 2:
            return
        key, values = ".".join(parts), np.array(item)
        if item.size == 1:
            # A value with the sampling rate or the time step
            rate = _find_rate({name.split("/")[-1]: values})
            if rate is not None:
                rates[group] = rate
        else:
            out[_add_unit(key, _find_text(item.attrs, _UNITS))] = values
    with h5py.File(path, "r") as file:
        rate = _find_rate(file.attrs)
        if rate is not None:
            rates[""] = rate
        file.visititems(visit)
    _add_rates(out, rates)
    return out


def _add_formats():
    add_file_format("tdms", [".tdms"], find_tdms_variables)
    add_file_format("hdf5", [".h5", ".hdf5", ".hdf", ".he5"],
                    find_hdf5_variables)


def setup(window):
    """Called by strid-gui when it starts, see strid.gui._extensions"""
    _add_formats()


_add_formats()
