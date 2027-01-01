# -*- coding: utf-8 -*-
"""TDMS and HDF5 files in the user interface of strid

The formats are added when this package is imported, and by `setup` when
strid-gui starts. After that, `strid.gui.read_file`,
`Project.load_recording` and File > Import data read the files.
"""
import numpy as np
from strid.gui import ReadError, add_file_format

__all__ = ["find_hdf5_variables", "find_tdms_variables", "setup"]
__version__ = "0.1.0"

# Names of a value with the sampling rate (Hz), and with the time step (s)
_RATES = ("fs", "Fs", "sampling_rate", "sample_rate", "samplerate")
_STEPS = ("dt", "Ts", "wf_increment")
_UNITS = ("unit", "units", "unit_string", "NI_UnitDescription")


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
                value = float(np.ravel(properties.get(name))[0])
            except (TypeError, ValueError, IndexError):
                continue
            if np.isfinite(value) and value > 0:
                return 1./value if is_step else value
    return None


def _add_unit(name, unit):
    unit = unit.replace(".", "·").replace("[", "(").replace("]", ")")
    return "{0} [{1}]".format(name, unit) if unit else name


def find_tdms_variables(path):
    """The channels of a TDMS file, by the names "group.channel [unit]"

    The value "fs" is the sampling rate, if the channels which have a time
    step (the property wf_increment) have the same one.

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
    out, rates = {}, set()
    with TdmsFile.open(path) as file:
        for group in file.groups():
            for channel in group.channels():
                if len(channel) < 2 or np.dtype(channel.dtype).kind not in (
                        "fiu"):
                    continue
                name = _add_unit(
                    "{0}.{1}".format(_clean(group.name), _clean(channel.name)),
                    _find_text(channel.properties, _UNITS))
                out[name] = np.asarray(channel[:], dtype=float)
                rates.add(_find_rate(channel.properties))
    rates.discard(None)
    if len(rates) == 1:
        out["fs"] = np.array(rates.pop())
    return out


def find_hdf5_variables(path):
    """The arrays with numbers of an HDF5 file, by the names "group.name"

    An array with one axis gets its unit in the name, if it has an
    attribute named "unit" or "units". The value "fs" is the sampling rate,
    if the file, a group or an array has an attribute named e.g. "fs",
    "sampling_rate" or "dt", or if there is a single value with such a name.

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
    out, rates = {}, []

    def visit(name, item):
        rate = _find_rate(item.attrs)
        if rate is not None:
            rates.append(rate)
        if not isinstance(item, h5py.Dataset) or item.dtype.kind not in (
                "fiu") or item.ndim > 2:
            return
        key = ".".join(_clean(part) for part in name.split("/"))
        values = np.array(item)
        if item.size == 1:
            # A value with the sampling rate or the time step
            last = name.split("/")[-1]
            rate = _find_rate({last: values})
            if rate is not None:
                rates.insert(0, rate)
        elif item.ndim == 1:
            out[_add_unit(key, _find_text(item.attrs, _UNITS))] = values
        else:
            out[key] = values
    with h5py.File(path, "r") as file:
        rate = _find_rate(file.attrs)
        file.visititems(visit)
    rate = rate if rate is not None else rates[0] if rates else None
    if rate is not None:
        out["fs"] = np.array(rate)
    return out


def _add_formats():
    add_file_format("tdms", [".tdms"], find_tdms_variables)
    add_file_format("hdf5", [".h5", ".hdf5", ".hdf", ".he5"],
                    find_hdf5_variables)


def setup(window):
    """Called by strid-gui when it starts, see strid.gui._extensions"""
    _add_formats()


_add_formats()
