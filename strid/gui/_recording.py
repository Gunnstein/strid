# -*- coding: utf-8 -*-
"""Recordings: measured data with a table of channels and preprocessing

This module does not depend on Qt.
"""
from collections import OrderedDict
import hashlib
import re
import weakref
import numpy as np
import strid
from ._preprocess import Step, process

__all__ = ["Channel", "Recording", "check_data"]

KINDS = ("output", "input")
_SELECTED = OrderedDict()  # See Recording.select
_CHECKED = {}  # See _check_once


class Channel(object):
    """A measurement channel

    Arguments
    ---------
    name : str
        Name of the channel, used to match channels between recordings and
        with other sources of modes.
    unit : str, optional
        Unit of the values, e.g. "m/s²". It is only used for labels.
    kind : {"output", "input"}, optional
        An output is a measured response, an input is a measured load.
    reference : bool, optional
        Use the channel as a reference in the reference based methods.
    enabled : bool, optional
        A channel which is switched off is not used.
    position : Optional[tuple]
        Coordinate (x, y, z) of the sensor
    direction : Optional[tuple]
        Direction (x, y, z) which the sensor measures in
    """
    def __init__(self, name, unit="", kind="output", reference=False,
                 enabled=True, position=None, direction=None):
        if kind not in KINDS:
            raise ValueError('The kind of a channel is "output" or "input"')
        self.name, self.unit, self.kind = str(name), str(unit), kind
        if not self.name.strip():
            raise ValueError("A channel needs a name")
        self.reference, self.enabled = bool(reference), bool(enabled)
        self.position = _to_vector(position)
        self.direction = _to_vector(direction)
        if self.direction is not None and not any(self.direction):
            raise ValueError("The direction of a sensor can not be zero")

    def __repr__(self):
        return "Channel({0!r}, {1})".format(self.name, self.kind)

    def to_dict(self):
        return dict(name=self.name, unit=self.unit, kind=self.kind,
                    reference=self.reference, enabled=self.enabled,
                    position=self.position, direction=self.direction)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)


def _to_vector(value):
    if value is None:
        return None
    value = [float(x) for x in value]
    if len(value) != 3 or not np.isfinite(value).all():
        raise ValueError("A position or direction has three values, x, y "
                         "and z")
    return value


def find_checksum(data):
    """Short text which identifies the content of an array"""
    data = np.ascontiguousarray(data)
    digest = hashlib.sha1(data.view(np.uint8))
    digest.update(repr((data.shape, data.dtype.str)).encode())
    return digest.hexdigest()[:16]


def check_data(data, names=None, time=None, spikes=None):
    """Find problems in measured data

    Arguments
    ---------
    data : 2darray
        Data where each row is a channel
    names : Optional[list[str]]
        Names of the channels
    time : Optional[1darray]
        Time of each sample, to check for uneven sampling
    spikes : Optional[list[int]]
        Rows to look for spikes in, all by default. The force from a hammer
        can look like spikes.

    Returns
    -------
    list[str]
        Warnings about missing values, uneven sampling, clipping, dead
        channels and spikes. It is empty if nothing was found.
    """
    data = np.asarray(data, dtype=float)
    if names is None:
        names = ["channel {0}".format(i) for i in range(len(data))]
    warnings = []

    def join(indices):
        text = ", ".join(names[i] for i in indices[:5])
        return text + (" and {0} more".format(len(indices)-5)
                       if len(indices) > 5 else "")
    missing = ~np.isfinite(data)
    if missing.any():
        channels = np.flatnonzero(missing.any(axis=1))
        warnings.append(
            "Missing values: {0} samples are not numbers, in {1}. Cut the "
            "recording or leave out the channels.".format(
                int(missing.any(axis=0).sum()), join(channels)))
    if time is not None and len(time) > 2:
        dt = np.diff(np.asarray(time, dtype=float))
        median = np.median(dt)
        if median <= 0 or not np.isfinite(dt).all():
            warnings.append("Uneven sampling: the time does not increase.")
        elif np.abs(dt - median).max() > .01*median:
            warnings.append(
                "Uneven sampling: the time step varies between {0:.4g} and "
                "{1:.4g} s. The data is used as if it was sampled evenly at "
                "{2:.4g} Hz.".format(dt.min(), dt.max(), 1/median))
    clean = np.where(missing, 0., data)
    dead, clipped = [], []
    spans = np.ptp(clean, axis=1)
    typical = np.median(spans[spans > 0]) if (spans > 0).any() else 0.
    for i, (row, span) in enumerate(zip(clean, spans)):
        if span == 0 or span < 1e-9*typical:
            dead.append(i)
            continue
        # A clipped signal stays at its largest or smallest value
        at_limit = (row == row.max()).sum() + (row == row.min()).sum()
        if at_limit > max(5, .001*row.size):
            clipped.append(i)
    if dead:
        warnings.append("Dead channels: {0} {1} constant.".format(
            join(dead), "is" if len(dead) == 1 else "are"))
    if clipped:
        warnings.append(
            "Clipping: {0} {1} at the largest or smallest value for many "
            "samples.".format(join(clipped),
                              "is" if len(clipped) == 1 else "are"))
    rows = [i for i in (range(len(data)) if spikes is None else spikes)
            if not missing[i].any()]
    if rows and data.shape[1] >= 100:
        count = strid.find_spikes(data[rows]).sum(axis=1)
        if count.any():
            warnings.append(
                "Spikes: {0} far from the samples around, in {1}. Use the "
                "preprocessing step Remove spikes.".format(
                    "1 sample is" if count.sum() == 1
                    else "{0} samples are".format(count.sum()), join([
                        i for i, number in zip(rows, count) if number])))
    return warnings


def _check_once(data, names, rows):
    """The warnings of `check_data`, which takes time for long recordings

    The data of a recording is never changed, so it is only checked again
    when other rows are searched for spikes. Undo makes new recordings with
    the same data, and a new name of a channel only changes the texts.
    """
    for key in [key for key, x in _CHECKED.items() if x[0]() is None]:
        del _CHECKED[key]
    key = id(data), tuple(rows)
    if key not in _CHECKED:
        marks = ["\x00{0}\x00".format(i) for i in range(len(names))]
        _CHECKED[key] = weakref.ref(data), check_data(
            data, marks, spikes=rows)
    return [re.sub("\x00(\\d+)\x00", lambda x: names[int(x[1])], text)
            for text in _CHECKED[key][1]]


class Recording(object):
    """Measured data from one test, with channels and preprocessing steps

    Arguments
    ---------
    name : str
        Name of the recording in the project
    data : 2darray
        Raw data where each row is a channel and each column a sample. The
        array is never changed.
    fs : float
        Sampling rate (Hz)
    channels : Optional[list[Channel]]
        Description of each row of the data, by default outputs named
        "ch1", "ch2", ...
    steps : Optional[list[Step]]
        Preprocessing steps
    source : Optional[dict]
        Where the data was read from: "path" and "options", see
        `strid.gui.read_file`.

    Attributes
    ----------
    y, u : 2darray
        Processed outputs and inputs of the channels which are switched on
    fs_processed : float
        Sampling rate after the preprocessing
    """
    def __init__(self, name, data, fs, channels=None, steps=None,
                 source=None):
        data = np.asarray(data, dtype=float)
        if data.flags.writeable:  # Do not lock the array of the caller
            data = data.copy()
        if data.ndim != 2:
            raise ValueError("The data must be a 2D array with one row for "
                             "each channel")
        if not 0 < fs < np.inf:
            raise ValueError("The sampling rate must be positive")
        data.flags.writeable = False
        self.name, self.data, self.fs = str(name), data, float(fs)
        if channels is None:
            channels = [Channel("ch{0}".format(i+1))
                        for i in range(data.shape[0])]
        if len(channels) != data.shape[0]:
            raise ValueError(
                "There are {0} channels, but {1} rows of data".format(
                    len(channels), data.shape[0]))
        self.channels = list(channels)
        self.steps = list(steps or [])
        self.source = source
        self.embed = True  # Keep the data in the project file
        self.warnings = []  # From when the file was read, e.g. the sampling
        self._checksum = None

    def __repr__(self):
        return "Recording({0!r}, {1} channels, {2} samples, {3:g} Hz)".format(
            self.name, *self.data.shape, self.fs)

    @property
    def checksum(self):
        if self._checksum is None:
            self._checksum = find_checksum(self.data)
        return self._checksum

    @property
    def duration(self):
        """Duration of the raw data in seconds"""
        return self.data.shape[1] / self.fs

    @property
    def names(self):
        return [channel.name for channel in self.channels]

    def find_channel(self, name):
        """Index of the channel with a name or number"""
        if isinstance(name, (int, np.integer)):
            if not -len(self.channels) <= name < len(self.channels):
                raise ValueError("There is no channel {0} in {1!r}".format(
                    name, self.name))
            return int(name) % len(self.channels)
        if name not in self.names:
            raise ValueError("There is no channel named {0!r} in "
                             "{1!r}".format(name, self.name))
        return self.names.index(name)

    def find_indices(self, kind="output"):
        """Indices of the channels of a kind which are switched on"""
        return [i for i, channel in enumerate(self.channels)
                if channel.enabled and channel.kind == kind]

    def find_references(self, names=None):
        """Indices among the outputs of the reference channels

        Arguments
        ---------
        names : Optional[list[str]]
            Names of the references, by default the channels which are
            marked as references. All outputs are references if there are
            none.

        Returns
        -------
        list[int] or None
            None if all of the outputs are references
        """
        outputs = self.find_indices("output")
        if names is None:
            found = [n for n, i in enumerate(outputs)
                     if self.channels[i].reference]
        else:
            indices = [self.find_channel(name) for name in names]
            missing = [self.channels[i].name for i in indices
                       if i not in outputs]
            if missing:
                raise ValueError(
                    "The reference {0!r} is not an output which is switched "
                    "on".format(missing[0]))
            found = [outputs.index(i) for i in indices]
        return found if 0 < len(found) < len(outputs) else None

    def process(self, steps=None):
        """All channels after the preprocessing

        Arguments
        ---------
        steps : Optional[list[Step]]
            Use these steps instead of those of the recording.

        Returns
        -------
        y : 2darray
            Each row is a channel, in the same order as `channels`
        fs : float
            Sampling rate after the preprocessing
        """
        return process(self.data, self.fs,
                       self.steps if steps is None else steps)

    @property
    def fs_processed(self):
        return self.process()[1]

    @property
    def time_offset(self):
        """Time (s) of the recording at the start of the processed data

        It is not zero when a step cuts away the start of the recording.
        """
        return sum(step.parameters["start"] for step in self.steps
                   if step.enabled and step.kind == "cut")

    def select(self, indices, steps=None):
        """Processed data of some channels, by their indices

        The same array is returned for the same data and channels, such
        that the spectra of it are only calculated once.
        """
        data, _ = self.process(steps)
        key = (id(data), tuple(indices))
        if key not in _SELECTED or _SELECTED[key][0] is not data:
            out = data[list(indices)]
            out.flags.writeable = False
            _SELECTED[key] = (data, out)
            while len(_SELECTED) > 8:
                _SELECTED.popitem(last=False)
        _SELECTED.move_to_end(key)
        return _SELECTED[key][1]

    @property
    def y(self):
        return self.select(self.find_indices("output"))

    @property
    def u(self):
        return self.select(self.find_indices("input"))

    def check(self):
        """Warnings about the raw data, see `check_data`

        There is none about spikes in channels where a step removes them.
        """
        rows = [i for i, channel in enumerate(self.channels)
                if channel.kind != "input" and channel.enabled]
        for step in self.steps:
            if step.kind == "remove_spikes" and step.enabled:
                removed = step.parameters["channels"]
                rows = [] if removed is None else [
                    i for i in rows if i not in removed]
        return self.warnings + _check_once(self.data, self.names, rows)

    # The project file

    def to_dict(self, arrays, prefix):
        """Description for the project file

        Arguments
        ---------
        arrays : dict
            The arrays are added to this, by the names in the description
        prefix : str
            Start of the names of the arrays
        """
        source = self.source
        out = dict(name=self.name, fs=self.fs, checksum=self.checksum,
                   shape=list(self.data.shape), embed=self.embed,
                   source=source, data=None, warnings=self.warnings,
                   channels=[c.to_dict() for c in self.channels],
                   steps=[s.to_dict() for s in self.steps])
        if self.embed or source is None:
            out["data"] = prefix + "data"
            arrays[out["data"]] = self.data
        return out

    @classmethod
    def from_dict(cls, values, arrays, read=None):
        """Make the recording from its description

        Arguments
        ---------
        values : dict
        arrays : dict
        read : Optional[function]
            Called with the source to read data which is not in the file,
            and returns the array.
        """
        if values["data"] is not None:
            data = arrays[values["data"]]
        elif read is not None:
            data = read(values["source"])
        else:
            raise ValueError("The data of {0!r} is not in the file".format(
                values["name"]))
        recording = cls(
            values["name"], data, values["fs"],
            [Channel.from_dict(c) for c in values["channels"]],
            [Step.from_dict(s) for s in values["steps"]], values["source"])
        recording.embed = values.get("embed", True)
        recording.warnings = list(values.get("warnings", []))
        if values["data"] is not None:
            # The same array has the same content
            recording._checksum = values.get("checksum")
        return recording
