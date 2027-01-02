# -*- coding: utf-8 -*-
"""The project: recordings, preprocessing, identifications and picked modes

A project can be made, run, saved and opened from a script, without the user
interface::

    from strid.gui import Project

    project = Project()
    project.add_recording("test", y, fs)
    project.add_step("test", "detrend")
    project.add_identification("ssi", "test", orders=range(2, 41))
    project.run("ssi")
    project.pick("ssi", order=30, f=2.6)
    project.save("test.strid")

The file is a zip archive with `project.json` and the arrays as `.npy` files,
see `docs/gui/project-format.md`. This module does not depend on Qt.
"""
from collections import OrderedDict
import glob
import io
import json
import logging
import os
import time
import zipfile
import zlib
import numpy as np
import strid
from ._compare import Decay, Reference, Tracking, compare
from ._identify import Identification
from ._preprocess import Step
from ._readers import ReadError, read_file, sort_names
from ._recording import Channel, Recording

__all__ = ["Project", "ProjectError", "FORMAT", "VERSION"]

FORMAT = "strid-project"
VERSION = 1
MAX_HISTORY = 200
NORMALIZATIONS = ("max", "unit", "real", "dof")
logger = logging.getLogger("strid.gui")


class ProjectError(ValueError):
    """Something is wrong in the project, or in a project file"""


def _find_compression(array):
    """Compression for a zip file, none if it does not help

    Most measurements have noise in the last digits, and are 4 % smaller
    after a compression which takes most of the time to save the file.
    Others are about half the size, e.g. values with 16 or 24 bits from a
    logger, or with 32 bits, which are kept with 64.
    """
    middle = array.size//2
    sample = array.reshape(-1)[middle:middle+25000].tobytes()
    is_smaller = len(zlib.compress(sample, 1)) < .85*len(sample)
    return zipfile.ZIP_DEFLATED if is_smaller else zipfile.ZIP_STORED


def _match_poles(shapes, f, orders, pole_shapes, pole_f, pole_orders,
                 min_mac, max_difference, full_shapes=None):
    """Find the pole of each mode, from mode shapes and frequencies

    The poles with the highest MAC are found first. The median of their
    changes of frequency is common for the modes, e.g. from the temperature.
    Then a difference of 1 % from the frequency with this change counts as
    much as .01 of the MAC. This tells modes apart which look the same, when
    few channels are compared. Among the poles of the mode which is found,
    from different model orders, only the MAC counts. Else the frequencies
    would be drawn towards the common change, and hide a change of one mode.

    Arguments
    ---------
    shapes, f, orders
        Mode shape, frequency and model order of each mode
    pole_shapes, pole_f, pole_orders
        The same for each pole, with the mode shapes at the same channels
    min_mac, max_difference : float
        See `Project.pick_same`
    full_shapes : Optional[list[1darray]]
        Mode shapes of the poles at all of their channels

    Returns
    -------
    list[Optional[int]]
        Index of the pole of each mode, or None where there is none. A pole
        is found for one mode only.
    """
    f, orders = np.asarray(f)[:, None], np.asarray(orders)[:, None]
    pole_f, pole_orders = np.asarray(pole_f), np.asarray(pole_orders)
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v, w = [np.nan_to_num(x/np.linalg.norm(x, axis=1)[:, None])
                   for x in (np.array(shapes), np.array(pole_shapes),
                             np.array(pole_shapes if full_shapes is None
                                      else full_shapes))]
    mac = np.abs(u.conj() @ v.T)**2
    allowed = (mac >= min_mac) & (np.abs(pole_f - f) <= max_difference*f)
    # Prefer the model order of the mode, if it is as good
    score = np.where(allowed, mac + 1e-3*(orders == pole_orders), -np.inf)
    rows = np.flatnonzero(allowed.any(axis=1))
    if not len(rows):
        return [None]*len(f)
    change = np.median(pole_f[np.argmax(score[rows], axis=1)]/f[rows, 0])
    total = score - np.abs(pole_f/(change*f) - 1.)
    found = [None]*len(f)
    while np.isfinite(total).any():
        row, column = np.unravel_index(np.argmax(total), total.shape)
        same = np.isfinite(total[row]) & (
            np.abs(pole_f/pole_f[column] - 1.) < .02) & (
            np.abs(w @ w[column].conj())**2 > .9)
        same[column] = True
        column = int(np.argmax(np.where(same, score[row], -np.inf)))
        found[row] = column
        total[row], total[:, column] = -np.inf, -np.inf
    return found


def _find_free_name(name, names):
    """The name, with a number if it is in use"""
    if name not in names:
        return name
    number = 2
    while "{0}-{1}".format(name, number) in names:
        number += 1
    return "{0}-{1}".format(name, number)


class Project(object):
    """Recordings, their preprocessing, identifications and picked modes

    Attributes
    ----------
    recordings : dict[str, Recording]
    identifications : dict[str, Identification]
    references : dict[str, Reference]
        Modes from other sources, to compare with
    spatial_model : strid.spatial.SpatialModel or None
        Geometry to show the mode shapes on, see `set_spatial_model`
    sensor_channels : list[str] or None
        Name of the channel of each sensor of the spatial model. The
        sensors are the outputs, in order, if it is None.
    normalization : dict
        How the mode shapes are scaled, see `set_normalization`
    path : str or None
        The file of the project
    warnings : list[str]
        Problems which were found when the project was opened
    """
    # Called with the share which is finished and a text, set by the window
    _on_progress = None

    def __init__(self):
        self.recordings = OrderedDict()
        self.identifications = OrderedDict()
        self.references = OrderedDict()
        self.spatial_model = None
        self.sensor_channels = None
        self.normalization = {"method": "max", "channel": None}
        self.path = None
        self.warnings = []
        self._spatial = None, None  # The model and its description
        self._labels = []  # What was done since the last call to `record`
        self._history, self._position = [], -1
        self._saved = None
        self.record("New project")
        self._saved = self._history[-1][1:]

    def __repr__(self):
        return "Project({0} recordings, {1} identifications)".format(
            len(self.recordings), len(self.identifications))

    # Recordings

    def _get_recording(self, name):
        if isinstance(name, Recording):
            name = name.name
        if name not in self.recordings:
            raise ProjectError(
                "There is no recording named {0!r}, the recordings are: {1}"
                .format(name, ", ".join(map(repr, self.recordings)) or "none"))
        return self.recordings[name]

    def add_recording(self, name, data, fs, channels=None, source=None):
        """Add measured data to the project

        Arguments
        ---------
        name : str
            Name of the recording
        data : 2darray
            Each row is a channel and each column a sample
        fs : float
            Sampling rate (Hz)
        channels : Optional[list[Channel or str]]
            The channels, or their names. By default outputs named "ch1",
            "ch2", ...

        Returns
        -------
        Recording
        """
        if name in self.recordings:
            raise ProjectError(
                "There is another recording named {0!r}".format(name))
        if channels is not None:
            channels = [c if isinstance(c, Channel) else Channel(c)
                        for c in channels]
            if len(set(c.name for c in channels)) != len(channels):
                raise ProjectError("The names of the channels must be "
                                   "different")
        recording = Recording(name, data, fs, channels, source=source)
        self.recordings[recording.name] = recording
        self._labels.append("Add recording {0}".format(name))
        logger.info("Added recording %s: %d channels, %d samples, %g Hz",
                    name, *recording.data.shape, recording.fs)
        return recording

    def add_example(self, name="Example frame", duration=600., load=False):
        """Add simulated measurements of a shear frame, to try the program

        The recording has the accelerations of the five floors of a frame
        under random loading, with noise. The exact natural frequencies
        are 1.43, 4.18, 6.59, 8.47 and 9.66 Hz, with damping ratios between
        1.2 and 2 %. A spatial model of the frame is set if the project has
        none, such that the mode shapes can be shown in 3D, and the exact
        modes are added to compare with, as "Exact modes".

        Arguments
        ---------
        name : str
            Name of the recording, a number is added if it is in use. The
            load and the noise are different for each number, such that
            several examples can be used to follow the modes over time.
        duration : float
            Length of the recording (s)
        load : bool
            Add the load on each floor as input channels too, to try the
            methods which use a measured load

        Returns
        -------
        Recording
        """
        from ._example import make_example, make_example_model
        free, number = name, 1
        while free in self.recordings:
            number += 1
            free = "{0} {1}".format(name, number)
        y, u, modes = make_example(duration=duration, seed=number)
        labels = len(self._labels)
        names = ["floor {0}".format(i + 1) for i in range(len(y))]
        channels = [Channel(x, "m/s²") for x in names]
        if load:
            y = np.vstack([y, u])
            channels += [Channel("load {0}".format(i + 1), "N", "input")
                         for i in range(len(u))]
        recording = self.add_recording(free, y, 30., channels)
        if self.spatial_model is None:
            self.set_spatial_model(make_example_model(), names)
        if "Exact modes" not in self.references and (
                "Exact modes" not in self.identifications):
            self.add_reference(
                "Exact modes", modes, names,
                ["Exact {0}".format(i + 1) for i in range(len(modes))])
        self._labels[labels:] = ["Add example data"]
        return recording

    def load_recording(self, path, name=None, embed=True, **options):
        """Read measured data from a file, and add it to the project

        Arguments
        ---------
        path : str
            Text (.csv, .txt), numpy (.npy, .npz), MATLAB (.mat) or Excel
            (.xlsx) file
        name : Optional[str]
            Name of the recording, by default the name of the file
        embed : bool
            Keep the data in the project file. Otherwise only the path to
            the file is saved, and the file is read again when the project
            is opened.
        options
            How to read the file, e.g. `fs`, `time_column`, `delimiter` and
            `scale`, see `strid.gui.read_file`.

        Returns
        -------
        Recording
        """
        if self._on_progress is not None:
            self._on_progress(0., os.path.basename(path))
        return self._add_content(
            path, read_file(path, **options), name, embed, options)

    def _add_content(self, path, content, name, embed, options):
        if name is None:
            name = _find_free_name(
                os.path.splitext(os.path.basename(path))[0], self.recordings)
        channels = [Channel(n, unit, kind) for n, unit, kind in zip(
            content.names, content.units, content.kinds)]
        # Only the options which were given are kept, the file may change
        recording = self.add_recording(
            name, content.data, content.fs, channels,
            source=dict(path=os.path.abspath(path), options=dict(options)))
        recording.embed = bool(embed)
        recording.warnings = list(content.warnings)
        return recording

    def load_recordings(self, paths, folder=None, embed=True, **options):
        """Read many files in the same way, see `load_recording`

        Nothing is added to the project if one of the files can not be read.

        Arguments
        ---------
        paths : list[str] or str
            Names of the files, or a pattern such as "C:/bridge/*.csv". The
            files of a pattern are sorted by name, with "day 2" before
            "day 10".
        folder : Optional[str]
            The folder of the files, when the names are without it
        embed : bool
            Keep the data in the project file
        options
            How to read the files

        Returns
        -------
        list[Recording]
            They are named by the files
        """
        if isinstance(paths, str):
            pattern = os.path.join(folder or "", paths)
            paths = sort_names(glob.glob(pattern))
            if not paths:
                raise ProjectError("There are no files {0}".format(pattern))
        else:
            paths = [os.path.join(folder or "", path) for path in paths]
        contents, problems = [], []
        for i, path in enumerate(paths):
            if self._on_progress is not None:
                self._on_progress(i/len(paths), os.path.basename(path))
            try:
                contents.append(read_file(path, **options))
            except (OSError, ValueError) as error:
                problems.append("{0}: {1}".format(
                    os.path.basename(path), error))
        if problems:
            raise ProjectError(
                "{0} of the {1} files can not be read, and nothing is added. "
                "{2}{3}".format(
                    len(problems), len(paths), "; ".join(problems[:3]),
                    "; ..." if len(problems) > 3 else ""))
        labels = len(self._labels)
        out = [self._add_content(path, content, None, embed, options)
               for path, content in zip(paths, contents)]
        self._labels[labels:] = ["Add {0} recordings".format(len(out))]
        return out

    def remove_recording(self, name):
        """Remove a recording, and the identifications which use it"""
        recording = self._get_recording(name)
        del self.recordings[recording.name]
        for key, item in list(self.identifications.items()):
            if item.recording == recording.name:
                del self.identifications[key]
        self._labels.append("Remove recording {0}".format(recording.name))

    def rename_recording(self, name, new_name):
        recording = self._get_recording(name)
        if new_name in self.recordings:
            raise ProjectError(
                "There is another recording named {0!r}".format(new_name))
        self.recordings = OrderedDict(
            (new_name if key == recording.name else key, value)
            for key, value in self.recordings.items())
        for item in self.identifications.values():
            if item.recording == recording.name:
                item.recording = new_name
        self._labels.append("Rename recording {0} to {1}".format(
            recording.name, new_name))
        recording.name = new_name

    def set_channel(self, recording, channel, **values):
        """Change a channel of a recording

        Arguments
        ---------
        recording : str
            Name of the recording
        channel : str or int
            Name or number of the channel, the number starts from 0
        values
            What to change: `name`, `unit`, `kind` ("output" or "input"),
            `reference`, `enabled`, `position` and `direction`.
        """
        recording = self._get_recording(recording)
        index = recording.find_channel(channel)
        old = recording.channels[index]
        unknown = set(values) - set(old.to_dict())
        if unknown:
            raise ProjectError("A channel has no {0!r}, it has: {1}".format(
                sorted(unknown)[0], ", ".join(old.to_dict())))
        new = Channel(**dict(old.to_dict(), **values))
        if new.name != old.name and new.name in recording.names:
            raise ProjectError(
                "There is another channel named {0!r}".format(new.name))
        recording.channels[index] = new
        self._labels.append("Change channel {0} of {1}".format(
            old.name, recording.name))

    def find_decay(self, recording, channel, start=None, stop=None,
                   band=None):
        """Find the frequency and damping of a mode from a free decay

        The free decay is the response after the loading has stopped, e.g.
        after a release or an impact, or after a shaker is switched off.
        The envelope of the decay is fitted by an exponential function,
        see `strid.find_free_decay`. The data after the preprocessing is
        used, and nothing is changed in the project.

        Arguments
        ---------
        recording : str
            Name of the recording
        channel : str or int
            Name or number of the channel
        start, stop : Optional[float]
            The part to use, by default all of the data. It is given as
            time of the recording (s), as in the figure of the time
            series, also when a step cuts away the start of the recording.
            Start after the loading has stopped.
        band : Optional[tuple]
            Lowest and highest frequency (Hz) of a band-pass filter, to
            take out one mode of a signal with several modes.

        Returns
        -------
        Decay
            With the frequency `f` (Hz) and the damping ratio `xi`
        """
        recording = self._get_recording(recording)
        try:
            index = recording.find_channel(channel)
        except ValueError as error:
            raise ProjectError(str(error)) from None
        data, fs = recording.process()
        offset = recording.time_offset
        t = np.arange(data.shape[1])/fs + offset
        first = 0 if start is None else int(
            np.ceil((start - offset)*fs - 1e-9))
        last = t.size if stop is None else int(
            np.floor((stop - offset)*fs + 1e-9)) + 1
        first, last = max(first, 0), min(last, t.size)
        if last - first < 8:
            raise ProjectError(
                "There is no data between {0} and {1} s".format(start, stop))
        try:
            decay = Decay(recording.name, recording.channels[index].name,
                          t[first:last], data[index, first:last], fs,
                          None if band is None else tuple(band))
        except (TypeError, ValueError) as error:
            raise ProjectError(str(error)) from None
        logger.info("Free decay of %s in %s, from %.3f to %.3f s%s: "
                    "f = %.4f Hz, xi = %.3f %%", decay.channel,
                    recording.name, t[first], t[last-1],
                    "" if band is None else ", band {0}-{1} Hz".format(*band),
                    decay.f, 100*decay.xi)
        return decay

    def set_channels(self, recording, channels=None, **values):
        """Change several channels of a recording in the same way

        Arguments
        ---------
        recording : str
        channels : Optional[list]
            Names or numbers of the channels, all of them by default
        values
            See `set_channel`, e.g. `enabled=False`
        """
        recording = self._get_recording(recording)
        if channels is None:
            channels = range(len(recording.channels))
        labels = len(self._labels)
        for channel in [recording.find_channel(c) for c in channels]:
            self.set_channel(recording.name, channel, **values)
        self._labels[labels:] = ["Change channels of {0}".format(
            recording.name)]

    # Preprocessing

    def add_step(self, recording, kind, index=None, **parameters):
        """Add a preprocessing step to a recording

        Arguments
        ---------
        recording : str
            Name of the recording
        kind : str
            "detrend", "remove_spikes", "filter", "decimate", "resample",
            "cut", "scale", "integrate" or "differentiate"
        index : Optional[int]
            Position in the list of steps, by default at the end
        parameters
            Parameters of the step, e.g. `type="bandpass", low=1., high=20.`
            for a filter, see `strid.gui.STEPS`.

        Returns
        -------
        Step
        """
        recording = self._get_recording(recording)
        step = Step(kind, **parameters)
        recording.steps.insert(
            len(recording.steps) if index is None else index, step)
        self._labels.append("Add step {0} to {1}".format(
            step.describe(), recording.name))
        return step

    def _get_step(self, recording, index):
        recording = self._get_recording(recording)
        if not -len(recording.steps) <= index < len(recording.steps):
            raise ProjectError("There is no step {0} in {1!r}".format(
                index, recording.name))
        return recording, index % len(recording.steps)

    def set_step(self, recording, index, enabled=None, **parameters):
        """Change the parameters of a step, or switch it on or off

        Arguments
        ---------
        recording : str
        index : int
            Number of the step, starting from 0
        enabled : Optional[bool]
        parameters
            The parameters to change
        """
        recording, index = self._get_step(recording, index)
        old = recording.steps[index]
        step = Step(old.kind, old.enabled if enabled is None else enabled,
                    **dict(old.parameters, **parameters))
        recording.steps[index] = step
        self._labels.append("Change step {0} of {1}".format(
            step.describe(), recording.name))
        return step

    def remove_step(self, recording, index):
        """Remove a step, by its number from 0"""
        recording, index = self._get_step(recording, index)
        step = recording.steps.pop(index)
        self._labels.append("Remove step {0} from {1}".format(
            step.describe(), recording.name))

    def move_step(self, recording, index, new_index):
        """Move a step to another place in the list"""
        recording, index = self._get_step(recording, index)
        step = recording.steps.pop(index)
        recording.steps.insert(new_index, step)
        self._labels.append("Move step {0} of {1}".format(
            step.describe(), recording.name))

    # The same for many recordings

    def _find_others(self, recording, recordings):
        if recordings is None:
            return [x for x in self.recordings.values() if x is not recording]
        return [self._get_recording(x) for x in recordings]

    def copy_steps(self, name, recordings=None):
        """Use the same preprocessing for other recordings

        Arguments
        ---------
        name : str
            Name of the recording with the steps
        recordings : Optional[list[str]]
            Names of the recordings where the steps are replaced, by default
            all the other recordings
        """
        recording = self._get_recording(name)
        others = self._find_others(recording, recordings)
        for other in others:
            other.steps = [Step(x.kind, x.enabled, **x.parameters)
                           for x in recording.steps]
        self._labels.append("Copy steps of {0} to {1} recordings".format(
            recording.name, len(others)))

    def copy_channels(self, name, recordings=None):
        """Use the same channels for other recordings

        The names, units, kinds, positions and directions are copied, and
        which channels are references and in use. The channels are matched
        by their order, so the files must have the same columns.

        Arguments
        ---------
        name : str
            Name of the recording with the channels
        recordings : Optional[list[str]]
            Names of the recordings which are changed, by default all the
            other recordings
        """
        recording = self._get_recording(name)
        others = self._find_others(recording, recordings)
        count = len(recording.channels)
        wrong = [x.name for x in others if len(x.channels) != count]
        if wrong:
            raise ProjectError(
                "{0} has {1} channels, and {2}{3} another number".format(
                    recording.name, count, ", ".join(wrong[:5]),
                    " has" if len(wrong) == 1 else
                    " have" if len(wrong) <= 5 else " ... have"))
        for other in others:
            other.channels = [Channel(**x.to_dict())
                              for x in recording.channels]
        self._labels.append("Copy channels of {0} to {1} recordings".format(
            recording.name, len(others)))

    # Identifications

    def _get_identification(self, name):
        if isinstance(name, Identification):
            name = name.name
        if name not in self.identifications:
            raise ProjectError(
                "There is no identification named {0!r}, the identifications "
                "are: {1}".format(name, ", ".join(
                    map(repr, self.identifications)) or "none"))
        return self.identifications[name]

    def add_identification(self, name, recording, method="ssi-cov",
                           orders=range(2, 41), references=None,
                           **parameters):
        """Define an identification, which is run by `run`

        An identification with the same name is replaced.

        Arguments
        ---------
        name : str
            Name of the identification
        recording : str
            Name of the recording
        method : str
            "ssi-cov", "ssi-data", "csi", "plscf-frf" or "plscf-psd", see
            `strid.gui.METHODS`.
        orders : iterable[int]
            Model orders
        references : Optional[list[str]]
            Names of the reference channels, by default those which are
            marked as references in the recording, or all outputs.
        parameters
            Parameters of the method, e.g. `block_rows=20`

        Returns
        -------
        Identification
        """
        recording = self._get_recording(recording)
        item = Identification(name, recording.name, method, orders,
                              references, **parameters)
        if references is not None:
            recording.find_references(references)  # Checks the names
        self._labels.append("{0} identification {1}".format(
            "Change" if item.name in self.identifications else "Add",
            item.name))
        self.identifications[item.name] = item
        return item

    def remove_identification(self, name):
        item = self._get_identification(name)
        del self.identifications[item.name]
        self._labels.append("Remove identification {0}".format(item.name))

    def rename_identification(self, name, new_name):
        item = self._get_identification(name)
        if new_name in self.identifications:
            raise ProjectError(
                "There is another identification named {0!r}".format(
                    new_name))
        if new_name in self.references:
            raise ProjectError(
                "There is a reference named {0!r}".format(new_name))
        for reference in self.references.values():
            if reference.parts:
                reference.parts = [new_name if x == item.name else x
                                   for x in reference.parts]
        self.identifications = OrderedDict(
            (new_name if key == item.name else key, value)
            for key, value in self.identifications.items())
        self._labels.append("Rename identification {0} to {1}".format(
            item.name, new_name))
        item.name = new_name

    def copy_identification(self, name, recordings=None):
        """Make the same identification for other recordings

        The copies have the same method, model orders, parameters and
        stability criteria, and are named by the identification and the
        recording, e.g. "ssi, day 2". Run them by `run`, or all at once by
        `gui.run()` in the user interface.

        Arguments
        ---------
        name : str
            Name of the identification
        recordings : Optional[list[str]]
            Names of the recordings, by default all the other recordings

        Returns
        -------
        list[str]
            Names of the new identifications
        """
        item = self._get_identification(name)
        if recordings is None:
            recordings = [key for key in self.recordings
                          if key != item.recording]
        names = []
        for key in recordings:
            recording = self._get_recording(key)
            if item.references is None:
                continue
            # Before anything is added
            try:
                recording.find_references(item.references)
            except (KeyError, ValueError) as error:
                raise ProjectError(
                    "The references of {0} do not fit the recording "
                    "{1}: {2}".format(item.name, recording.name,
                                      error.args[0])) from None
        for key in recordings:
            recording = self._get_recording(key)
            new_name = _find_free_name(
                "{0}, {1}".format(item.name, recording.name),
                list(self.identifications) + list(self.references))
            copy = Identification(
                new_name, recording.name, item.method, item.orders,
                item.references, **item.parameters)
            copy.tolerances = dict(item.tolerances)
            self.identifications[new_name] = copy
            names.append(new_name)
        self._labels.append("Copy identification {0} to {1} recordings"
                            .format(item.name, len(names)))
        return names

    def pick_same(self, name, names=None, min_mac=.8, max_difference=.1):
        """Pick the modes of an identification in other identifications

        For each picked mode of the identification, the pole with the most
        similar mode shape and frequency is picked in each of the other
        identifications, among the stable poles. A change of frequency which
        is common for the modes is allowed for. The mode gets the same name,
        such that `track_modes` can follow it. It is not picked where no pole
        is similar enough.

        Arguments
        ---------
        name : str
            Name of the identification with the picked modes
        names : Optional[list[str]]
            Names of the other identifications, by default all which are
            run
        min_mac : float
            Smallest MAC between the mode and the pole, at the channels
            with the same names
        max_difference : float
            Largest relative difference of the frequencies

        Returns
        -------
        dict[str, int]
            Number of modes which were picked in each identification
        """
        item = self._get_identification(name)
        if not item.picked:
            raise ProjectError("Pick modes in {0} first".format(item.name))
        if item.result is None:
            raise ProjectError("Run the identification {0!r} first".format(
                item.name))
        if names is None:
            others = [key for key, other in self.identifications.items()
                      if other is not item]
            names = [key for key in others
                     if self.identifications[key].result is not None]
            if not others:
                raise ProjectError(
                    "There are no other identifications to pick the modes "
                    "in. Copy {0} to the other recordings first".format(
                        item.name))
            if not names:
                raise ProjectError(
                    "Run the other identifications first: Identification > "
                    "Run all outdated")
        channels = list(item.result.channels)
        if any(len(x.eigenvector) != len(channels) for x in item.picked):
            raise ProjectError(
                "The modes of {0} were picked with other channels than its "
                "last run. Pick them again first.".format(item.name))
        # Before anything is picked
        for key in names:
            other = self._get_identification(key)
            if other.result is None:
                raise ProjectError("Run the identification {0!r} "
                                   "first".format(other.name))
            if not set(channels) & set(other.result.channels):
                raise ProjectError(
                    "{0} and {1} have no channels with the same "
                    "names".format(item.name, other.name))
        counts = OrderedDict()
        for key in names:
            other = self._get_identification(key)
            others = list(other.result.channels)
            common = [x for x in channels if x in others]
            a = [channels.index(x) for x in common]
            b = [others.index(x) for x in common]
            modes, levels = other.find_poles()
            poles = [(order, mode) for order in sorted(modes)
                     for mode, level in zip(modes[order], levels[order])
                     if level == 3]
            used = {x.name for x in other.picked}
            wanted = [x for x in item.picked if x.name not in used]
            counts[other.name] = 0
            if not wanted or not poles:
                continue
            found = _match_poles(
                [np.asarray(x.eigenvector)[a] for x in wanted],
                [x.f for x in wanted], [x.order for x in wanted],
                [np.asarray(mode.eigenvector)[b] for _, mode in poles],
                [mode.f for _, mode in poles], [order for order, _ in poles],
                min_mac, max_difference,
                [mode.eigenvector for _, mode in poles])
            for picked, index in zip(wanted, found):
                if index is None:
                    continue
                order, mode = poles[index]
                if other.find_picked(mode) is None:
                    other.pick(order, mode.f, picked.name)
                    counts[other.name] += 1
        self._labels.append("Pick the modes of {0} in {1} identifications"
                            .format(item.name, len(counts)))
        logger.info("Picked the modes of %s in other identifications: %s",
                    item.name, ", ".join("{0} in {1}".format(count, key)
                                         for key, count in counts.items()))
        return counts

    def track_modes(self, names=None):
        """Follow the modes with the same names through the identifications

        Arguments
        ---------
        names : Optional[list[str]]
            Names of the identifications, by default all with picked modes

        Returns
        -------
        Tracking
            With the frequencies `f` and damping ratios `xi` of each mode
            (row) in each identification (column), and tables of them
        """
        if names is None:
            names = [key for key, item in self.identifications.items()
                     if item.picked]
        return Tracking([self._get_identification(key) for key in names])

    def compute(self, name, on_progress=None, is_cancelled=None):
        """Run an identification without changing the project

        Used to run in another thread, see `Identification.compute`. Call
        `set_result` with the returned value.
        """
        item = self._get_identification(name)
        return item.compute(self._get_recording(item.recording),
                            on_progress, is_cancelled)

    def set_result(self, name, result):
        """Set the poles of an identification, from `compute`"""
        item = self._get_identification(name)
        item.result = result
        self._labels.append("Run identification {0}".format(item.name))
        logger.info(
            "Identification %s: %s of %s, orders %s, %s, %d poles in "
            "%.2f s", item.name, item.title, item.recording,
            item.describe_orders(), ", ".join(
                "{0}={1!r}".format(*x) for x in item.parameters.items()),
            len(result.orders), result.elapsed)

    def run(self, name, on_progress=None):
        """Run an identification, for all of its model orders

        Arguments
        ---------
        name : str
            Name of the identification
        on_progress : Optional[function]
            Called with the completed fraction after each model order

        Returns
        -------
        Result
            The poles, with the modes by model order in `modes`
        """
        try:
            result = self.compute(name, on_progress)
        except Exception as error:
            logger.error("Identification %s failed: %s", name, error)
            raise
        self.set_result(name, result)
        return result

    def is_outdated(self, name):
        """True if the data or settings were changed after the run

        Merged modes are outdated when the modes which they were merged
        from have been changed, see `merge_modes`.
        """
        if name in self.references and name not in self.identifications:
            return self._is_merge_outdated(self.references[name])
        item = self._get_identification(name)
        return item.is_outdated(self._get_recording(item.recording))

    def set_tolerances(self, name, f=None, xi=None, mac=None):
        """Change the stability criteria of an identification

        Arguments
        ---------
        name : str
            Name of the identification
        f, xi, mac : Optional[float]
            Tolerance of the relative change of frequency and damping, and
            of 1 - MAC, between two model orders. E.g. .01 for 1 %.
        """
        item = self._get_identification(name)
        for key, value in (("f", f), ("xi", xi), ("mac", mac)):
            if value is not None:
                if not 0 < value < float("inf"):
                    raise ProjectError("The tolerances must be positive")
                item.tolerances[key] = float(value)
        self._labels.append("Change the stability criteria of {0}".format(
            item.name))

    # Picked modes

    def pick(self, name, order, f, mode_name=None):
        """Pick the pole of a model order which is closest to a frequency

        Arguments
        ---------
        name : str
            Name of the identification
        order : int
            Model order
        f : float
            Frequency (Hz)
        mode_name : Optional[str]
            Name of the mode, by default "Mode 1", "Mode 2", ...

        Returns
        -------
        PickedMode
        """
        item = self._get_identification(name)
        picked = item.pick(order, f, mode_name)
        self._labels.append("Pick {0} at {1:.4g} Hz in {2}".format(
            picked.name, picked.mode.f, item.name))
        return picked

    def suggest_modes(self, name, tol_f=.01, min_mac=.9, min_share=1/3,
                      max_xi=None):
        """Suggest the physical modes of an identification

        The stable poles with similar frequencies and mode shapes are
        grouped, and one pole is suggested from each group which has poles
        in many of the model orders, see `strid.find_mode_clusters`. The
        suggestions are not picked, look at them in the stabilization
        diagram and use `pick`, or `pick_suggested` for all of them.

        Arguments
        ---------
        name : str
            Name of the identification
        tol_f : float
            Largest relative difference of the frequencies of two poles
            of a group
        min_mac : float
            Smallest MAC between two poles of a group
        min_share : float
            A group has poles in at least this share of the model orders
        max_xi : Optional[float]
            Poles with a higher damping ratio are left out

        Returns
        -------
        list[tuple]
            Model order, strid.Mode and the number of poles in the group,
            for each suggestion. The modes which are picked already are
            not suggested.
        """
        item = self._get_identification(name)
        try:
            return item.suggest_modes(tol_f, min_mac, min_share, max_xi)
        except ValueError as error:
            raise ProjectError(str(error)) from None

    def pick_suggested(self, name, **options):
        """Pick all the modes which `suggest_modes` suggests

        Returns
        -------
        list[PickedMode]
        """
        item = self._get_identification(name)
        picked = [item.pick(order, mode.f)
                  for order, mode, _ in self.suggest_modes(name, **options)]
        self._labels.append("Pick {0} suggested modes in {1}".format(
            len(picked), item.name))
        return picked

    def unpick(self, name, mode_name):
        """Remove a picked mode from an identification"""
        item = self._get_identification(name)
        item.unpick(mode_name)
        self._labels.append("Remove {0} from {1}".format(mode_name, item.name))

    def unpick_all(self, name):
        """Remove all picked modes from an identification"""
        item = self._get_identification(name)
        item.picked = []
        self._labels.append("Remove all modes from {0}".format(item.name))

    def rename_mode(self, name, mode_name, new_name):
        item = self._get_identification(name)
        picked = item.find_mode(mode_name)
        if new_name != mode_name and new_name in [
                x.name for x in item.picked]:
            raise ProjectError(
                "There is another mode named {0!r}".format(new_name))
        picked.name = str(new_name)
        self._labels.append("Rename {0} to {1}".format(mode_name, new_name))

    # Modes from other sources, and files with modes

    def merge_modes(self, name="Merged modes", names=None):
        """Merge the mode shapes of recordings with sensors in other places

        The modes with the same names in the identifications are merged by
        `strid.merge_modes`, from the channels which the identifications
        share: the reference sensors, which stay in the same place. The
        result is a reference, which is not changed when other modes are
        picked. Then `is_outdated` is True, and this can be called again to
        replace it.

        Arguments
        ---------
        name : str
            Name of the reference with the merged modes
        names : Optional[list[str]]
            Names of the identifications, by default all with picked modes

        Returns
        -------
        Reference
            With the modes which are picked in all of the identifications
        """
        reference = self.find_merged(name, names)
        self.references[reference.name] = reference
        self._labels.append("Merge the modes of {0} identifications".format(
            len(reference.parts)))
        logger.info("Merged %d modes of %s, %d channels",
                    len(reference.modes), ", ".join(reference.parts),
                    len(reference.channels))
        return reference

    def find_merged(self, name="Merged modes", names=None):
        """The merged modes without adding them, see `merge_modes`"""
        if names is None:
            names = [key for key, item in self.identifications.items()
                     if item.picked]
        items = [self._get_identification(key) for key in names]
        if len(set(names)) < 2:
            raise ProjectError("Pick the same modes in two or more "
                               "identifications first")
        name = str(name)
        if name in self.identifications or (
                name in self.references
                and self.references[name].parts is None):
            raise ProjectError("There is another reference or "
                               "identification named {0!r}".format(name))
        sensors = {}
        for item in items:
            if item.result is None:
                raise ProjectError("The identification {0!r} has not been "
                                   "run".format(item.name))
            channels = list(item.result.channels)
            if any(len(x.eigenvector) != len(channels) for x in item.picked):
                raise ProjectError(
                    "The modes of {0} were picked with other channels than "
                    "its last run. Pick them again first.".format(item.name))
            for channel in self.find_channels(channels, item.recording):
                if channel is None:
                    continue
                other = sensors.setdefault(channel.name, channel)
                for a, b in ((channel.position, other.position),
                             (channel.direction, other.direction)):
                    if a is not None and b is not None and not np.allclose(
                            a, b):
                        raise ProjectError(
                            "The channel {0} has another position or "
                            "direction in {1}. Give the sensors which are "
                            "moved names of their own.".format(
                                channel.name, item.name))
        if len({frozenset(item.result.channels) for item in items}) == 1:
            raise ProjectError(
                "The identifications have the same channels, so there is "
                "nothing to merge. Give the sensors which are moved names of "
                "their own.")
        found = [x.name for x in items[0].picked if all(
            any(x.name == y.name for y in item.picked) for item in items)]
        if not found:
            raise ProjectError(
                "No mode is picked with the same name in all of the "
                "identifications")
        modes = []
        for key in found:
            try:
                mode, channels = strid.merge_modes(
                    [item.find_mode(key).mode for item in items],
                    [item.result.channels for item in items])
            except ValueError as error:
                raise ProjectError("{0} can not be merged: {1}. The parts are "
                                   "{2}.".format(key, error, ", ".join(
                                       item.name for item in items))
                                   ) from None
            modes.append(mode)
        return Reference(name, modes, channels, found,
                         parts=[item.name for item in items])

    def _is_merge_outdated(self, reference):
        if not reference.parts:
            return False
        try:
            new = self.find_merged(reference.name, reference.parts)
        except ProjectError:
            return True
        return (new.names != reference.names
                or new.channels != reference.channels
                or not all(np.isclose(a.eigenvalue, b.eigenvalue)
                           and np.allclose(a.eigenvector, b.eigenvector)
                           for a, b in zip(new.modes, reference.modes)))

    def check_merge(self, names, limit=.02):
        """Find modes which may be mixed up in the parts of merged modes

        Different modes can look the same at a few reference sensors, but
        then their frequencies usually differ. A change which is common for
        the modes, e.g. from the temperature, is allowed for when there are
        three or more modes.

        Arguments
        ---------
        names : list[str]
            Names of the identifications, `Reference.parts`
        limit : float
            Largest relative difference of the frequencies of a mode

        Returns
        -------
        list[str]
            A message for each mode where the difference is larger
        """
        items = [self._get_identification(key) for key in names]
        modes = [x.name for x in items[0].picked if all(
            any(x.name == y.name for y in item.picked) for item in items)]
        if not modes:
            return []
        f = np.array([[item.find_mode(x).f for x in modes] for item in items])
        ratio = f/f[0]
        if len(modes) > 2:
            ratio = ratio/np.median(ratio, axis=1)[:, None]
        difference = ratio.max(axis=0)/ratio.min(axis=0) - 1.
        return ["{0} may not be the same mode in all of the parts, the "
                "frequencies are {1} Hz".format(name, ", ".join(
                    "{0:.3f}".format(x) for x in f[:, i]))
                for i, name in enumerate(modes) if difference[i] > limit]

    def find_channels(self, names, recording=None):
        """The channels with these names, or None for those not found

        Arguments
        ---------
        names : list[str]
        recording : Optional[str]
            Name of the recording, by default the first one where the
            channel has a position

        Returns
        -------
        list[Channel or None]
        """
        by_name = {}
        for key, item in self.recordings.items():
            for channel in item.channels:
                if recording is None and channel.position is not None:
                    by_name.setdefault(channel.name, channel)
                elif key == recording:
                    by_name[channel.name] = channel
        return [by_name.get(name) for name in names]

    def find_picked(self, name):
        """The modes of an identification or a reference, to show them

        Returns
        -------
        picked : list[PickedMode]
        channels : list[str]
            Name of each component of the mode shapes, empty if there is no
            result
        sensors : list[Channel or None]
            The channels with their positions
        """
        if name in self.references and name not in self.identifications:
            picked, channels = self.references[name].find_picked()
            return picked, channels, self.find_channels(channels)
        item = self._get_identification(name)
        channels = list(item.result.channels) if item.result else []
        return item.picked, channels, self.find_channels(
            channels, item.recording)

    def save_modes(self, name, path):
        """Save the picked modes of an identification as JSON or CSV

        The mode shapes are scaled as chosen by `set_normalization`. The
        file is read by `strid.load_modes`, and by `load_reference`.

        Arguments
        ---------
        name : str
            Name of the identification, or of a reference
        path : str
            Name of the file, CSV if it ends with ".csv" and JSON otherwise
        """
        found = self.find_picked(name)[0]
        modes, channels = [], []
        for picked in found:
            shape, channels = self.find_shape(name, picked.name)
            modes.append(strid.Mode(picked.eigenvalue, shape))
        strid.save_modes(path, modes, channels or None,
                         [picked.name for picked in found])
        logger.info("Saved %d modes of %s to %s", len(modes), name, path)

    def add_reference(self, name, modes, channels, names=None, source=None):
        """Add modes from another source, to compare with

        Arguments
        ---------
        name : str
            Name of the reference
        modes : list[strid.Mode]
        channels : list[str]
            Name of each component of the mode shapes. The channels with
            the same names as in the project are compared, see
            `set_reference_channel`.
        names : Optional[list[str]]
            Name of each mode

        Returns
        -------
        Reference
        """
        name = str(name)
        if name in self.references or name in self.identifications:
            raise ProjectError("There is another reference or "
                               "identification named {0!r}".format(name))
        try:
            reference = Reference(name, modes, channels, names, source)
        except ValueError as error:
            raise ProjectError(str(error)) from None
        self.references[name] = reference
        self._labels.append("Add reference {0}".format(name))
        logger.info("Added reference %s: %d modes, %d channels", name,
                    len(reference.modes), len(reference.channels))
        return reference

    def load_reference(self, path, name=None):
        """Read modes to compare with from a JSON or CSV file

        The formats are described in `strid.save_modes`, and in
        docs/gui/modes-format.md.

        Arguments
        ---------
        path : str
        name : Optional[str]
            Name of the reference, by default the name of the file
        """
        try:
            modes, channels, names = strid.load_modes(path)
        except (OSError, ValueError) as error:
            raise ProjectError("{0} can not be read as modes: {1}".format(
                os.path.basename(path), error)) from None
        if not modes or not channels:
            raise ProjectError("{0} has no {1}".format(
                os.path.basename(path), "mode shapes" if modes else "modes"))
        if name is None:
            name = _find_free_name(
                os.path.splitext(os.path.basename(path))[0],
                list(self.references) + list(self.identifications))
        return self.add_reference(name, modes, channels, names,
                                  os.path.abspath(path))

    def _get_reference(self, name):
        try:
            return self.references[name]
        except KeyError:
            raise ProjectError(
                "There is no reference named {0!r}, the references are: "
                "{1}".format(name, ", ".join(self.references) or "none")
            ) from None

    def remove_reference(self, name):
        del self.references[self._get_reference(name).name]
        self._labels.append("Remove reference {0}".format(name))

    def rename_reference(self, name, new_name):
        item = self._get_reference(name)
        new_name = str(new_name)
        if new_name in self.references or new_name in self.identifications:
            raise ProjectError("There is another reference or "
                               "identification named {0!r}".format(new_name))
        self.references = OrderedDict(
            (new_name if key == item.name else key, value)
            for key, value in self.references.items())
        self._labels.append("Rename reference {0} to {1}".format(
            item.name, new_name))
        item.name = new_name

    def set_reference_channel(self, name, channel, target=None, sign=None,
                              scale=None):
        """Choose how a channel of a reference is compared

        Arguments
        ---------
        name : str
            Name of the reference
        channel : str
            Name of the channel in the reference
        target : Optional[str]
            Name of the channel of the project it belongs to, "" to leave
            it out of the comparison
        sign : Optional[int]
            -1 if the sensor points the other way, else 1
        scale : Optional[float]
            Factor on the components of the reference
        """
        try:
            self._get_reference(name).set_channel(
                channel, target, sign, scale)
        except ValueError as error:
            raise ProjectError(str(error)) from None
        self._labels.append("Change the channels of {0}".format(name))

    def compare(self, name, reference, min_mac=0.):
        """Compare the picked modes of an identification with other modes

        Arguments
        ---------
        name : str
            Name of the identification
        reference : str
            Name of a reference, or of another identification
        min_mac : float
            Modes are not paired below this MAC

        Returns
        -------
        Comparison
            With the MAC matrix `mac`, the paired modes `pairs` and the
            table `rows` with the differences in frequency and damping
        """
        item = self._get_identification(name)
        if reference in self.identifications:
            other = self.identifications[reference]
            channels = list(other.result.channels) if other.result else []
            other = Reference(
                other.name, [x.mode for x in other.picked], channels,
                [x.name for x in other.picked])
        else:
            other = self._get_reference(reference)
        channels = list(item.result.channels) if item.result else []
        try:
            return compare([x.mode for x in item.picked],
                           [x.name for x in item.picked], channels, other,
                           min_mac)
        except ValueError as error:
            raise ProjectError(str(error)) from None

    def save_script(self, path):
        """Save the session as a plain Python script

        The script repeats the preprocessing, the identifications and the
        picking of the modes with numpy, scipy and strid only, and gives
        the same modes as the project. The raw data of the recordings is
        saved beside it, as `<name>_data.npz`.

        Arguments
        ---------
        path : str
            Name of the script, e.g. "bridge.py"
        """
        from ._script import save_script
        save_script(self, path)
        logger.info("Saved the session as the script %s", path)

    def save_report(self, path, title=None, nperseg=2048,
                    background="Singular values", recordings=None):
        """Save a report of the project as one HTML or PDF file

        The report has the data and the preprocessing, each identification
        with its stabilization diagram, the picked modes with their mode
        shapes, and the comparisons. The figures are inside the file.

        Arguments
        ---------
        path : str
            The report is written as PDF if it ends with ".pdf", which
            needs the packages of the user interface, and else as HTML.
        title : Optional[str]
            By default the name of the project file
        nperseg : int
            Length of the segments of the spectra
        background : str
            Behind the stabilization diagrams: "Singular values",
            "PSD (trace)", "Picked modes and PSD" or "None"
        recordings : Optional[list[str]]
            Names of the recordings which are described, with their
            identifications. The others are listed in a table, and the modes
            are still followed through all of them. By default all
            recordings are described.
        """
        from ._report import save_report
        try:
            save_report(self, path, title=title, nperseg=nperseg,
                        background=background, recordings=recordings,
                        on_progress=self._on_progress)
        except ValueError as error:
            raise ProjectError(str(error)) from None
        logger.info("Saved the report %s", path)

    # Mode shapes and the spatial model

    def set_normalization(self, method="max", channel=None):
        """Choose how the mode shapes are scaled in tables and figures

        Arguments
        ---------
        method : str
            "max" (the largest component is 1), "unit" (the length is 1),
            "real" (the length is 1, and the shape is rotated to be as real
            as possible) or "dof" (the component of `channel` is 1), see
            `strid.normalize_mode_shape`.
        channel : Optional[str]
            Name of the channel for the method "dof"
        """
        if method not in NORMALIZATIONS:
            raise ProjectError("The normalisation is one of {0}".format(
                ", ".join(map(repr, NORMALIZATIONS))))
        if method == "dof" and channel is None:
            raise ProjectError("Give the name of the channel which is 1")
        self.normalization = {
            "method": method,
            "channel": None if method != "dof" else str(channel)}
        self._labels.append("Change the normalisation of the mode shapes")

    def find_shape(self, name, mode_name):
        """The scaled mode shape of a picked mode

        Arguments
        ---------
        name, mode_name : str
            Names of the identification (or reference) and the mode

        Returns
        -------
        shape : 1darray
            Mode shape, scaled as chosen by `set_normalization`
        channels : list[str]
            Name of the channel of each component
        """
        found, channels, _ = self.find_picked(name)
        picked = next((x for x in found if x.name == mode_name), None)
        if picked is None:
            raise ProjectError("There is no picked mode named {0!r} in "
                               "{1!r}".format(mode_name, name))
        if len(channels) != len(picked.eigenvector):
            channels = ["ch{0}".format(i+1)
                        for i in range(len(picked.eigenvector))]
        method, channel = (self.normalization[key]
                           for key in ("method", "channel"))
        dof = None
        if method == "dof":
            if channel not in channels:
                raise ProjectError(
                    "The mode shape is scaled by the channel {0!r}, which "
                    "is not among the channels of {1}".format(
                        channel, name))
            dof = channels.index(channel)
        try:
            shape = strid.normalize_mode_shape(
                picked.eigenvector, method, dof)
        except ValueError as error:
            raise ProjectError(str(error)) from None
        return shape, channels

    def set_spatial_model(self, model, channels=None):
        """Use a spatial model to show the mode shapes in 3D

        The model is made with `strid.spatial`, see the examples of strid.
        It is saved in the project file.

        Arguments
        ---------
        model : strid.spatial.SpatialModel
        channels : Optional[list[str]]
            Name of the channel which is measured by each sensor of the
            model, in the order of `model.sensors`. By default the sensors
            are the outputs of the recording, in order.
        """
        if not isinstance(model, strid.spatial.SpatialModel):
            raise ProjectError(
                "The spatial model must be a strid.spatial.SpatialModel, "
                "not {0}".format(type(model).__name__))
        try:
            description = model.to_dict()
            model.check_consistency()
        except Exception as error:
            raise ProjectError(
                "The spatial model is not valid: {0}".format(error)) from None
        if channels is not None:
            channels = [str(x) for x in channels]
            if len(channels) != len(model.sensors):
                raise ProjectError(
                    "Give the name of one channel for each of the {0} "
                    "sensors of the model".format(len(model.sensors)))
        self.spatial_model, self.sensor_channels = model, channels
        self._spatial = model, description
        self._labels.append("Set the spatial model")
        logger.info("Spatial model with %d nodes, %d elements and %d "
                    "sensors", len(description["nodes"]),
                    len(description["elements"]), len(model.sensors))

    def load_spatial_model(self, path, channels=None, allow_pickle=False):
        """Read a spatial model from a file, see `set_spatial_model`

        Arguments
        ---------
        path : str
            A JSON file written by `strid.spatial.SpatialModel.save`, or a
            pickle of a model.
        channels : Optional[list[str]]
            See `set_spatial_model`. By default the names in the file, if it
            has the list "channels". The method `save_spatial_model` writes
            it, and other programs can add it to the description of the
            model.
        allow_pickle : bool
            A pickle can run any code when it is opened. It is only read
            if this is True, which you should only use for files you have
            made yourself or trust. Save the model as JSON to share it:
            `project.save_spatial_model("model.json")`.
        """
        with open(path, "rb") as file:
            start = file.read(1)
        if start in (b"{", b"[", b" ", b"\n", b"\r", b"\xef"):
            try:
                model = strid.spatial.SpatialModel.load(path)
                with open(path, encoding="utf-8-sig") as file:
                    names = json.load(file).get("channels")
            except strid.spatial.StridError as error:
                text, name = str(error), os.path.basename(path)
                raise ProjectError(text if name in text else "{0}: {1}".format(
                    name, text)) from None
            if channels is None and isinstance(names, list) and (
                    len(names) == len(model.sensors)):
                # Also if no recording has them, since the order of the
                # sensors could give a wrong shape without a message
                channels = names
        elif not allow_pickle:
            raise ProjectError(
                "{0} is not a JSON file. If it is a pickle, it can run any "
                "code when it is opened: only open it if you trust where "
                "it comes from, by allow_pickle=True. The safe format is "
                "JSON, written by model.save(path).".format(
                    os.path.basename(path)))
        else:
            import pickle
            logger.warning("Opening the pickle %s", path)
            with open(path, "rb") as file:
                model = pickle.load(file)
        self.set_spatial_model(model, channels)

    def save_spatial_model(self, path):
        """Write the spatial model and the channels of its sensors as JSON

        The file can be read by `load_spatial_model`, and the model also by
        `strid.spatial.SpatialModel.load`.
        """
        if self.spatial_model is None:
            raise ProjectError("There is no spatial model")
        content = self.spatial_model.to_dict()
        if self.sensor_channels is not None:
            content["channels"] = self.sensor_channels
        text = json.dumps(content, indent=1)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    def remove_spatial_model(self):
        self.spatial_model, self.sensor_channels = None, None
        self._spatial = None, None
        self._labels.append("Remove the spatial model")

    def set_sensor_channels(self, channels=None):
        """Choose the channel of each sensor of the spatial model"""
        if self.spatial_model is None:
            raise ProjectError("There is no spatial model")
        self.set_spatial_model(self.spatial_model, channels)
        self._labels[-1] = "Change the channels of the sensors"

    def find_sensor_shape(self, name, mode_name):
        """The mode shape of a picked mode at the sensors of the model

        Returns
        -------
        1darray
            The scaled mode shape, in the order of the sensors of the
            spatial model. It is given to `spatial_model.U`.
        """
        shape, channels = self.find_shape(name, mode_name)
        return self.to_sensors(shape, channels)

    def to_sensors(self, shape, channels):
        """A mode shape at the sensors of the spatial model

        Arguments
        ---------
        shape : 1darray
            Mode shape
        channels : list[str]
            Name of the channel of each component

        Returns
        -------
        1darray
            The components in the order of the sensors of the model
        """
        if self.spatial_model is None:
            raise ProjectError("There is no spatial model")
        count = len(self.spatial_model.sensors)
        if self.sensor_channels is None:
            if len(channels) != count:
                raise ProjectError(
                    "The spatial model has {0} sensors, but the modes have "
                    "{1} channels. Choose the channel of each sensor."
                    .format(count, len(channels)))
            return np.asarray(shape)
        missing = [x for x in self.sensor_channels if x not in channels]
        if missing:
            raise ProjectError(
                "The channels {0} of the sensors are not among the "
                "channels of the modes. Choose the channel of each sensor."
                .format(", ".join(missing[:5])
                        + (" ..." if len(missing) > 5 else "")))
        return np.asarray(shape)[
            [channels.index(x) for x in self.sensor_channels]]

    # The description of the project, for the file and the history

    def _dump(self):
        """The project as a text (JSON) and the arrays it refers to"""
        arrays = OrderedDict()
        content = OrderedDict([
            ("format", FORMAT), ("version", VERSION),
            ("recordings", [
                item.to_dict(arrays, "recordings/{0}/".format(i))
                for i, item in enumerate(self.recordings.values())]),
            ("identifications", [
                item.to_dict(arrays, "identifications/{0}/".format(i))
                for i, item in enumerate(self.identifications.values())]),
            ("references", [x.to_dict() for x in self.references.values()]),
            ("normalization", self.normalization),
            ("spatial_model", self._describe_spatial_model()),
            ("sensor_channels", self.sensor_channels),
        ])
        return json.dumps(content), arrays

    def _describe_spatial_model(self):
        # The description of a large model takes time, it is made once
        model = self.spatial_model
        if model is None:
            return None
        if self._spatial[0] is not model:
            self._spatial = model, model.to_dict()
        return self._spatial[1]

    def _load(self, text, arrays, read=None):
        content = json.loads(text)
        self.recordings = OrderedDict(
            (x["name"], Recording.from_dict(x, arrays, read))
            for x in content["recordings"])
        self.identifications = OrderedDict(
            (x["name"], Identification.from_dict(x, arrays))
            for x in content["identifications"])
        self.references = OrderedDict(
            (x["name"], Reference.from_dict(x))
            for x in content.get("references", []))
        self.normalization = dict(content.get(
            "normalization", {"method": "max", "channel": None}))
        self.sensor_channels = content.get("sensor_channels")
        description = content.get("spatial_model")
        if description is None:
            self.spatial_model, self._spatial = None, (None, None)
        elif description != self._spatial[1]:
            self.spatial_model = strid.spatial.SpatialModel.from_dict(
                description)
            self._spatial = self.spatial_model, description
        else:
            self.spatial_model = self._spatial[0]

    @staticmethod
    def _is_same(a, b):
        """True if two descriptions from `_dump` are the same"""
        return a[0] == b[0] and list(a[1]) == list(b[1]) and all(
            x is y for x, y in zip(a[1].values(), b[1].values()))

    # History

    def record(self, label=None):
        """Add the present state to the history, if it has changed

        The user interface calls this after each command in the console,
        such that the command can be undone. A script only needs it to use
        `undo`.

        Arguments
        ---------
        label : Optional[str]
            Name of the change, by default from the methods which were
            called.

        Returns
        -------
        bool
            True if the project was changed since the last call
        """
        state = self._dump()
        labels, self._labels = self._labels, []
        if self._history and self._is_same(
                state, self._history[self._position][1:]):
            return False
        if label is None:
            label = labels[0] if labels else "Change in the console"
            if len(labels) > 1:
                label += " and {0} more".format(len(labels)-1)
        del self._history[self._position+1:]
        self._history.append((label,) + state)
        del self._history[:-MAX_HISTORY]
        self._position = len(self._history) - 1
        return True

    @property
    def can_undo(self):
        return self._position > 0

    @property
    def can_redo(self):
        return self._position < len(self._history) - 1

    @property
    def undo_label(self):
        """Name of the change which `undo` removes, or None"""
        return self._history[self._position][0] if self.can_undo else None

    @property
    def redo_label(self):
        return self._history[self._position+1][0] if self.can_redo else None

    @property
    def history(self):
        """Names of the changes, the last one first"""
        return [x[0] for x in self._history[self._position:0:-1]]

    def _move(self, step):
        self.record()
        if not 0 <= self._position + step < len(self._history):
            raise ProjectError("There is nothing to {0}".format(
                "undo" if step < 0 else "redo"))
        label = self._history[self._position + max(step, 0)][0]
        self._position += step
        self._load(*self._history[self._position][1:])
        logger.info("%s: %s", "Undo" if step < 0 else "Redo", label)
        return label

    def undo(self):
        """Take back the last change, returns its name"""
        return self._move(-1)

    def redo(self):
        """Do the change which was undone again, returns its name"""
        return self._move(1)

    # The file

    @property
    def is_changed(self):
        """True if there are changes which are not saved"""
        return not self._is_same(self._dump(), self._saved)

    def _write(self, path):
        text, arrays = self._dump()
        self._write_state(path, text, arrays)
        return text, arrays

    @staticmethod
    def _write_state(path, text, arrays):
        """Write what `_dump` returned, which can be done in a thread"""
        content = json.loads(text, object_pairs_hook=OrderedDict)
        content["strid_version"] = strid.__version__
        content["saved"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        # Paths relative to the project file, to move them together
        folder = os.path.dirname(os.path.abspath(path))
        for item in content["recordings"]:
            if item["source"] is not None:
                try:
                    item["source"]["relative_path"] = os.path.relpath(
                        item["source"]["path"], folder).replace("\\", "/")
                except ValueError:  # Another drive
                    item["source"]["relative_path"] = None
        temporary = "{0}.{1}.tmp".format(path, os.getpid())
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as fp:
                fp.writestr("project.json", json.dumps(content, indent=1))
                for name, array in arrays.items():
                    info = zipfile.ZipInfo(
                        "arrays/{0}.npy".format(name), time.localtime()[:6])
                    info.compress_type = _find_compression(array)
                    # The fastest level: the file is 5 % larger than with
                    # the usual one, and is written in a fourth of the time
                    setattr(info, "compress_level" if hasattr(
                        info, "compress_level") else "_compresslevel", 1)
                    with fp.open(info, "w", force_zip64=True) as part:
                        np.lib.format.write_array(
                            part, array, allow_pickle=False)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def save(self, path=None):
        """Save the project to a file

        Arguments
        ---------
        path : Optional[str]
            Name of the file, which usually ends with ".strid". By default
            the file which the project was opened from or saved to.
        """
        path = path or self.path
        if path is None:
            raise ProjectError("Give the name of the file")
        self._saved = self._write(path)
        self.path = os.path.abspath(path)
        logger.info("Saved %s", self.path)

    def save_copy(self, path):
        """Save a copy, the project remains with its own file and changes"""
        self._write(path)

    @classmethod
    def open(cls, path):
        """Open a project file

        Returns
        -------
        Project
            With `warnings` if something was wrong with the files of the
            recordings which are not kept in the project file.

        Raises
        ------
        ProjectError
            If the file is not a project, or is from a newer version
        """
        try:
            with zipfile.ZipFile(path) as fp:
                content = json.loads(fp.read("project.json").decode("utf-8"))
                if content.get("format") != FORMAT:
                    raise ProjectError("The file is not a strid project")
                if content.get("version", 0) > VERSION:
                    raise ProjectError(
                        "The project is saved by strid {0}, which is newer "
                        "than this version ({1}). Update strid to open it."
                        .format(content.get("strid_version", "?"),
                                strid.__version__))
                arrays = {}
                for name in fp.namelist():
                    if name.startswith("arrays/") and name.endswith(".npy"):
                        array = np.load(io.BytesIO(fp.read(name)),
                                        allow_pickle=False)
                        array.flags.writeable = False
                        arrays[name[len("arrays/"):-len(".npy")]] = array
        except ProjectError:
            raise
        except (OSError, KeyError, ValueError, TypeError, AttributeError,
                EOFError, RuntimeError, zipfile.BadZipFile,
                zlib.error) as error:
            raise ProjectError("{0} can not be opened as a strid project: "
                               "{1}".format(path, error)) from error
        project = cls()
        folder = os.path.dirname(os.path.abspath(path))

        def read(source):
            candidates = [source["path"]]
            if source.get("relative_path"):
                candidates.insert(0, os.path.join(
                    folder, source["relative_path"]))
            for candidate in candidates:
                if os.path.exists(candidate):
                    source["path"] = os.path.abspath(candidate)
                    return read_file(candidate, **source["options"]).data
            raise ProjectError(
                "The measurements in {0} are not found. The project has "
                "only the path to this file, not the data.".format(
                    source["path"]))
        try:
            checksums = {x["name"]: x.get("checksum")
                         for x in content["recordings"] if x["data"] is None}
            for item in content["recordings"]:
                if item["source"] is not None:
                    item["source"].pop("relative_path", None)
            project._load(json.dumps(content), arrays, read)
        except KeyError as error:
            raise ProjectError("The project file is incomplete, {0} is "
                               "missing".format(error)) from error
        except strid.spatial.StridError as error:
            raise ProjectError(str(error)) from error
        except (ProjectError, ReadError):
            raise
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ProjectError("The project file is damaged: {0}".format(
                error)) from error
        for name, checksum in checksums.items():
            if project.recordings[name].checksum != checksum:
                project.warnings.append(
                    "The file with the measurements of {0!r} has changed "
                    "since the project was saved. The identifications are "
                    "from the old data.".format(name))
        project.path = os.path.abspath(path)
        project._labels = []
        project._history, project._position = [], -1
        project.record("Open {0}".format(os.path.basename(path)))
        project._saved = project._history[-1][1:]
        logger.info("Opened %s", project.path)
        return project
