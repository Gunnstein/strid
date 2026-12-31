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
import io
import json
import logging
import os
import time
import zipfile
import numpy as np
import strid
from ._identify import Identification
from ._preprocess import Step, STEPS
from ._readers import read_file
from ._recording import Channel, Recording

__all__ = ["Project", "ProjectError", "FORMAT", "VERSION"]

FORMAT = "strid-project"
VERSION = 1
MAX_HISTORY = 200
logger = logging.getLogger("strid.gui")


class ProjectError(ValueError):
    """Something is wrong in the project, or in a project file"""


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
    path : str or None
        The file of the project
    warnings : list[str]
        Problems which were found when the project was opened
    """
    def __init__(self):
        self.recordings = OrderedDict()
        self.identifications = OrderedDict()
        self.path = None
        self.warnings = []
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
        content = read_file(path, **options)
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
            "detrend", "filter", "decimate", "resample", "cut", "scale",
            "integrate" or "differentiate"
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
        self.identifications = OrderedDict(
            (new_name if key == item.name else key, value)
            for key, value in self.identifications.items())
        self._labels.append("Rename identification {0} to {1}".format(
            item.name, new_name))
        item.name = new_name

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
        """True if the data or settings were changed after the run"""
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
                if not value > 0:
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
        ])
        return json.dumps(content), arrays

    def _load(self, text, arrays, read=None):
        content = json.loads(text)
        self.recordings = OrderedDict(
            (x["name"], Recording.from_dict(x, arrays, read))
            for x in content["recordings"])
        self.identifications = OrderedDict(
            (x["name"], Identification.from_dict(x, arrays))
            for x in content["identifications"])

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
                    buffer = io.BytesIO()
                    np.save(buffer, array, allow_pickle=False)
                    fp.writestr("arrays/{0}.npy".format(name),
                                buffer.getvalue())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        return text, arrays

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
        except (OSError, KeyError, zipfile.BadZipFile,
                json.JSONDecodeError) as error:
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
        checksums = {x["name"]: x.get("checksum")
                     for x in content["recordings"] if x["data"] is None}
        for item in content["recordings"]:
            if item["source"] is not None:
                item["source"].pop("relative_path", None)
        try:
            project._load(json.dumps(content), arrays, read)
        except KeyError as error:
            raise ProjectError("The project file is incomplete, {0} is "
                               "missing".format(error)) from error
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
