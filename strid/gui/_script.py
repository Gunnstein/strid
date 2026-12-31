# -*- coding: utf-8 -*-
"""The session as a plain Python script, which gives the same numbers

The script uses numpy, scipy and strid only, not the user interface.
"""
import os
import re
import time
from collections import OrderedDict
import numpy as np
import strid
from ._code import format_value
from ._identify import METHODS
from ._preprocess import find_resample_ratio

__all__ = ["make_script", "save_script"]

_HEAD = '''# -*- coding: utf-8 -*-
"""{title}

Written by the user interface of strid {version}, {date}. The script
repeats the session with plain strid, and gives the same modes.
"""
import os
import numpy as np
import scipy.integrate
import scipy.signal
import strid

folder = os.path.dirname(os.path.abspath(__file__))
with np.load(os.path.join(folder, {data!r})) as fp:
    data = {{name: fp[name] for name in fp.files}}


def find_mode(modes, f):
    """The mode with the natural frequency closest to f (Hz)"""
    return min(modes, key=lambda mode: abs(mode.f - f))
'''


# Arguments of numpy.savez, which can not be names of arrays
_RESERVED = ("file", "args", "kwds", "allow_pickle")


def _to_line(text):
    """Text for a comment, on one line"""
    return " ".join(str(text).split())


def _find_names(names, used=()):
    """A Python name for each name, e.g. for "Span 1" span_1"""
    found, used = OrderedDict(), set(used)
    for name in names:
        text = "".join(x if ("a" + x).isidentifier() else "_" for x in name)
        text = re.sub("_+", "_", text).strip("_").lower() or "x"
        if not text.isidentifier():  # It starts with a digit
            text = "x" + text
        base, number = text, 2
        while text in used:
            text = "{0}_{1}".format(base, number)
            number += 1
        used.add(text)
        found[name] = text
    return found


def _format_estimator(item, references):
    """Lines which make the estimator and find the modes of each order"""
    p = OrderedDict(METHODS[item.method].defaults, **item.parameters)
    refs = "" if references is None else ", ix_references={0!r}".format(
        list(references))
    orders = item.format_orders()
    if item.method in ("ssi-cov", "ssi-data", "csi"):
        cls = {"ssi-cov": "CovarianceDrivenStochasticSID(y, fs",
               "ssi-data": "DataDrivenStochasticSID(y, fs",
               "csi": "CombinedDeterministicStochasticSID(u, y, fs"
               }[item.method]
        return [
            "estimator = strid.{0}{1})".format(cls, refs),
            "modes = dict()",
            "for order in {0}:".format(orders),
            "    A, C = estimator.perform(order, {0})[:2]".format(
                int(p["block_rows"])),
            "    modes[order] = strid.Mode.find_modes_from_ss(A, C, fs)"]
    options = "sgn_exp_basis={0}, constrain_N0={1}".format(
        format_value(p["sgn_exp_basis"]), p["constrain_N0"])
    if item.method == "plscf-frf":
        lines = [
            "H = strid.find_frf_matrix(u, y, estimator={0!r}, fs=fs, "
            "nperseg={1})".format(p["estimator"], int(p["nperseg"])),
            "estimator = strid.PolyReferenceLSCF(H, fs, {0})".format(options)]
    else:
        lines = [
            "x = y" if references is None else "x = y[{0!r}]  # {1}".format(
                list(references), "References"),
            "S = strid.find_positive_psd_matrix(x, y, nfft={0}, "
            "window={1!r})".format(int(p["nfft"]), p["window"]),
            "estimator = strid.PolyReferenceLSCF.from_psd(S, fs, {0})".format(
                options)]
    return lines + [
        "modes = dict()",
        "for order in {0}:".format(orders),
        "    N, D = estimator.perform(order, {0})".format(item.orders[-1]),
        "    with np.errstate(divide=\"ignore\", invalid=\"ignore\"):",
        "        modes[order] = strid.Mode.find_modes_from_rmfd(N, D, fs)"]


def make_script(project, data_file="data.npz", title=None):
    """Python code which repeats the session with plain strid

    Arguments
    ---------
    project : Project
    data_file : str
        Name of the npz file with the raw data of the recordings, in the
        folder of the script, see `save_script`.
    title : Optional[str]

    Returns
    -------
    str
        The script. It leaves the picked modes of each identification in a
        list named `<identification>_modes`, with the mode shapes scaled as
        in the user interface, and prints a table of them.
    """
    if title is None:
        title = "System identification with strid"
        if project.path:
            title = "System identification of {0}".format(os.path.splitext(
                os.path.basename(project.path))[0])
    lines = [_HEAD.format(
        # Without anything which ends or changes the docstring
        title=_to_line(title).replace("\\", "/").replace('"', "'"),
        version=strid.__version__,
        date=time.strftime("%Y-%m-%d"), data=data_file)]
    keys = _find_names(project.recordings, _RESERVED)
    names = _find_names(project.identifications,
                        ["data", "folder", "modes", "estimator", "order", "fp",
                         "y", "u", "fs", "x", "np", "strid", "scipy", "os",
                         "parts", "merged", "mode", "name", "key"])
    # One which has not been run may fail, and has no picked modes
    items = [item for item in project.identifications.values()
             if item.result is not None]
    left_out = [item.name for item in project.identifications.values()
                if item.result is None]
    if left_out:
        lines += [""] + [
            "# Identification {0} has not been run, and is left out".format(
                _to_line(name)) for name in left_out]
    used = [item.recording for item in items]
    method, channel = (project.normalization[key]
                       for key in ("method", "channel"))
    for name, recording in project.recordings.items():
        if name not in used:
            continue
        lines += ["", "", "# Recording {0}: {1} channels, {2:g} Hz".format(
            _to_line(name), len(recording.channels), recording.fs),
            "y_all = data[{0!r}]  # Each row is a channel".format(keys[name]),
            "fs = {0}".format(format_value(float(recording.fs)))]
        steps = [step for step in recording.steps if step.enabled]
        if steps:
            lines += ["", "# Preprocessing", "y = y_all"]
            fs = recording.fs
            for step in steps:
                lines += ["# {0}".format(step.describe())]
                lines += step.to_code(fs).split("\n")
                if step.kind == "decimate":
                    fs = fs/step.parameters["factor"]
                elif step.kind == "resample":
                    up, down = find_resample_ratio(
                        fs, step.parameters["new_fs"])
                    fs = fs*up/down
            lines += ["y_all = y"]
        outputs = recording.find_indices("output")
        inputs = recording.find_indices("input")
        lines += ["", "# Outputs: {0}".format(", ".join(
            _to_line(recording.channels[i].name) for i in outputs)),
            "y = y_all[{0!r}]".format(outputs)]
        if inputs:
            lines += ["# Inputs: {0}".format(", ".join(
                _to_line(recording.channels[i].name) for i in inputs)),
                "u = y_all[{0!r}]".format(inputs)]
        channels = [recording.channels[i].name for i in outputs]
        for item in items:
            if item.recording != name:
                continue
            key = names[item.name]
            lines += ["", "# Identification {0}: {1}".format(
                _to_line(item.name), METHODS[item.method].title)]
            if item.is_outdated(recording):
                lines += ["# The data or the settings were changed after the "
                          "modes were picked, so the modes",
                          "# can differ from those in the user interface"]
            lines += _format_estimator(
                item, recording.find_references(item.references))
            lines += ["modes = strid.filter_modes(modes)",
                      "{0}_poles = modes".format(key)]
            lines += ["", "# The picked modes: model order and frequency",
                      "{0}_modes = [".format(key)]
            for picked in item.picked:
                lines += ["    find_mode(modes[{0}], {1}),  # {2}".format(
                    picked.order, format_value(float(picked.mode.f)),
                    _to_line(picked.name))]
            lines += ["]"]
            if method == "dof":
                options = '"dof", {0}'.format(
                    channels.index(channel) if channel in channels else None)
            else:
                options = repr(method)
            if method == "dof" and channel not in channels:
                lines += ["# The mode shapes are not scaled, {0} is not among "
                          "the outputs".format(_to_line(channel))]
            else:
                lines += [
                    "# Scale the mode shapes",
                    "{0}_modes = [strid.Mode(mode.eigenvalue, "
                    "strid.normalize_mode_shape(".format(key),
                    "    mode.eigenvector, {0})) for mode in {1}_modes]"
                    .format(options, key)]
            lines += [
                "{0}_names = {1!r}".format(
                    key, [picked.name for picked in item.picked]),
                "print({0!r})".format(item.name),
                "for name, mode in zip({0}_names, {0}_modes):".format(key),
                '    print("  {0:12s} f = {1:8.4f} Hz, xi = {2:6.3f} %, '
                'MPC = {3:5.1f} %".format(',
                "        name, mode.f, 100*mode.xi, 100*mode.mpc))"]
    lines += _format_merged(project, names)
    return "\n".join(lines) + "\n"


def _format_merged(project, keys):
    """The modes which are merged from several identifications"""
    lines = []
    for reference in project.references.values():
        items = [project.identifications.get(x) for x in reference.parts or ()]
        if not items or any(
                item is None or item.result is None
                or not set(reference.names) <= {x.name for x in item.picked}
                for item in items):
            if reference.parts:
                lines += ["", "", "# {0} is left out, since the modes which "
                          "it was merged from".format(
                              _to_line(reference.name)),
                          "# are not in the project any more"]
            continue
        lines += ["", "", "# {0}, merged from {1}".format(
            _to_line(reference.name), _to_line(", ".join(reference.parts)))]
        if project.is_outdated(reference.name):
            lines += ["# The picked modes were changed after they were merged "
                      "in the project, so the",
                      "# numbers are not the same as there"]
        lines += ["parts = ["]
        for item in items:
            lines += ["    ({0}_names, {0}_modes, {1!r}),".format(
                keys[item.name], list(item.result.channels))]
        lines += [
            "]",
            "merged = {}",
            "for name in {0!r}:".format(reference.names),
            "    merged[name] = strid.merge_modes(",
            "        [modes[names.index(name)] for names, modes, _ in parts],",
            "        [channels for _, _, channels in parts])",
            "print({0!r})".format(reference.name),
            "for name, (mode, channels) in merged.items():",
            '    print("  {0:12s} f = {1:8.4f} Hz, xi = {2:6.3f} %, '
            '{3} channels".format(',
            "        name, mode.f, 100*mode.xi, len(channels)))"]
    return lines


def save_script(project, path):
    """Save the session as a Python script, and the raw data beside it

    Arguments
    ---------
    project : Project
    path : str
        Name of the script. The raw data of the recordings is saved in the
        same folder as `<name>_data.npz`.
    """
    data_path = os.path.splitext(path)[0] + "_data.npz"
    keys = _find_names(project.recordings, _RESERVED)
    np.savez_compressed(data_path, **{
        keys[name]: np.asarray(recording.data)
        for name, recording in project.recordings.items()})
    text = make_script(project, os.path.basename(data_path))
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(text)
    return text
