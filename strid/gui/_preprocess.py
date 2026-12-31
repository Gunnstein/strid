# -*- coding: utf-8 -*-
"""Preprocessing of measurements as an ordered list of steps

The raw data is never changed, the steps are applied to a copy each time the
processed data is needed. This module does not depend on Qt.
"""
from collections import OrderedDict
from fractions import Fraction
import json
import threading
import numpy as np
import scipy.integrate
import scipy.signal
import strid

__all__ = ["Step", "STEPS", "process"]


class Parameter(object):
    """Description of a parameter of a step, or of an identification method

    Arguments
    ---------
    name : str
        Name of the keyword argument
    default
        Default value. The type of the default value is the type of the
        parameter, a tuple of two floats is a pair of values.
    label : str
        Short text for a form
    doc : str
        Explanation for the user
    choices : Optional[list]
        The allowed values, if there are only some
    optional : bool
        True if None is an allowed value
    """
    def __init__(self, name, default, label, doc, choices=None,
                 optional=False):
        self.name, self.default, self.label = name, default, label
        self.doc, self.choices, self.optional = doc, choices, optional


def _to_whole(value, name):
    """A whole number, or a ValueError with a message for the user"""
    try:
        if int(value) == value:
            return int(value)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError("{0} must be a whole number, not {1!r}".format(
        name, value))


def _detrend(y, fs, type="linear"):
    return scipy.signal.detrend(y, axis=1, type=type), fs


def _find_rows(channels, y):
    """The numbers of the channels, or a ValueError for the user"""
    channels = [_to_whole(c, "The number of a channel") for c in channels]
    if any(not 0 <= c < len(y) for c in channels):
        raise ValueError(
            "The numbers of the channels must be from 0 to {0}".format(
                len(y) - 1))
    return channels


def _remove_spikes(y, fs, limit=10., width=2, channels=None):
    if channels is None:
        return strid.remove_spikes(y, limit=limit, width=width), fs
    y, channels = np.array(y, dtype=float), _find_rows(channels, y)
    y[channels] = strid.remove_spikes(y[channels], limit=limit, width=width)
    return y, fs


def _find_sos(fs, type, order, low, high):
    nyquist = fs/2
    if type in ("lowpass", "highpass"):
        cutoff = high if type == "lowpass" else low
        if cutoff is None:
            raise ValueError(
                "A {0} filter needs the {1} cut-off frequency".format(
                    type, "upper" if type == "lowpass" else "lower"))
    else:
        if low is None or high is None or not low < high:
            raise ValueError(
                "A {0} filter needs a lower and an upper cut-off frequency, "
                "with the lower first".format(type))
        cutoff = (low, high)
    if not 0 < np.max(cutoff) < nyquist or not np.min(cutoff) > 0:
        raise ValueError(
            "The cut-off frequencies must be between 0 and half of the "
            "sampling rate, {0:g} Hz".format(nyquist))
    order = _to_whole(order, "The order of the filter")
    if order < 1:
        raise ValueError("The order of the filter must be 1 or larger")
    return scipy.signal.butter(order, cutoff, btype=type, fs=fs, output="sos")


def _filter(y, fs, type="lowpass", order=4, low=None, high=None,
            zero_phase=True):
    sos = _find_sos(fs, type, order, low, high)
    if zero_phase:
        return scipy.signal.sosfiltfilt(sos, y, axis=1), fs
    return scipy.signal.sosfilt(sos, y, axis=1), fs


def _decimate(y, fs, factor=2):
    factor = _to_whole(factor, "The factor")
    if factor < 1:
        raise ValueError("The factor must be 1 or larger")
    if factor == 1:
        return y, fs
    return scipy.signal.decimate(y, factor, ftype="fir", axis=1), fs/factor


def find_resample_ratio(fs, new_fs):
    """Integers `up` and `down` such that new_fs = fs*up/down (approx.)"""
    ratio = Fraction(new_fs/fs).limit_denominator(1000)
    return ratio.numerator, ratio.denominator


def _resample(y, fs, new_fs=100.):
    if not 0 < new_fs < np.inf:
        raise ValueError("The new sampling rate must be positive")
    up, down = find_resample_ratio(fs, new_fs)
    return scipy.signal.resample_poly(y, up, down, axis=1), fs*up/down


def _cut(y, fs, start=0., stop=None):
    if not np.isfinite(start) or not (stop is None or np.isfinite(stop)):
        raise ValueError("The start and the stop of the cut must be numbers")
    i = max(int(round(start*fs)), 0)
    j = y.shape[1] if stop is None else int(round(stop*fs))
    if j - i < 2:
        raise ValueError("Nothing is left of the recording after the cut")
    return y[:, i:j], fs


def _scale(y, fs, factor=1., channels=None):
    if not np.isfinite(factor):
        raise ValueError("The factor must be a number, not {0!r}".format(
            factor))
    if channels is None:
        return y*factor, fs
    y, channels = np.array(y, dtype=float), _find_rows(channels, y)
    y[channels] *= factor
    return y, fs


def _integrate(y, fs):
    return scipy.integrate.cumulative_trapezoid(
        y, dx=1/fs, axis=1, initial=0.), fs


def _differentiate(y, fs):
    return np.gradient(y, 1/fs, axis=1), fs


class StepKind(object):
    """A kind of preprocessing step

    Arguments
    ---------
    name : str
        Used in the project file and in `Step(kind)`
    title : str
        Shown to the user
    function : callable
        Called with y, fs and the parameters, returns the new y and fs
    parameters : list[Parameter]
    code : str
        Python code for a script, which uses the variables `y` and `fs`,
        with the parameters given as format fields.
    doc : str
        Explanation for the user
    """
    def __init__(self, name, title, function, parameters, code, doc):
        self.name, self.title, self.function = name, title, function
        self.parameters, self.code, self.doc = parameters, code, doc

    @property
    def defaults(self):
        return OrderedDict((p.name, p.default) for p in self.parameters)


_FILTER_TYPES = ["lowpass", "highpass", "bandpass", "bandstop"]

STEPS = OrderedDict((kind.name, kind) for kind in [
    StepKind(
        "detrend", "Detrend", _detrend,
        [Parameter("type", "linear", "Type",
                   "Remove a straight line (linear) or the mean value "
                   "(constant) from each channel.",
                   choices=["linear", "constant"])],
        "y = scipy.signal.detrend(y, axis=1, type={type!r})",
        "Remove the mean value or a linear trend from each channel."),
    StepKind(
        "remove_spikes", "Remove spikes", _remove_spikes,
        [Parameter("limit", 10., "Limit",
                   "A spike is this many times larger than the variation of "
                   "the samples around it. A lower limit finds more."),
         Parameter("width", 2, "Longest spike [samples]",
                   "The largest number of samples in a spike."),
         Parameter("channels", None, "Channels", "Numbers of the channels, "
                   "starting from 0. Empty for all channels.",
                   optional=True)],
        None,
        "Replace single samples which are far from those around them, e.g. "
        "from a loose cable, by a straight line. Use it before a filter or "
        "a decimation, which spread a spike in time. Leave out the force "
        "from a hammer, which can look like a spike."),
    StepKind(
        "filter", "Filter", _filter,
        [Parameter("type", "lowpass", "Type", "Which frequencies to keep.",
                   choices=_FILTER_TYPES),
         Parameter("low", None, "Lower cut-off [Hz]",
                   "Used by highpass, bandpass and bandstop filters.",
                   optional=True),
         Parameter("high", None, "Upper cut-off [Hz]",
                   "Used by lowpass, bandpass and bandstop filters.",
                   optional=True),
         Parameter("order", 4, "Order", "Order of the Butterworth filter. "
                   "A zero-phase filter is applied twice, which doubles the "
                   "effective order."),
         Parameter("zero_phase", True, "Zero phase",
                   "Filter forwards and backwards, which gives no phase "
                   "shift. Mode shapes are not affected by the filter "
                   "then.")],
        None,
        "Butterworth filter. The same filter is applied to all channels."),
    StepKind(
        "decimate", "Decimate", _decimate,
        [Parameter("factor", 2, "Factor",
                   "Keep every n-th sample. An anti-aliasing (FIR) filter "
                   "is applied first, without phase shift.")],
        'y = scipy.signal.decimate(y, {factor}, ftype="fir", axis=1)\n'
        "fs = fs/{factor}",
        "Reduce the sampling rate by a whole number, with an anti-aliasing "
        "filter."),
    StepKind(
        "resample", "Resample", _resample,
        [Parameter("new_fs", 100., "New sampling rate [Hz]",
                   "The data is resampled by a polyphase filter, which also "
                   "prevents aliasing.")],
        None,
        "Change the sampling rate to any value, with an anti-aliasing "
        "filter."),
    StepKind(
        "cut", "Cut in time", _cut,
        [Parameter("start", 0., "Start [s]", "Time of the first sample to "
                   "keep, from the start of the recording."),
         Parameter("stop", None, "Stop [s]", "Time where the recording is "
                   "cut, empty for the end of the recording.",
                   optional=True)],
        None,
        "Keep only a part of the recording."),
    StepKind(
        "scale", "Scale", _scale,
        [Parameter("factor", 1., "Factor", "All values are multiplied by "
                   "this, e.g. 9.81 to convert from g to m/s²."),
         Parameter("channels", None, "Channels", "Numbers of the channels "
                   "to scale, starting from 0. Empty for all channels.",
                   optional=True)],
        None,
        "Multiply the channels by a factor, e.g. to change the unit or the "
        "sign."),
    StepKind(
        "integrate", "Integrate", _integrate, [],
        "y = scipy.integrate.cumulative_trapezoid(y, dx=1/fs, axis=1, "
        "initial=0.)",
        "Integrate in time by the trapezoidal rule, e.g. from acceleration "
        "to velocity. Add a detrend or highpass step afterwards to remove "
        "the drift."),
    StepKind(
        "differentiate", "Differentiate", _differentiate, [],
        "y = np.gradient(y, 1/fs, axis=1)",
        "Differentiate in time by central differences, e.g. from "
        "displacement to velocity."),
])


def _format_code(step):
    """Python code for the kinds of steps which have no fixed template"""
    p = step.parameters
    if step.kind == "filter":
        if p["type"] == "lowpass":
            cutoff = repr(p["high"])
        elif p["type"] == "highpass":
            cutoff = repr(p["low"])
        else:
            cutoff = "({0!r}, {1!r})".format(p["low"], p["high"])
        function = "sosfiltfilt" if p["zero_phase"] else "sosfilt"
        return ("sos = scipy.signal.butter({0}, {1}, btype={2!r}, fs=fs, "
                'output="sos")\ny = scipy.signal.{3}(sos, y, axis=1)'.format(
                    p["order"], cutoff, p["type"], function))
    if step.kind == "resample":
        return ("up, down = {0}, {1}  # Sampling rate {2:g} Hz\n"
                "y = scipy.signal.resample_poly(y, up, down, axis=1)\n"
                "fs = fs*up/down").format("{up}", "{down}", p["new_fs"])
    if step.kind == "cut":
        stop = "" if p["stop"] is None else "int(round({0!r}*fs))".format(
            p["stop"])
        return "y = y[:, int(round({0!r}*fs)):{1}]".format(p["start"], stop)
    if step.kind == "remove_spikes":
        rows = "" if p["channels"] is None else "[{0!r}]".format(
            list(p["channels"]))
        code = ("y{0} = strid.remove_spikes(y{0}, limit={1!r}, "
                "width={2!r})").format(rows, p["limit"], p["width"])
        return "y = np.array(y, dtype=float)\n" + code if rows else code
    if step.kind == "scale":
        if p["channels"] is None:
            return "y = y*{0!r}".format(p["factor"])
        return "y = np.array(y, dtype=float)\ny[{0!r}] *= {1!r}".format(
            list(p["channels"]), p["factor"])
    raise ValueError("Unknown kind of step: {0}".format(step.kind))


class Step(object):
    """A preprocessing step

    Arguments
    ---------
    kind : str
        One of the names in `STEPS`, e.g. "detrend", "filter" or "decimate"
    enabled : bool, optional
        A step which is switched off is kept in the list, but not applied.
    parameters
        Parameters of the step, see `STEPS[kind].parameters`.

    Example
    -------
    >>> step = Step("filter", type="bandpass", low=.5, high=20.)
    >>> y, fs = step.apply(y, fs)
    """
    def __init__(self, kind, enabled=True, **parameters):
        if kind not in STEPS:
            raise ValueError("Unknown kind of step {0!r}, use one of: {1}"
                             .format(kind, ", ".join(STEPS)))
        defaults = STEPS[kind].defaults
        unknown = set(parameters) - set(defaults)
        if unknown:
            raise ValueError(
                "The step {0!r} has no parameter {1!r}, it has: {2}".format(
                    kind, sorted(unknown)[0], ", ".join(defaults) or "none"))
        self.kind, self.enabled = kind, bool(enabled)
        self.parameters = OrderedDict(defaults, **parameters)
        if self.parameters.get("channels") is not None:
            self.parameters["channels"] = [
                int(x) for x in self.parameters["channels"]]

    def __repr__(self):
        return "Step({0})".format(", ".join(
            [repr(self.kind)] + ["enabled=False"]*(not self.enabled)
            + ["{0}={1!r}".format(k, v) for k, v in self.changed.items()]))

    @property
    def changed(self):
        """The parameters which differ from the default values"""
        defaults = STEPS[self.kind].defaults
        return OrderedDict((k, v) for k, v in self.parameters.items()
                           if v != defaults[k])

    @property
    def title(self):
        return STEPS[self.kind].title

    def describe(self):
        """Short text with the kind of the step and its parameters"""
        p = self.parameters
        if self.kind == "filter":
            limits = [p["low"], p["high"]]
            if p["type"] == "lowpass":
                limits = [p["high"]]
            elif p["type"] == "highpass":
                limits = [p["low"]]
            text = "{0} {1} Hz, order {2}".format(
                p["type"].capitalize(), "-".join(
                    "?" if x is None else "{0:g}".format(x)
                    for x in limits),
                p["order"])
            return text + ("" if p["zero_phase"] else ", causal")
        if self.kind == "detrend":
            return "Detrend ({0})".format(p["type"])
        if self.kind == "remove_spikes":
            return "Remove spikes (limit {0:g}{1})".format(
                p["limit"], "" if p["channels"] is None else
                ", channels {0}".format(", ".join(map(str, p["channels"]))))
        if self.kind == "decimate":
            return "Decimate by {0}".format(p["factor"])
        if self.kind == "resample":
            return "Resample to {0:g} Hz".format(p["new_fs"])
        if self.kind == "cut":
            return "Cut from {0:g} s to {1}".format(
                p["start"], "the end" if p["stop"] is None
                else "{0:g} s".format(p["stop"]))
        if self.kind == "scale":
            return "Scale by {0:g}{1}".format(
                p["factor"], "" if p["channels"] is None else
                " (channels {0})".format(", ".join(map(str, p["channels"]))))
        return self.title

    def apply(self, y, fs):
        """Apply the step, also if it is switched off

        Arguments
        ---------
        y : 2darray
            Data where each row is a channel
        fs : float
            Sampling rate (Hz)

        Returns
        -------
        y : 2darray
        fs : float
        """
        return STEPS[self.kind].function(y, fs, **self.parameters)

    def to_code(self, fs=None):
        """Python code which applies the step to the variables `y` and `fs`

        Arguments
        ---------
        fs : Optional[float]
            Sampling rate before the step, needed by the resample step.
        """
        code = STEPS[self.kind].code
        if code is not None:
            return code.format(**self.parameters)
        code = _format_code(self)
        if self.kind == "resample":
            if fs is None:
                raise ValueError("The sampling rate is needed")
            up, down = find_resample_ratio(fs, self.parameters["new_fs"])
            code = code.format(up=up, down=down)
        return code

    def to_dict(self):
        return dict(kind=self.kind, enabled=self.enabled, **self.parameters)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)


_CACHE = OrderedDict()  # Processed data, the last ones which were used
_LOCK = threading.RLock()
_CACHE_SIZE = 6


def process(y, fs, steps):
    """Apply the steps which are switched on, in order

    The result is remembered for the same data and steps. The returned array
    is not writeable, since it may be shared.

    Arguments
    ---------
    y : 2darray
        Raw data where each row is a channel, it is not changed
    fs : float
        Sampling rate (Hz)
    steps : list[Step]

    Returns
    -------
    y : 2darray
        Processed data
    fs : float
        Sampling rate after the steps
    """
    # With their numbers in the list, for the messages
    numbered = [(i + 1, step) for i, step in enumerate(steps) if step.enabled]
    steps = [step for _, step in numbered]
    key = (id(y), y.shape, fs, json.dumps([s.to_dict() for s in steps]))
    # Also called by the identifications, which run in other threads
    with _LOCK:
        if key in _CACHE and _CACHE[key][0] is y:
            _CACHE.move_to_end(key)
            return _CACHE[key][1:]
        out, out_fs = y, fs
        for number, step in numbered:
            try:
                out, out_fs = step.apply(out, out_fs)
            except Exception as error:
                raise ValueError("Step {0} ({1}): {2}".format(
                    number, step.describe(), error)) from error
        if out is not y:
            out = np.ascontiguousarray(out)
            out.flags.writeable = False
        # The raw data is kept alive by the cache, its id is not reused
        _CACHE[key] = (y, out, out_fs)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return out, out_fs
