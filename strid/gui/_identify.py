# -*- coding: utf-8 -*-
"""Identifications: a method, its parameters, the poles and the picked modes

The calculations are done by the identification methods of strid. This module
does not depend on Qt.
"""
from collections import OrderedDict
import hashlib
import json
import time
import numpy as np
import strid
from ..stabdiag import (
    TOLERANCES, filter_modes, find_cluster_mode, find_mode_clusters,
    find_similar_modes, find_stability_levels)
from ._preprocess import Parameter

__all__ = ["Cancelled", "Identification", "METHODS", "PickedMode", "Result"]


class Cancelled(Exception):
    """Raised in an identification when the user cancels it"""


class Method(object):
    """An identification method

    Arguments
    ---------
    name : str
        Used in the project file and in `Project.add_identification`
    title : str
        Shown to the user
    parameters : list[Parameter]
    uses_input : bool
        True if the method needs measured inputs (loads)
    doc : str
        Explanation for the user
    """
    def __init__(self, name, title, parameters, uses_input, doc):
        self.name, self.title, self.parameters = name, title, parameters
        self.uses_input, self.doc = uses_input, doc

    @property
    def defaults(self):
        return OrderedDict((p.name, p.default) for p in self.parameters)


_BLOCK_ROWS = Parameter(
    "block_rows", 20, "Block rows",
    "Number of block rows in the Hankel matrix. The correlations cover "
    "about 2*block_rows/fs seconds, which should be a few periods of the "
    "lowest mode. The highest model order is block_rows times the number "
    "of references.")
_SGN = Parameter(
    "sgn_exp_basis", 1., "Sign of the basis exponent",
    "The basis function is z^1 or z^-1. Together with the constraint, it "
    "decides if the mathematical poles get negative damping, which gives a "
    "clearer stabilization diagram.", choices=[1., -1.])
_CONSTRAIN = Parameter(
    "constrain_N0", True, "Constrain the lowest coefficient",
    "Constrain the denominator matrix of order zero to the unit matrix, "
    "otherwise that of the highest order.")

METHODS = OrderedDict((method.name, method) for method in [
    Method("ssi-cov", "Covariance driven SSI", [_BLOCK_ROWS], False,
           "Stochastic subspace identification from the correlations "
           "between the outputs and the references. Only the response is "
           "used (strid.CovarianceDrivenStochasticSID)."),
    Method("ssi-data", "Data driven SSI", [_BLOCK_ROWS], False,
           "Stochastic subspace identification by projection of the data. "
           "Only the response is used (strid.DataDrivenStochasticSID)."),
    Method("csi", "Combined deterministic-stochastic SSI", [_BLOCK_ROWS],
           True,
           "Subspace identification from measured inputs and outputs, "
           "where a part of the load may be unknown "
           "(strid.CombinedDeterministicStochasticSID)."),
    Method("plscf-frf", "pLSCF from FRF", [
        Parameter("nperseg", 4096, "Segment length",
                  "Number of samples in each segment of the FRF estimate "
                  "(Welch's method). Longer segments give a finer frequency "
                  "resolution, which lightly damped modes need, but fewer "
                  "averages."),
        Parameter("estimator", "H1", "Estimator",
                  "H1 assumes noise on the outputs, H2 noise on the inputs. "
                  "H2 needs as many inputs as outputs.",
                  choices=["H1", "H2"]),
        _SGN, _CONSTRAIN], True,
           "Poly-reference least squares complex frequency estimator, from "
           "the frequency response functions between the measured inputs "
           "and outputs (strid.PolyReferenceLSCF)."),
    Method("plscf-psd", "pLSCF from PSD", [
        Parameter("nfft", 2048, "FFT length",
                  "Number of frequency lines of the positive lag power "
                  "spectral density, twice the number of samples in each "
                  "segment."),
        Parameter("window", "rectangular", "Window",
                  "Window which removes the negative lags. The exponential "
                  "window adds damping to the estimate.",
                  choices=["rectangular", "exponential"]),
        _SGN, _CONSTRAIN], False,
           "Poly-reference least squares complex frequency estimator, from "
           "the positive lag power spectral densities of the response "
           "(strid.PolyReferenceLSCF.from_psd). Only the response is used."),
])


def find_mean_phase(shape):
    """Mean phase of a mode shape when its largest component is real

    The scale of an identified mode shape is an arbitrary complex number,
    and so is its mean phase. Here the shape is turned such that the
    largest component is real, as it is shown with the default scaling, and
    the angle is given between -pi/2 and pi/2: zero for a real mode shape.

    Arguments
    ---------
    shape : 1darray

    Returns
    -------
    float
        The mean phase (rad), nan for a shape of zeros
    """
    shape = np.asarray(shape, complex)
    largest = shape[np.argmax(np.abs(shape))] if shape.size else 0.
    if not np.isfinite(largest) or largest == 0:
        return np.nan
    angle = strid.mean_phase(shape*np.conj(largest)/abs(largest))
    angle = (angle + np.pi/2) % np.pi - np.pi/2
    # The two ends of the range are the same line
    return -angle if np.isclose(angle, -np.pi/2) else angle


def make_estimator(method, y, fs, u=None, references=None, **parameters):
    """The estimator of strid for a method, and a function for one order

    Arguments
    ---------
    method : str
        One of the names in `METHODS`
    y : 2darray
        Outputs, each row is a channel
    fs : float
        Sampling rate (Hz)
    u : Optional[2darray]
        Inputs, for the methods which use them
    references : Optional[list[int]]
        Indices of the reference outputs, all outputs by default
    parameters
        See `METHODS[method].parameters`

    Returns
    -------
    estimator
        E.g. a strid.CovarianceDrivenStochasticSID
    find_modes : function
        Called with the model order and the highest order, and returns a
        list of strid.Mode
    """
    p = OrderedDict(METHODS[method].defaults, **parameters)
    if METHODS[method].uses_input and (u is None or len(u) == 0):
        raise ValueError(
            "{0} needs measured inputs, set the kind of the load channels "
            'to "input"'.format(METHODS[method].title))
    if len(y) == 0:
        raise ValueError("There are no output channels which are switched on")
    if method in ("ssi-cov", "ssi-data", "csi"):
        if method == "csi":
            estimator = strid.CombinedDeterministicStochasticSID(
                u, y, fs, ix_references=references)
        else:
            cls = {"ssi-cov": strid.CovarianceDrivenStochasticSID,
                   "ssi-data": strid.DataDrivenStochasticSID}[method]
            estimator = cls(y, fs, ix_references=references)
        block_rows = int(p["block_rows"])

        def find_modes(order, max_order):
            A, C = estimator.perform(order, block_rows)[:2]
            return strid.Mode.find_modes_from_ss(A, C, fs)
        return estimator, find_modes
    kwargs = dict(sgn_exp_basis=p["sgn_exp_basis"],
                  constrain_N0=p["constrain_N0"])
    key = "nperseg" if method == "plscf-frf" else "nfft"
    if p[key] != int(p[key]) or p[key] < 8:
        raise ValueError("The segments must have a whole number of samples, 8 "
                         "or more")
    if method == "plscf-frf":
        size = min(int(p["nperseg"]), y.shape[1])
        count = (y.shape[1] - size//2)//(size - size//2)
        if count < len(u):  # The matrix of the inputs is singular
            raise ValueError(
                "There must be at least one segment for each of the {0} "
                "inputs, but the recording has {1} samples and the segments "
                "{2}. Use shorter segments.".format(
                    len(u), y.shape[1], size))
        if p["estimator"].upper() == "H2" and len(u) != len(y):
            raise ValueError(
                "The estimator H2 needs as many inputs as outputs, there are "
                "{0} inputs and {1} outputs. Use H1.".format(len(u), len(y)))
        try:
            H = strid.find_frf_matrix(u, y, estimator=p["estimator"], fs=fs,
                                      nperseg=int(p["nperseg"]))
        except np.linalg.LinAlgError:
            raise ValueError(
                "The FRF can not be found from these inputs: one of them is "
                "constant, or some of them are equal") from None
        estimator = strid.PolyReferenceLSCF(H, fs, **kwargs)
    else:
        x = y if references is None else y[references]
        S = strid.find_positive_psd_matrix(
            x, y, nfft=int(p["nfft"]), window=p["window"])
        estimator = strid.PolyReferenceLSCF.from_psd(S, fs, **kwargs)

    def find_modes(order, max_order):
        N, D = estimator.perform(order, max_order)
        # Poles at zero give harmless warnings about division by zero
        with np.errstate(divide="ignore", invalid="ignore"):
            return strid.Mode.find_modes_from_rmfd(N, D, fs)
    return estimator, find_modes


def _find_equal(x, names):
    """Names of the first two channels which are equal except for a factor"""
    x = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1)
    x = x/np.where(norms > 0., norms, 1.)[:, None]
    for i, j in zip(*np.nonzero(np.triu(np.abs(x @ x.T) > 1. - 1e-10, 1))):
        return names[i], names[j]
    return None


def _check_channels(method, raw, data, names, references, inputs):
    """Raise ValueError if the method can not use a constant channel

    Arguments
    ---------
    method : str
    raw, data : 2darray
        The channels before and after the preprocessing. What is left of a
        constant after a detrend is not exactly zero.
    names : list[str]
    references, inputs : list[int]
        Rows of the reference outputs and the inputs
    """
    constant = {i for i in range(len(data))
                if np.ptp(raw[i]) == 0. or np.ptp(data[i]) == 0.}
    if constant.issuperset(references):
        raise ValueError("There is nothing to identify: {0} constant".format(
            "the reference channel is" if len(references) == 1
            else "all of the reference channels are"))
    if method in ("ssi-cov", "ssi-data"):  # They find a mode shape of zero
        return
    wrong = sorted(constant.intersection(
        list(inputs) + ([] if method == "plscf-frf" else list(references))))
    if wrong:
        raise ValueError(
            "{0} can not use a constant channel: {1}. Switch it off{2}."
            .format(METHODS[method].title,
                    ", ".join(names[i] for i in wrong[:5]),
                    "" if wrong[0] in inputs
                    else ", or choose references without it"))


def _explain_failure(error, data, names):
    """What the user can do when a matrix is singular"""
    equal = _find_equal(data, names)
    if equal is not None:
        return ("The calculation failed since the channels {0} and {1} are "
                "equal, or one is a multiple of the other. Switch off one of "
                "them.".format(*equal))
    return ("The calculation failed ({0}). This can happen when a channel is "
            "constant or is given by the others, e.g. their sum, when the "
            "recording is short or when the model order is high.".format(
                str(error).rstrip(".")))


def _lock(array):
    array = np.ascontiguousarray(array)
    array.flags.writeable = False
    return array


class Result(object):
    """The poles of an identification, for all model orders

    Attributes
    ----------
    orders : 1darray[int]
        Model order of each pole
    eigenvalues : 1darray[complex]
        Continuous time eigenvalue of each pole
    eigenvectors : 2darray[complex]
        Mode shape of each pole, one row for each pole
    channels : list[str]
        Name of the channel of each element of the mode shapes
    fs : float
        Sampling rate of the data which was used
    signature : str
        Identifies the data and settings which were used
    elapsed : float
        Time used in seconds
    modes : dict
        The modes (list of strid.Mode) by model order, as from a script.
    """
    def __init__(self, orders, eigenvalues, eigenvectors, channels, fs,
                 signature="", elapsed=0., version=None):
        self.orders = _lock(np.asarray(orders, dtype=int))
        self.eigenvalues = _lock(np.asarray(eigenvalues, dtype=complex))
        self.eigenvectors = _lock(np.asarray(eigenvectors, dtype=complex))
        self.channels, self.fs = list(channels), float(fs)
        self.signature, self.elapsed = signature, float(elapsed)
        self.version = strid.__version__ if version is None else version
        self._modes = None

    @classmethod
    def from_modes(cls, modes, channels, fs, **kwargs):
        """Make the result from a dictionary of modes by model order"""
        orders = [order for order, ms in modes.items() for _ in ms]
        n = len(channels)
        return cls(
            orders, [m.eigenvalue for ms in modes.values() for m in ms],
            np.array([m.eigenvector for ms in modes.values() for m in ms],
                     dtype=complex).reshape(len(orders), n),
            channels, fs, **kwargs)

    @property
    def modes(self):
        if self._modes is None:
            modes = OrderedDict()
            for order, eigenvalue, eigenvector in zip(
                    self.orders.tolist(), self.eigenvalues,
                    self.eigenvectors):
                modes.setdefault(order, []).append(
                    strid.Mode(eigenvalue, eigenvector))
            self._modes = modes
        return self._modes

    def to_dict(self, arrays, prefix):
        names = {}
        for name in ("orders", "eigenvalues", "eigenvectors"):
            names[name] = prefix + name
            arrays[names[name]] = getattr(self, name)
        return dict(names, channels=self.channels, fs=self.fs,
                    signature=self.signature, elapsed=self.elapsed,
                    version=self.version)

    @classmethod
    def from_dict(cls, values, arrays):
        return cls(*(arrays[values[name]] for name in (
            "orders", "eigenvalues", "eigenvectors")), values["channels"],
            values["fs"], values["signature"], values["elapsed"],
            values.get("version"))


class PickedMode(object):
    """A mode which is picked from the stabilization diagram

    Arguments
    ---------
    name : str
    order : int
        Model order which the mode was picked from
    eigenvalue : complex
        Continuous time eigenvalue
    eigenvector : 1darray[complex]
        Mode shape, with one value for each output channel

    Attributes
    ----------
    mode : strid.Mode
        Gives the frequency `f`, damping `xi`, mode shape `v`, `mpc` etc.
    """
    def __init__(self, name, order, eigenvalue, eigenvector):
        self.name, self.order = str(name), int(order)
        self.mode = strid.Mode(
            complex(eigenvalue), _lock(np.array(eigenvector, dtype=complex)))

    def __repr__(self):
        return "PickedMode({0!r}, f={1:.4g} Hz, xi={2:.3%})".format(
            self.name, self.mode.f, self.mode.xi)

    def __getattr__(self, name):
        # The properties of the mode, e.g. `f`, `xi` and `v`
        if name.startswith("_") or name == "mode":
            raise AttributeError(name)
        return getattr(self.mode, name)

    def to_dict(self):
        value, vector = self.mode.eigenvalue, self.mode.eigenvector
        return dict(name=self.name, order=self.order,
                    eigenvalue=[value.real, value.imag],
                    eigenvector=[[x.real, x.imag] for x in vector.tolist()])

    @classmethod
    def from_dict(cls, values):
        return cls(values["name"], values["order"],
                   complex(*values["eigenvalue"]),
                   [complex(*x) for x in values["eigenvector"]])


class Identification(object):
    """An identification of one recording with one method

    Arguments
    ---------
    name : str
        Name of the identification in the project
    recording : str
        Name of the recording
    method : str
        One of the names in `METHODS`: "ssi-cov", "ssi-data", "csi",
        "plscf-frf" or "plscf-psd".
    orders : iterable[int]
        The model orders, e.g. range(2, 41)
    references : Optional[list[str]]
        Names of the reference channels. By default the channels which are
        marked as references in the recording, or all outputs.
    parameters
        Parameters of the method, see `METHODS[method].parameters`.

    Attributes
    ----------
    result : Result or None
        The poles, None until the identification has been run
    picked : list[PickedMode]
        The modes which are picked, sorted by frequency
    tolerances : dict
        Tolerances "f", "xi" and "mac" of the stability criteria, see
        `strid.stabdiag.find_stability_levels`.
    """
    def __init__(self, name, recording, method="ssi-cov",
                 orders=range(2, 41), references=None, **parameters):
        if method not in METHODS:
            raise ValueError("Unknown method {0!r}, use one of: {1}".format(
                method, ", ".join(METHODS)))
        defaults = METHODS[method].defaults
        unknown = set(parameters) - set(defaults)
        if unknown:
            raise ValueError(
                "The method {0!r} has no parameter {1!r}, it has: {2}".format(
                    method, sorted(unknown)[0], ", ".join(defaults)))
        orders = list(orders)
        try:
            if any(int(order) != order for order in orders):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "The model orders must be whole numbers") from None
        orders = sorted(set(int(order) for order in orders))
        if not orders or orders[0] < 1:
            raise ValueError("Give one or more model orders, from 1 and up")
        self.name, self.recording, self.method = str(name), recording, method
        self.orders = orders
        self.references = None if references is None else list(references)
        self.parameters = OrderedDict(defaults, **parameters)
        self.result = None
        self.picked = []
        self.tolerances = dict(TOLERANCES)
        self._levels = None  # Stability of the poles, and what it is for

    def __repr__(self):
        return "Identification({0!r}, {1!r}, method={2!r})".format(
            self.name, self.recording, self.method)

    @property
    def title(self):
        return METHODS[self.method].title

    def describe_orders(self):
        """Short text with the model orders, e.g. "2 to 40, step 2" """
        orders = self.orders
        steps = set(np.diff(orders).tolist())
        if len(orders) == 1:
            return str(orders[0])
        if len(steps) == 1:
            step = steps.pop()
            return "{0} to {1}{2}".format(
                orders[0], orders[-1],
                "" if step == 1 else ", step {0}".format(step))
        return ", ".join(map(str, orders))

    def format_orders(self):
        """Python code for the model orders"""
        orders = self.orders
        steps = set(np.diff(orders).tolist())
        if len(orders) > 1 and len(steps) == 1:
            step = steps.pop()
            return "range({0}, {1}{2})".format(
                orders[0], orders[-1]+1,
                "" if step == 1 else ", {0}".format(step))
        return repr(orders)

    # Running

    def find_signature(self, recording):
        """Text which changes when the data or the settings change"""
        content = [
            recording.checksum, recording.fs,
            [s.to_dict() for s in recording.steps if s.enabled],
            [(c.name, c.kind, c.enabled, c.reference)
             for c in recording.channels],
            self.method, self.orders, self.references,
            list(self.parameters.items())]
        return hashlib.sha1(json.dumps(content).encode()).hexdigest()[:16]

    def is_outdated(self, recording):
        """True if the data or settings were changed after the run"""
        return self.result is not None and (
            self.result.signature != self.find_signature(recording))

    def compute(self, recording, on_progress=None, is_cancelled=None):
        """Identify the modes for all model orders

        The identification itself is not changed, such that this can be
        called from another thread. Assign the returned value to `result`.

        Arguments
        ---------
        recording : Recording
        on_progress : Optional[function]
            Called with the completed fraction after each model order, and
            during the preparation for them if the recording is long
        is_cancelled : Optional[function]
            Called at the same times, the identification stops with the
            exception `Cancelled` if it returns True.

        Returns
        -------
        Result
        """
        start = time.perf_counter()
        signature = self.find_signature(recording)
        outputs = recording.find_indices("output")
        data, fs = recording.process()
        y, u = data[outputs], data[recording.find_indices("input")]
        if not np.isfinite(y).all() or not np.isfinite(u).all():
            raise ValueError(
                "The data has missing values, cut the recording or switch "
                "off the channels")
        references = recording.find_references(self.references)
        if "block_rows" in self.parameters:
            rows = self.parameters["block_rows"]
            if rows != int(rows) or rows < 1:
                raise ValueError(
                    "The number of block rows must be a whole number, 1 or "
                    "larger")
            if 2*rows >= y.shape[1]:
                raise ValueError(
                    "{0} block rows need more than {1} samples, the "
                    "recording has {2} after the preprocessing".format(
                        int(rows), 2*int(rows), y.shape[1]))
            self._check_length(int(rows), y, u, references)
        num_references = len(outputs) if references is None else len(
            references)
        inputs = recording.find_indices("input")
        used = list(outputs) + (
            list(inputs) if METHODS[self.method].uses_input else [])
        names = [recording.channels[i].name for i in used]
        if len(outputs):
            _check_channels(
                self.method, recording.data[used], data[used], names,
                range(len(outputs)) if references is None else references,
                range(len(outputs), len(used)))
        if "block_rows" in self.parameters:
            limit = int(self.parameters["block_rows"])*num_references
            if self.orders[-1] > limit:
                raise ValueError(
                    "The highest model order is {0}, but it can not be "
                    "higher than the number of block rows times the number "
                    "of references, {1}. Use at least {2} block rows, or "
                    "lower orders.".format(
                        self.orders[-1], limit,
                        -(-self.orders[-1]//num_references)))
        modes = OrderedDict()
        start_orders = 0.  # The completed fraction before the first order

        def on_part(fraction):
            # The matrix of a long recording takes most of the time
            nonlocal start_orders
            if is_cancelled is not None and is_cancelled():
                raise Cancelled("The identification was cancelled")
            if fraction < 1:
                start_orders = .8
                if on_progress is not None:
                    on_progress(.8*fraction)
        try:
            estimator, find_modes = make_estimator(
                self.method, y, fs, u, references, **self.parameters)
            estimator._on_part = on_part
            for number, order in enumerate(self.orders):
                if is_cancelled is not None and is_cancelled():
                    raise Cancelled("The identification was cancelled")
                modes[order] = find_modes(order, self.orders[-1])
                if on_progress is not None:
                    on_progress(start_orders + (1 - start_orders)*(
                        number + 1)/len(self.orders))
        except np.linalg.LinAlgError as error:
            raise ValueError(
                _explain_failure(error, data[used], names)) from error
        return Result.from_modes(
            modes, [recording.channels[i].name for i in outputs], fs,
            signature=signature, elapsed=time.perf_counter() - start)

    def _check_length(self, rows, y, u, references):
        """Raise ValueError if there are too few samples for the block rows"""
        if self.method == "ssi-cov":
            return
        r = len(y) if references is None else len(references)
        # The block Hankel matrix needs as many columns as rows which are used
        needed = r*rows + 2*rows - 1 + (
            2*rows*len(u) if self.method == "csi" else len(y))
        if y.shape[1] < needed:
            raise ValueError(
                "{0} block rows need at least {1} samples with these "
                "channels, the recording has {2} after the preprocessing. "
                "Use fewer block rows or fewer references.".format(
                    rows, needed, y.shape[1]))

    # The stabilization diagram and the picked modes

    def find_poles(self):
        """The poles of the stabilization diagram, and their stability

        The poles with negative damping or negative frequency are left out,
        see `strid.stabdiag.filter_modes`.

        Returns
        -------
        modes : dict
            The modes (list of strid.Mode) by model order
        levels : dict
            Number of stability criteria each mode satisfies, by model
            order, see `strid.stabdiag.find_stability_levels`.
        """
        if self.result is None:
            return {}, {}
        key = (id(self.result), tuple(sorted(self.tolerances.items())))
        if self._levels is None or self._levels[0] != key:
            modes = filter_modes(self.result.modes)
            tol = self.tolerances
            with np.errstate(divide="ignore", invalid="ignore"):
                levels = find_stability_levels(
                    modes, tol_f=tol["f"], tol_xi=tol["xi"],
                    tol_mac=tol["mac"])
            self._levels = key, modes, levels
        return self._levels[1:]

    def find_variation(self, mode):
        """How much a mode varies between the model orders

        Arguments
        ---------
        mode : strid.Mode

        Returns
        -------
        list[strid.Mode]
            The stable pole of the same mode in each model order which has
            one, see `strid.find_similar_modes`.
        """
        modes, levels = self.find_poles()
        stable = {order: [x for x, level in zip(modes[order], levels[order])
                          if level == 3] for order in modes}
        return [x for _, x in find_similar_modes(stable, mode)]

    def find_pole(self, order, f):
        """The mode of a model order with the frequency closest to `f`"""
        modes, _ = self.find_poles()
        if not modes:
            raise ValueError("Run the identification {0!r} first".format(
                self.name))
        if order not in modes or not modes[order]:
            raise ValueError("There are no poles of order {0} in {1!r}".format(
                order, self.name))
        if not np.isfinite(f):
            raise ValueError("The frequency must be a number, not {0!r}"
                             .format(f))
        return min(modes[order], key=lambda mode: abs(mode.f - f))

    def find_picked(self, mode):
        """The picked mode which is the same pole as a mode, or None"""
        for picked in self.picked:
            if picked.mode.eigenvalue == mode.eigenvalue and np.array_equal(
                    picked.mode.eigenvector, mode.eigenvector):
                return picked
        return None

    def _find_free_name(self):
        names = {picked.name for picked in self.picked}
        number = 1
        while "Mode {0}".format(number) in names:
            number += 1
        return "Mode {0}".format(number)

    def pick(self, order, f, name=None):
        """Pick the pole of a model order which is closest to a frequency

        Arguments
        ---------
        order : int
            Model order
        f : float
            Frequency (Hz), the closest pole of the order is picked
        name : Optional[str]
            Name of the mode, by default "Mode 1", "Mode 2", ...

        Returns
        -------
        PickedMode
        """
        mode = self.find_pole(order, f)
        picked = self.find_picked(mode)
        if picked is None:
            if name is not None and name in [x.name for x in self.picked]:
                raise ValueError("There is another mode named {0!r}".format(
                    name))
            picked = PickedMode(name or self._find_free_name(), order,
                                mode.eigenvalue, mode.eigenvector)
            self.picked.append(picked)
            self.picked.sort(key=lambda x: x.mode.f)
        return picked

    def suggest_modes(self, tol_f=.01, min_mac=.9, min_share=1/3,
                      max_xi=None):
        """Suggest the physical modes, from clusters of stable poles

        The stable poles (with the stability criteria of the
        identification) which have similar frequencies and mode shapes are
        grouped by `strid.find_mode_clusters`. The clusters where a pole
        is picked already, or a pole with the same frequency and mode
        shape, are left out.

        Arguments
        ---------
        tol_f : float
            Largest relative difference of the frequencies of two poles
            of a cluster
        min_mac : float
            Smallest MAC between two poles of a cluster
        min_share : float
            A cluster has poles in at least this share of the model orders
        max_xi : Optional[float]
            Poles with a higher damping ratio are left out

        Returns
        -------
        list[tuple]
            The model order and the strid.Mode of the pole which
            represents each cluster, and the number of poles in it
        """
        if self.result is None:
            raise ValueError("Run the identification {0!r} first".format(
                self.name))
        tol = self.tolerances
        with np.errstate(divide="ignore", invalid="ignore"):
            clusters = find_mode_clusters(
                self.result.modes, tol_f, min_mac, min_share, max_xi,
                stable_f=tol["f"], stable_xi=tol["xi"],
                stable_mac=tol["mac"])
        suggestions = []
        for cluster in clusters:
            order, mode = find_cluster_mode(cluster)
            f = [x.f for _, x in cluster]
            low, high = min(f)*(1 - tol_f), max(f)*(1 + tol_f)
            # A picked mode may be a pole which is not in the cluster
            if not any(
                    low <= picked.f <= high
                    and len(picked.eigenvector) == len(mode.v)
                    and strid.modal_assurance_criterion(
                        picked.eigenvector, mode.v) >= min_mac
                    for picked in self.picked):
                suggestions.append((order, mode, len(cluster)))
        return suggestions

    def find_mode(self, name):
        """The picked mode with a name"""
        for picked in self.picked:
            if picked.name == name:
                return picked
        raise ValueError("There is no picked mode named {0!r} in "
                         "{1!r}".format(name, self.name))

    def unpick(self, name):
        """Remove a picked mode, by its name"""
        self.picked.remove(self.find_mode(name))

    # The project file

    def to_dict(self, arrays, prefix):
        return dict(
            name=self.name, recording=self.recording, method=self.method,
            orders=self.orders, references=self.references,
            parameters=dict(self.parameters), tolerances=self.tolerances,
            picked=[picked.to_dict() for picked in self.picked],
            result=None if self.result is None else self.result.to_dict(
                arrays, prefix))

    @classmethod
    def from_dict(cls, values, arrays):
        out = cls(values["name"], values["recording"], values["method"],
                  values["orders"], values["references"],
                  **values["parameters"])
        out.tolerances = dict(TOLERANCES, **values.get("tolerances", {}))
        out.picked = [PickedMode.from_dict(x) for x in values["picked"]]
        if values["result"] is not None:
            out.result = Result.from_dict(values["result"], arrays)
        return out
