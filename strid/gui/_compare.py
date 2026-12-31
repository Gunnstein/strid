# -*- coding: utf-8 -*-
"""Comparison of the identified modes with modes from another source"""
from collections import OrderedDict
import numpy as np
import strid
from ._identify import PickedMode

__all__ = ["Comparison", "Decay", "Reference", "Tracking", "compare"]


class Reference(object):
    """Modes from another source, e.g. a finite element model

    Arguments
    ---------
    name : str
    modes : list[strid.Mode]
    channels : list[str]
        Name of each component of the mode shapes
    names : Optional[list[str]]
        Name of each mode, by default "Mode 1", "Mode 2", ...
    source : Optional[str]
        The file which the modes were read from
    parts : Optional[list[str]]
        Names of the identifications, if the modes are merged from them

    Attributes
    ----------
    mapping : dict
        By the name of a channel of the reference: the name of the channel
        of the project it is compared with ("channel", None if it is not
        used), and the "sign" and "scale" which its components are
        multiplied by. The channels with the same names are compared by
        default.
    """
    def __init__(self, name, modes, channels, names=None, source=None,
                 parts=None):
        self.name, self.modes = str(name), list(modes)
        self.channels = [str(x) for x in channels]
        if names is None:
            names = ["Mode {0}".format(i+1) for i in range(len(self.modes))]
        self.names = [str(x) for x in names]
        self.source = source
        self.parts = None if parts is None else [str(x) for x in parts]
        if len(self.names) != len(self.modes):
            raise ValueError("Give one name for each mode")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("The names of the channels must be different")
        for mode in self.modes:
            if len(mode.eigenvector) != len(self.channels):
                raise ValueError(
                    "The mode shapes must have one component for each of "
                    "the {0} channels".format(len(self.channels)))
        self.mapping = OrderedDict(
            (x, {"channel": x, "sign": 1, "scale": 1.})
            for x in self.channels)

    def __repr__(self):
        return "Reference({0!r}, {1} modes, {2} channels)".format(
            self.name, len(self.modes), len(self.channels))

    def set_channel(self, channel, target=None, sign=None, scale=None):
        """Change how a channel is compared, see `mapping`

        Arguments
        ---------
        channel : str
            Name of the channel of the reference
        target : Optional[str]
            Name of the channel of the project, "" to leave it out of the
            comparison
        sign : Optional[int]
            1 or -1, for a sensor which points the other way
        scale : Optional[float]
            E.g. to convert between units
        """
        if channel not in self.mapping:
            raise ValueError("The reference {0} has no channel named "
                             "{1!r}".format(self.name, channel))
        # All are checked before anything is changed
        if sign is not None and sign not in (1, -1):
            raise ValueError("The sign is 1 or -1")
        if scale is not None and not 0 < scale < float("inf"):
            raise ValueError("The scale must be positive")
        item = self.mapping[channel]
        if target is not None:
            item["channel"] = str(target) or None
        if sign is not None:
            item["sign"] = int(sign)
        if scale is not None:
            item["scale"] = float(scale)

    def find_picked(self):
        """The modes in the same form as the picked modes, to show them

        Returns
        -------
        picked : list[PickedMode]
            With the sign and scale of the channels applied
        channels : list[str]
            The names in the project of the channels which are used
        """
        used = [(i, item) for i, item in enumerate(self.mapping.values())
                if item["channel"]]
        rows = [i for i, _ in used]
        factors = np.array([item["sign"]*item["scale"] for _, item in used])
        return ([PickedMode(name, 0, mode.eigenvalue,
                            np.asarray(mode.eigenvector)[rows]*factors)
                 for name, mode in zip(self.names, self.modes)],
                [item["channel"] for _, item in used])

    def to_dict(self):
        return dict(
            name=self.name, channels=self.channels, names=self.names,
            source=self.source, parts=self.parts, mapping=self.mapping,
            # The eigenvalue too, which is read back to exactly the same
            modes=[{"frequency": float(mode.f), "damping": float(mode.xi) + 0.,
                    "eigenvalue": [float(np.real(mode.eigenvalue)),
                                   float(np.imag(mode.eigenvalue))],
                    "shape": [[float(np.real(x)), float(np.imag(x))]
                              for x in mode.eigenvector]}
                   for mode in self.modes])

    @classmethod
    def from_dict(cls, values):
        modes = []
        for item in values["modes"]:
            w, xi = 2*np.pi*item["frequency"], item["damping"]
            shape = np.array([complex(*x) for x in item["shape"]])
            modes.append(strid.Mode(
                complex(*item["eigenvalue"]) if "eigenvalue" in item
                else complex(-xi*w, w*np.sqrt(1 - xi**2)),
                shape.real if np.all(shape.imag == 0) else shape))
        reference = cls(values["name"], modes, values["channels"],
                        values["names"], values.get("source"),
                        values.get("parts"))
        for channel, item in values.get("mapping", {}).items():
            reference.mapping[channel] = dict(item)
        return reference


class Comparison(object):
    """Result of `compare`

    Attributes
    ----------
    names, reference_names : list[str]
        Names of the identified modes and of the modes of the reference
    f, xi, reference_f, reference_xi : 1darray
        Natural frequencies (Hz) and damping ratios
    channels : list[tuple[str, str]]
        The channels which are compared: the name in the project and the
        name in the reference
    shapes, reference_shapes : 2darray
        Mode shapes at the compared channels, each row is a mode. The sign
        and scale of the channels are applied to the reference.
    mac : 2darray
        MAC between each identified mode (row) and each mode of the
        reference (column)
    pairs : list[tuple[int, int]]
        Index of an identified mode and of the mode of the reference which
        fits it best. Each mode is in one pair at most, the pairs with
        the highest MAC are made first.
    """
    def __init__(self, names, reference_names, f, xi, reference_f,
                 reference_xi, channels, shapes, reference_shapes,
                 min_mac=0.):
        self.names, self.reference_names = names, reference_names
        self.f, self.xi = np.asarray(f), np.asarray(xi)
        self.reference_f = np.asarray(reference_f)
        self.reference_xi = np.asarray(reference_xi)
        self.channels = channels
        self.shapes, self.reference_shapes = shapes, reference_shapes
        if len(names) and len(reference_names):
            with np.errstate(divide="ignore", invalid="ignore"):
                self.mac = np.nan_to_num(
                    strid.find_mac_matrix(shapes, reference_shapes))
        else:
            self.mac = np.zeros((len(names), len(reference_names)))
        self.pairs = []
        remaining = self.mac.copy()
        while remaining.size and remaining.max() > max(min_mac, 0.):
            i, j = np.unravel_index(np.argmax(remaining), remaining.shape)
            self.pairs.append((int(i), int(j)))
            remaining[i, :] = remaining[:, j] = -1.
        self.pairs.sort()

    @property
    def rows(self):
        """The paired modes as a table

        Returns
        -------
        list[tuple]
            Name and frequency (Hz) of the identified mode and of the mode
            of the reference, the difference in frequency (% of the
            reference), the damping ratios (%), their difference
            (percentage points, None if the reference has no damping) and
            the MAC.
        """
        rows = []
        for i, j in self.pairs:
            has_damping = self.reference_xi[j] > 0
            rows.append((
                self.names[i], self.f[i], self.reference_names[j],
                self.reference_f[j],
                100*(self.f[i] - self.reference_f[j])/self.reference_f[j],
                100*self.xi[i],
                100*self.reference_xi[j] if has_damping else None,
                100*(self.xi[i] - self.reference_xi[j])
                if has_damping else None,
                self.mac[i, j]))
        return rows

    def find_scaled_reference(self, i, j):
        """The shape of mode j of the reference, scaled to fit mode i"""
        u, v = self.shapes[i], self.reference_shapes[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = strid.modal_scale_factor(v, u)
        return v*(factor if np.isfinite(factor) else 1.)


HEADERS = ["Mode", "f [Hz]", "Reference", "f ref. [Hz]", "Diff. f [%]",
           "xi [%]", "xi ref. [%]", "Diff. xi [%-points]", "MAC"]


def compare(modes, names, channels, reference, min_mac=0.):
    """Compare identified modes with a reference

    Arguments
    ---------
    modes : list[strid.Mode]
        The identified modes
    names : list[str]
        Their names
    channels : list[str]
        Name of each component of their mode shapes
    reference : Reference
    min_mac : float
        Modes are not paired below this MAC

    Returns
    -------
    Comparison
    """
    pairs = [(item["channel"], name, item["sign"]*item["scale"])
             for name, item in reference.mapping.items()
             if item["channel"] in channels]
    if not pairs:
        raise ValueError(
            "The reference {0} has no channels with the same names as the "
            "identified modes ({1}). Choose which channels belong "
            "together.".format(reference.name, ", ".join(channels[:8])))
    if len(set(x[0] for x in pairs)) != len(pairs):
        raise ValueError("Two channels of the reference {0} are compared "
                         "with the same channel".format(reference.name))
    a = [channels.index(x[0]) for x in pairs]
    b = [reference.channels.index(x[1]) for x in pairs]
    factors = np.array([x[2] for x in pairs])
    shapes = np.array([np.asarray(m.eigenvector)[a] for m in modes]
                      ).reshape(len(modes), len(pairs))
    reference_shapes = np.array(
        [np.asarray(m.eigenvector)[b]*factors for m in reference.modes]
    ).reshape(len(reference.modes), len(pairs))
    return Comparison(
        list(names), list(reference.names), [m.f for m in modes],
        [m.xi for m in modes], [m.f for m in reference.modes],
        [m.xi for m in reference.modes], [x[:2] for x in pairs], shapes,
        reference_shapes, min_mac)


class Tracking(object):
    """The modes with the same names in several identifications

    Used to follow the modes of a structure through many recordings, e.g.
    over time or temperature.

    Attributes
    ----------
    names : list[str]
        Names of the identifications, in the order of the project
    labels : list[str]
        The names of the recordings of the identifications, or the names
        of the identifications if some of them have the same recording
    modes : list[str]
        Names of the modes, sorted by their mean frequency
    f, xi : 2darray
        Natural frequency (Hz) and damping ratio of each mode (row) in
        each identification (column), NaN where it is not picked
    mac : 2darray
        MAC with the same mode of the first identification which has it,
        at the channels they share. NaN where it can not be found.
    """
    def __init__(self, identifications):
        self.names = [item.name for item in identifications]
        recordings = [item.recording for item in identifications]
        self.labels = (recordings if len(set(recordings)) == len(recordings)
                       else list(self.names))
        names = []
        for item in identifications:
            names += [x.name for x in item.picked if x.name not in names]
        shape = len(names), len(identifications)
        f, xi, mac = (np.full(shape, np.nan) for _ in range(3))
        first = {}
        for column, item in enumerate(identifications):
            channels = list(item.result.channels) if item.result else []
            for picked in item.picked:
                row = names.index(picked.name)
                f[row, column], xi[row, column] = picked.f, picked.xi
                if row not in first:
                    first[row] = picked.eigenvector, channels
                u, others = first[row]
                common = [x for x in channels if x in others]
                if common and len(u) == len(others) and len(
                        picked.eigenvector) == len(channels):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        mac[row, column] = strid.modal_assurance_criterion(
                            np.asarray(u)[[others.index(x) for x in common]],
                            np.asarray(picked.eigenvector)[
                                [channels.index(x) for x in common]])
        with np.errstate(invalid="ignore"):
            order = np.argsort(np.nanmean(f, axis=1)) if len(names) else []
        self.modes = [names[i] for i in order]
        self.f, self.xi, self.mac = f[order], xi[order], mac[order]

    @property
    def table(self):
        """Headers and rows: one row for each mode in each identification"""
        rows = []
        for i, mode in enumerate(self.modes):
            for j, name in enumerate(self.names):
                if np.isfinite(self.f[i, j]):
                    rows.append((mode, name, self.f[i, j], 100*self.xi[i, j],
                                 self.mac[i, j]))
        return ["Mode", "Identification", "f [Hz]", "xi [%]", "MAC"], rows

    @property
    def summary(self):
        """Headers and rows: one row for each mode

        Number of identifications where the mode is picked, the mean,
        lowest and highest frequency (Hz), the standard deviation of the
        frequency (%) and the mean damping ratio (%).
        """
        rows = []
        for i, mode in enumerate(self.modes):
            f = self.f[i][np.isfinite(self.f[i])]
            xi = self.xi[i][np.isfinite(self.xi[i])]
            rows.append((mode, len(f), f.mean(), f.min(), f.max(),
                         100*f.std()/f.mean(), 100*xi.mean()))
        return ["Mode", "Count", "Mean f [Hz]", "Lowest f [Hz]",
                "Highest f [Hz]", "Std. f [%]", "Mean xi [%]"], rows


class Decay(object):
    """Frequency and damping ratio of a mode, from a free decay

    Attributes
    ----------
    f : float
        Undamped natural frequency (Hz)
    xi : float
        Damping ratio
    t : 1darray
        Time (s) of the part of the recording which was used
    y, envelope, fit : 1darray
        The signal (after the band-pass filter), its envelope and the
        fitted envelope
    recording, channel : str
    band : Optional[tuple]
    """
    def __init__(self, recording, channel, t, y, fs, band=None):
        self.recording, self.channel, self.band = recording, channel, band
        self.t = np.asarray(t)
        self.f, self.xi, self.envelope, self.fit = strid.find_free_decay(
            y, fs, band)
        y = np.asarray(y, float) - np.mean(y)
        if band is not None:
            import scipy.signal
            sos = scipy.signal.butter(4, band, "bandpass", fs=fs,
                                      output="sos")
            # Mirrored about the start, as in strid.find_free_decay
            y = scipy.signal.sosfiltfilt(
                sos, np.concatenate((y[:0:-1], y)))[y.size-1:]
        self.y = y

    def __repr__(self):
        return "<Decay of {0} in {1}: f = {2:.4f} Hz, xi = {3:.3f} %>".format(
            self.channel, self.recording, self.f, 100*self.xi)

    @property
    def table(self):
        """Headers and rows, to save the curves as CSV"""
        return (["Time [s]", "Signal", "Envelope", "Fitted envelope"],
                list(zip(self.t, self.y, self.envelope, self.fit)))
