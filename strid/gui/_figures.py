# -*- coding: utf-8 -*-
"""The figures of the user interface and the report, drawn by Matplotlib

Each function draws on a `matplotlib.figure.Figure`, which belongs to a
panel in the window or is saved as a picture. This module does not depend on
Qt.
"""
import os
import textwrap
from matplotlib.artist import Artist
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import strid
from . import _spectra

INK, ACCENT, MUTED, GRID = "#111111", "#e4572e", "#bbbbbb", "#e6e6e6"
TEXT = "#555555"
# In fixed order, such that neighbours can be separated by the color blind
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#7a5cd6", "#8c564b")
# Colors of the poles by the number of stability criteria they satisfy
LEVEL_COLORS = ("#c9c9c9", "#7fb2e6", "#f2a600", ACCENT)
LEVEL_LABELS = ("New pole", "Stable frequency",
                "Stable frequency and damping", "Stable")
MAX_POINTS = 4000  # Of each curve of a time series


class Plot(object):
    """What was drawn, for the mouse in the panel

    Attributes
    ----------
    axes : matplotlib.axes.Axes or None
        The axes with the data, which is zoomed by the mouse
    curves : list[tuple]
        Label, x and y of the curves, in the coordinates of `axes`
    describe : function or None
        Called with x and y of the mouse, returns a text and the point it
        belongs to, or None.
    """
    def __init__(self, axes=None):
        self.axes = axes
        self.curves = []
        self.describe = None
        self.table = None  # Headers and rows, to save the data as CSV
        self.home = None  # Limits of the axes when everything is shown


def style_axes(axes):
    for name in ("top", "right"):
        axes.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        axes.spines[name].set_color("#888888")
    axes.tick_params(colors=TEXT, labelsize=8)
    axes.xaxis.label.set(color=INK, fontsize=9)
    axes.yaxis.label.set(color=INK, fontsize=9)
    axes.grid(True, color=GRID, lw=.6)
    axes.set_axisbelow(True)


def shorten(text, room, size=8):
    """Replace the middle of a text by "…" if it is too long

    The start and the end are kept, since the names of channels are often
    only different at the end.

    Arguments
    ---------
    text : str
    room : float
        Space for the text (points)
    size : float
        Size of the font (points)
    """
    count = max(int(room/(.58*size)), 6)
    if len(text) <= count:
        return text
    end = count//2
    return text[:count-1-end].rstrip() + "…" + text[-end:].lstrip()


def shorten_names(names, room, size=8):
    """Shorten names which are too long, such that they stay different

    The words which are the same at the start and the end of all the names
    are left out first. The arguments are those of `shorten`.
    """
    names = list(names)
    if len(names) < 2 or all(shorten(x, room, size) == x for x in names):
        return [shorten(x, room, size) for x in names]

    def count_common(names):
        """Length of the whole words which all names start with"""
        prefix = os.path.commonprefix(names)
        while prefix and prefix[-1].isalnum():
            prefix = prefix[:-1]
        return len(prefix)
    start = count_common(names)
    names = ["…" + x[start:] for x in names] if start > 1 else names
    end = count_common([x[:0:-1] for x in names])
    names = [x[:-end] + "…" for x in names] if end > 1 else names
    return [shorten(x, room, size) for x in names]


def set_title(axes, text, pad=None, width=1.):
    """Title to the left, `pad` lifts it above a legend over the axes

    A long title is shortened to the part `width` of the figure.
    """
    # A bold font is wider, and the labels of the axis are to the left
    room = .8*(axes.figure.get_figwidth()*72*width - 40)
    axes.set_title(shorten(text, room, 10), loc="left", fontsize=10,
                   fontweight="bold", color=INK, pad=pad)


def limit_decades(axes, curves, decades=8):
    """Do not let a logarithmic axis go far below the top of the curves

    A filter takes the spectrum down by many decades, and the peaks would
    become small.
    """
    values = np.concatenate([np.ravel(curve) for curve in curves])
    values = values[np.isfinite(values) & (values > 0)]
    if values.size:
        low, high = values.min(), values.max()
        if low < high/10.**decades:
            axes.set_ylim(high/10.**decades, high*10.**(.04*decades))


def add_legend(axes, most, handles=None, labels=None, **options):
    """A legend above the axes, with as many columns as there is room for

    A legend which is wider than the figure pushes the axes to the side.

    Arguments
    ---------
    axes : matplotlib.axes.Axes
    most : int
        The largest number of columns
    handles, labels : Optional[list]
        By default those of the axes
    options
        Other arguments of `Axes.legend`
    """
    found = axes.get_legend_handles_labels()
    if handles is None:
        handles = found[0]
    if labels is None:
        labels = [handle.get_label() for handle in handles]
    if not handles:
        return None
    # About the width of the widest entry, in points: marker and text
    size = 8
    width = (max(len(label) for label in labels)*.58 + 3.2)*size
    room = .8*axes.figure.get_figwidth()*72
    ncols = int(max(1, min(most, len(labels), room//width)))
    return axes.legend(
        handles, labels, loc="lower right", bbox_to_anchor=(1., 1.),
        ncols=ncols, frameon=False, borderaxespad=0., fontsize=size,
        labelcolor=INK, handlelength=1.2, columnspacing=1., **options)


def draw_message(figure, text):
    """Show a text in the middle of an empty figure"""
    figure.clear()
    # The lines fit in the figure, a letter is about .55 of the size
    width = max(int(.9*figure.get_figwidth()*72/5.5), 20)
    text = "\n".join(textwrap.fill(line, width) for line in
                     str(text).split("\n"))
    figure.text(.5, .5, text, ha="center", va="center", color="#777777",
                fontsize=10)
    return Plot()


def reduce_curve(x, y, limits=None, max_points=MAX_POINTS):
    """The smallest and largest values of a curve in intervals along x

    A long time series is drawn much faster, and looks the same, when each
    pixel only has its extreme values.

    Arguments
    ---------
    x, y : 1darray
    limits : Optional[tuple]
        Only the part of the curve between these values of x is used
    max_points : int
        The curve is returned as it is if it has fewer points than this

    Returns
    -------
    x, y : 1darray
    """
    if limits is not None:
        i, j = np.searchsorted(x, limits)
        i, j = max(i-1, 0), min(j+1, x.size)
        x, y = x[i:j], y[i:j]
    if x.size <= max_points:
        return x, y
    size = int(np.ceil(2*x.size/max_points))
    count = x.size // size
    blocks = y[:count*size].reshape(count, size)
    low, high = blocks.min(axis=1), blocks.max(axis=1)
    out = np.empty(2*count)
    # In the order they occur, such that the curve does not zigzag
    first_low = blocks.argmin(axis=1) < blocks.argmax(axis=1)
    out[0::2] = np.where(first_low, low, high)
    out[1::2] = np.where(first_low, high, low)
    start = x[:count*size:size]
    xs = np.empty(2*count)
    xs[0::2], xs[1::2] = start, start + (x[1]-x[0])*size/2
    return xs, out


def _find_channels(recording, channels):
    """Indices of the channels to draw, those which are on by default"""
    if channels:
        return [recording.find_channel(c) for c in channels]
    return [i for i, c in enumerate(recording.channels) if c.enabled]


def _unit_label(recording, indices, quantity="Value"):
    units = {recording.channels[i].unit for i in indices}
    unit = units.pop() if len(units) == 1 else ""
    return "{0} [{1}]".format(quantity, unit) if unit else quantity


def draw_time_series(figure, recording, channels=None, compare=False,
                     stacked=None, limits=None):
    """Draw the channels of a recording against time

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    recording : Recording
    channels : Optional[list]
        Names or numbers of the channels, by default those which are on
    compare : bool
        Also draw the raw data, behind the processed data
    stacked : Optional[bool]
        Draw each channel on its own line, by default with more than four
        channels.
    limits : Optional[tuple]
        The part of the time which is shown, to draw it in full detail
    """
    figure.clear()
    indices = _find_channels(recording, channels)
    if not indices:
        return draw_message(figure, "No channels are switched on")
    axes = figure.add_subplot()
    style_axes(axes)
    plot = Plot(axes)
    data, fs = recording.process()
    t = np.arange(data.shape[1])/fs
    raw_t = np.arange(recording.data.shape[1])/recording.fs
    # The cut step moves the start of the processed data
    t = t + recording.time_offset
    if stacked is None:
        stacked = len(indices) > 4
    is_processed = bool([s for s in recording.steps if s.enabled])
    compare = compare and is_processed
    with np.errstate(invalid="ignore"):
        scale = np.nanmax(np.abs(data[indices])) if stacked else 1.
        raw_scale = np.nanmax(np.abs(recording.data[indices])) if (
            stacked) else 1.
    scale, raw_scale = scale or 1., raw_scale or 1.
    for row, i in enumerate(indices):
        name = recording.channels[i].name
        color = COLORS[row % len(COLORS)]
        shift = -row if stacked else 0.
        if compare:
            x, y = reduce_curve(raw_t, recording.data[i], limits)
            axes.plot(x, y/(2.2*raw_scale if stacked else 1.) + shift,
                      color=MUTED, lw=.8, zorder=1.5,
                      label="Raw data" if row == 0 else None)
        x, y = reduce_curve(t, data[i], limits)
        factor = 1/(2.2*scale) if stacked else 1.
        axes.plot(x, y*factor + shift, color=color, lw=.8, zorder=2,
                  label=None if stacked else name)
        plot.curves.append((name, x, y*factor + shift, y))
    axes.set_xlabel("Time [s]")
    if stacked:
        room = .25*figure.get_figwidth()*72
        axes.set_yticks(-np.arange(len(indices)), shorten_names(
            [recording.channels[i].name for i in indices], room))
        axes.set_ylim(-len(indices) + .4, .6)
        axes.grid(True, axis="y", color=GRID, lw=.6)
    else:
        axes.set_ylabel(_unit_label(recording, indices))
    has_legend = (not stacked and len(indices) > 1) or compare
    if has_legend:
        add_legend(axes, 8)
    set_title(axes, "{0}, {1}".format(
        recording.name, "after preprocessing" if is_processed
        else "raw data"), pad=20 if has_legend else None)
    first, last = min(raw_t[0], t[0]), max(raw_t[-1], t[-1])
    if not compare:
        first, last = t[0], t[-1]
    axes.set_xlim(*(limits or (first, last)))
    plot.home = (first, last), axes.get_ylim()

    def describe(x, y):
        best = None
        for name, cx, cy, values in plot.curves:
            k = min(int(np.searchsorted(cx, x)), cx.size-1)
            distance = abs(cy[k] - y)
            if best is None or distance < best[0]:
                best = distance, name, cx[k], cy[k], values[k]
        if best is None:
            return None
        _, name, px, py, value = best
        return "{0}\nt = {1:.5g} s\n{2:.5g}".format(name, px, value), (px, py)
    plot.describe = describe
    return plot


def _draw_spectrum(axes, plot, f, values, labels, colors, lw=1., **kwargs):
    for value, label, color in zip(values, labels, colors):
        axes.semilogy(f[1:], value[1:], color=color, lw=lw, label=label,
                      **kwargs)
        if label is not None:
            plot.curves.append((label, f[1:], value[1:]))


def _describe_spectrum(plot):
    def describe(x, y):
        best = None
        for name, cx, cy in plot.curves:
            k = min(int(np.searchsorted(cx, x)), cx.size-1)
            if not cy[k] > 0:
                continue
            distance = abs(np.log10(cy[k]) - np.log10(max(y, 1e-300)))
            if best is None or distance < best[0]:
                best = distance, name, cx[k], cy[k]
        if best is None:
            return None
        _, name, px, py = best
        return "{0}\nf = {1:.5g} Hz\n{2:.4g}".format(name, px, py), (px, py)
    return describe


def draw_psd(figure, recording, channels=None, compare=False, nperseg=2048):
    """Draw the power spectral density of the channels of a recording"""
    figure.clear()
    indices = _find_channels(recording, channels)
    if not indices:
        return draw_message(figure, "No channels are switched on")
    axes = figure.add_subplot()
    style_axes(axes)
    plot = Plot(axes)
    is_processed = bool([s for s in recording.steps if s.enabled])
    if compare and is_processed:
        raw = recording.select(indices, steps=[])
        f, psd = _spectra.find_psd(raw, recording.fs, nperseg)
        _draw_spectrum(
            axes, plot, f, [psd[i, i].real for i in range(len(indices))],
            ["Raw data"] + [None]*len(indices), [MUTED]*len(indices), lw=.8)
    y = recording.select(indices)
    fs = recording.fs_processed
    f, psd = _spectra.find_psd(y, fs, nperseg)
    _draw_spectrum(
        axes, plot, f, [psd[i, i].real for i in range(len(indices))],
        [recording.channels[i].name for i in indices],
        [COLORS[i % len(COLORS)] for i in range(len(indices))])
    axes.set_xlabel("Frequency [Hz]")
    axes.set_ylabel(_unit_label(recording, indices, "PSD").replace(
        "]", "²/Hz]"))
    axes.set_xlim(0., max(fs, recording.fs if compare else 0.)/2)
    if len(indices) <= 12 or compare:
        handles, labels = axes.get_legend_handles_labels()
        if len(indices) > 12:
            handles, labels = handles[:1], labels[:1]
        add_legend(axes, 8, handles, labels)
    set_title(axes, "Power spectral density, {0}".format(recording.name),
              pad=20)
    limit_decades(axes, [curve[2] for curve in plot.curves])
    plot.describe = _describe_spectrum(plot)
    plot.home = axes.get_xlim(), None
    return plot


def draw_singular_values(figure, recording, compare=False, nperseg=2048,
                         count=4):
    """Draw the singular values of the PSD matrix of the outputs"""
    figure.clear()
    indices = recording.find_indices("output")
    if not indices:
        return draw_message(figure, "No output channels are switched on")
    axes = figure.add_subplot()
    style_axes(axes)
    plot = Plot(axes)
    is_processed = bool([s for s in recording.steps if s.enabled])
    if compare and is_processed:
        raw = recording.select(indices, steps=[])
        f, s = _spectra.find_singular_values(raw, recording.fs, nperseg)
        _draw_spectrum(axes, plot, f, s.T[:1], ["Raw data, first"], [MUTED],
                       lw=.8)
    fs = recording.fs_processed
    f, s = _spectra.find_singular_values(recording.y, fs, nperseg)
    count = min(count, s.shape[1])
    ordinals = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
    _draw_spectrum(axes, plot, f, s.T[:count], ordinals[:count],
                   [INK] + list(COLORS[:count-1]))
    axes.set_xlabel("Frequency [Hz]")
    axes.set_ylabel("Singular values of the PSD matrix")
    axes.set_xlim(0., max(fs, recording.fs if compare else 0.)/2)
    add_legend(axes, 8)
    set_title(axes, "Singular values, {0}".format(recording.name), pad=20)
    limit_decades(axes, [curve[2] for curve in plot.curves])
    plot.describe = _describe_spectrum(plot)
    plot.home = axes.get_xlim(), None
    return plot


def draw_spectrogram(figure, recording, channel=None, nperseg=256,
                     compare=False):
    """Draw the spectrogram of one channel, the first by default"""
    figure.clear()
    indices = _find_channels(recording, [channel] if channel is not None
                             else None)
    if not indices:
        return draw_message(figure, "No channels are switched on")
    index = indices[0]
    name = recording.channels[index].name
    sources = [("after preprocessing", recording.process())]
    is_processed = bool([s for s in recording.steps if s.enabled])
    if compare and is_processed:
        sources.insert(0, ("raw data", (recording.data, recording.fs)))
    elif not is_processed:
        sources = [("raw data", sources[0][1])]
    plot = Plot()
    for number, (label, (data, fs)) in enumerate(sources):
        axes = figure.add_subplot(len(sources), 1, number+1)
        style_axes(axes)
        axes.grid(False)
        f, t, values = _spectra.find_spectrogram(data[index], fs, nperseg)
        with np.errstate(divide="ignore"):
            levels = 10*np.log10(values)
        top = levels[np.isfinite(levels)].max() if np.isfinite(
            levels).any() else 0.
        mesh = axes.pcolormesh(t, f, levels, cmap="magma", vmin=top-80,
                               vmax=top, shading="auto", rasterized=True)
        bar = figure.colorbar(mesh, ax=axes, pad=.01, aspect=30)
        bar.set_label("PSD [dB]", fontsize=8, color=TEXT)
        bar.ax.tick_params(colors=TEXT, labelsize=8)
        bar.outline.set_visible(False)
        axes.set_ylabel("Frequency [Hz]")
        set_title(axes, "Spectrogram of {0}, {1}".format(name, label))
        plot.axes = axes
    plot.axes.set_xlabel("Time [s]")
    return plot


class StabilizationPlot(Plot):
    """The stabilization diagram which was drawn

    Attributes
    ----------
    modes : list[strid.Mode]
        The poles which are shown
    orders, levels : 1darray
        Model order and stability level of each pole
    """
    def __init__(self, axes, modes, orders, levels):
        super().__init__(axes)
        self.modes, self.orders, self.levels = modes, orders, levels
        self.frequencies = np.array([mode.f for mode in modes])

    def find_pole(self, x, y, radius=8.):
        """Index of the pole closest to a point in pixels, or None

        Arguments
        ---------
        x, y : float
            Position in pixels, as in the events of Matplotlib
        radius : float
            The largest distance in pixels
        """
        if not self.modes:
            return None
        points = self.axes.transData.transform(
            np.c_[self.frequencies, self.orders])
        distances = np.hypot(*(points - (x, y)).T)
        index = int(np.argmin(distances))
        return index if distances[index] <= radius else None

    def describe_pole(self, index):
        mode = self.modes[index]
        return ("f = {0:.4g} Hz\nξ = {1:.3g} %\nOrder {2}\nMPC = {3:.1f} %\n"
                "{4}".format(mode.f, mode.xi*100, self.orders[index],
                             mode.mpc*100, LEVEL_LABELS[self.levels[index]]))


def draw_stabilization(figure, identification, recording=None,
                       background="Singular values", nperseg=2048,
                       only_stable=False, limits=None):
    """Draw the stabilization diagram of an identification

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    identification : Identification
    recording : Optional[Recording]
        The recording of the identification, for the background
    background : str
        "Singular values" of the PSD matrix, "PSD (trace)", "Picked modes
        and PSD" for the PSD with that of the picked modes, or "None"
    nperseg : int
        Length of the segments of the spectra in the background
    only_stable : bool
        Leave out the poles which are not stable
    limits : Optional[tuple]
        Limits of the frequency axis

    Returns
    -------
    StabilizationPlot
    """
    figure.clear()
    if identification.result is None:
        return draw_message(
            figure, "The identification {0!r} has not been run".format(
                identification.name))
    modes, levels = identification.find_poles()
    axes_back = figure.add_subplot()
    axes = axes_back.twinx()
    style_axes(axes)
    axes.grid(True, axis="x", color=GRID, lw=.6)
    axes.grid(False, axis="y")
    axes_back.yaxis.set_visible(False)
    for name in ("top", "right", "left"):
        axes_back.spines[name].set_visible(False)
    axes_back.tick_params(colors=TEXT, labelsize=8)
    axes.yaxis.tick_left()
    axes.yaxis.set_label_position("left")
    axes.set_ylabel("Model order")
    axes_back.set_xlabel("Frequency [Hz]", color=INK, fontsize=9)
    fs = identification.result.fs
    handles = []
    if recording is not None and background != "None" and len(
            recording.find_indices("output")):
        y, fs_now = recording.y, recording.fs_processed
        colors = ["#888888", MUTED, MUTED]
        if background.startswith("Picked"):
            # What the picked modes explain of the measurement
            # The channels which the recording and the modes both have, if
            # some were switched on or off after the identification
            names = [recording.channels[i].name
                     for i in recording.find_indices("output")]
            known = identification.result.channels
            rows = [i for i, name in enumerate(names) if name in known]
            places = [known.index(names[i]) for i in rows]
            picked = [] if not rows else [
                strid.Mode(x.mode.eigenvalue, x.mode.eigenvector[places])
                for x in identification.picked]
            f, measured, modal, share = _spectra.find_modal_psd(
                y if names == known or not rows else y[rows], fs_now,
                picked, nperseg)
            low = np.abs(measured[1:]).max()*1e-12
            curves = [np.maximum(measured, low)]
            label = "PSD (trace)"
            extra = None
            if picked:
                # The sum of the modes can be negative between them, where
                # it is drawn along the bottom of the figure
                curves.append(np.maximum(modal, max(
                    .5*curves[0][1:].min(), 1e-5*curves[0][1:].max())))
                colors[1] = INK
                extra, = axes_back.plot([], [], color=INK, lw=1.2)
                extra.set_label(
                    "PSD of the picked modes, {0:.0f} % of the "
                    "correlations".format(100*share))
        elif background.startswith("PSD"):
            f, psd = _spectra.find_psd(y, fs_now, nperseg)
            curves = [np.abs(np.trace(psd))]
            label = "PSD (trace)"
        else:
            f, s = _spectra.find_singular_values(y, fs_now, nperseg)
            curves = list(s.T[:3])
            label = "Singular values of the PSD"
        for number, curve in enumerate(curves):
            line, = axes_back.semilogy(
                f[1:], curve[1:], color=colors[number],
                lw=1. if number == 0 else 1.2 if colors[number] == INK
                else .7)
            if number == 0:
                line.set_label(label)
                handles.append(line)
                if background.startswith("Picked") and extra is not None:
                    handles.append(extra)
        limit_decades(axes_back, [curve[1:] for curve in curves], 6)
    flat = [(mode, order, level) for order in sorted(modes)
            for mode, level in zip(modes[order], levels[order])
            if level == 3 or not only_stable]
    plot = StabilizationPlot(
        axes, [x[0] for x in flat], np.array([x[1] for x in flat], dtype=int),
        np.array([x[2] for x in flat], dtype=int))
    plot.table = (
        ["Model order", "Frequency [Hz]", "Damping ratio [%]", "Stability"],
        [(order, mode.f, 100*mode.xi, LEVEL_LABELS[level])
         for mode, order, level in flat])
    for level in range(4):
        mask = plot.levels == level
        line, = axes.plot(
            plot.frequencies[mask], plot.orders[mask], "o", ms=3.2, mew=0.,
            color=LEVEL_COLORS[level], label=LEVEL_LABELS[level],
            zorder=2 + .1*level)
        if not only_stable or level == 3:
            handles.append(line)
    labels = []
    for picked in identification.picked:
        mode = picked.mode
        axes.plot(mode.f, picked.order, "o", ms=9., mfc="none", mec=INK,
                  mew=1.4, zorder=4)
        labels.append(axes.annotate(
            picked.name, (mode.f, picked.order), (0, 8),
            textcoords="offset points", ha="center", fontsize=8, color=INK,
            zorder=5, bbox=dict(boxstyle="round,pad=.15", fc="white",
                                ec="none", alpha=.8)))
    axes.add_artist(_LabelPlacer(labels))
    orders = identification.orders
    axes.set_ylim(min(orders[0]-1, 0), orders[-1] + max(
        2, .06*(orders[-1]-orders[0])))
    axes.set_xlim(*(limits or (0., fs/2)))
    add_legend(axes, 5, handles, handletextpad=.3)
    # The poles are above the spectrum, and get the mouse
    axes.set_zorder(axes_back.get_zorder() + 1)
    axes.patch.set_visible(False)
    plot.home = (0., fs/2), axes.get_ylim()
    return plot


class _LabelPlacer(Artist):
    """Moves labels which would be on top of each other when drawn

    The labels are above their points, or else below them or further away.
    The places are found each time the figure is drawn, since they depend
    on the limits of the axes and the size of the figure.

    Arguments
    ---------
    labels : list[matplotlib.text.Annotation]
        Labels which are drawn after this artist, with offsets in points
    """
    OFFSETS = (8, -15, 20, -27, 32, -39)

    def __init__(self, labels):
        super().__init__()
        self.labels = sorted(labels, key=lambda label: label.xy[0])
        self.set_zorder(4.9)
        self.set_in_layout(False)
        for label in labels:
            # The size of the axes does not depend on the places
            label.set_in_layout(False)

    def draw(self, renderer):
        low, high = sorted(self.axes.get_xlim())
        labels = [x for x in self.labels if low <= x.xy[0] <= high]
        # The marks of the points, which are not covered either
        size = renderer.points_to_pixels(5.)
        marks = []
        for label in labels:
            x, y = self.axes.transData.transform(label.xy)
            marks.append(Bbox([[x - size, y - size], [x + size, y + size]]))
        taken = []
        for number, label in enumerate(labels):
            others = taken + marks[:number] + marks[number+1:]
            boxes = []
            for offset in self.OFFSETS:
                label.set_position((0, offset))
                box = label.get_window_extent(renderer)
                boxes.append(box)
                if offset > 8 and box.y1 > self.axes.bbox.y1:
                    continue  # The legend is above the axes
                if not any(box.overlaps(other) for other in others):
                    break
            else:
                label.set_position((0, self.OFFSETS[0]))
                box = boxes[0]
            taken.append(box)


def _find_labels(shape, length=.45, height=.13):
    """The components with room for a name in the complexity plot

    The size of a name is relative to the largest component.

    Returns
    -------
    indices : list[int]
        Components with a name which is not on top of that of a larger one
    rotation : float
        Rotation of the names (degrees), across the line of the components
    """
    # The direction of the line, from the sum of the squared components
    rotation = 60. if np.sum(shape**2).real >= 0. else 0.
    # The real part is along the names, and the imaginary part across them
    points = shape*np.exp(-1j*np.radians(rotation))
    size = np.abs(shape).max()
    indices = []
    for i in np.argsort(-np.abs(shape), kind="stable"):
        steps = points[i] - points[indices]
        if np.all((np.abs(steps.real) >= length*size)
                  | (np.abs(steps.imag) >= height*size)):
            indices.append(int(i))
    return indices, rotation


def draw_complexity(figure, shape, channels, title=""):
    """Complexity plot: the components of a mode shape in the complex plane

    The components of a real mode lie on one line through the origin. The
    bars to the right show the real and the imaginary part of each channel.

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    shape : 1darray
        Scaled mode shape
    channels : list[str]
        Name of each component
    title : str
    """
    figure.clear()
    shape = np.asarray(shape, dtype=complex)
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.25])
    polar = figure.add_subplot(grid[0], projection="polar")
    angles, radii = np.angle(shape), np.abs(shape)
    labels, rotation = _find_labels(shape) if len(shape) <= 16 else ([], 0.)
    for i, (angle, radius) in enumerate(zip(angles, radii)):
        color = COLORS[i % len(COLORS)]
        polar.plot([angle, angle], [0., radius], color=color, lw=1.4,
                   marker="o", markevery=[1], ms=4)
        if i in labels:
            polar.annotate(
                channels[i], (angle, radius), (3, 3),
                textcoords="offset points", fontsize=7, color=TEXT,
                rotation=rotation, rotation_mode="anchor")
    polar.set_rlim(0., 1.1*max(radii.max(), 1e-12))
    polar.set_yticklabels([])  # The names of the channels are there
    polar.tick_params(colors=TEXT, labelsize=7)
    polar.grid(True, color=GRID, lw=.6)
    polar.spines["polar"].set_color("#888888")
    set_title(polar, title, width=.7)

    axes = figure.add_subplot(grid[1])
    style_axes(axes)
    x = np.arange(len(shape))
    axes.bar(x - .2, shape.real, .4, color=INK, label="Real part")
    axes.bar(x + .2, shape.imag, .4, color=ACCENT, label="Imaginary part")
    axes.axhline(0., color="#888888", lw=.8)
    # As many names as there is room for, every second or third if needed
    room = max(int(.45*figure.get_figwidth()*72/9), 2)
    step = int(np.ceil(len(shape)/room))
    axes.set_xticks(x[::step])
    is_long = len(shape) > 8 or sum(map(len, channels)) > 30
    names = shorten_names(channels, .25*figure.get_figheight()*72)
    axes.set_xticklabels(names[::step], rotation=90 if is_long else 0)
    axes.set_xlabel("Channel")
    # A legend which is wider than the axes makes them narrower
    axes.legend(loc="lower right", bbox_to_anchor=(1., 1.),
                ncols=2 if figure.get_figwidth() > 4.6 else 1,
                frameon=False, borderaxespad=0., fontsize=8, labelcolor=INK)
    plot = Plot()
    plot.table = (["Channel", "Amplitude", "Phase [deg]", "Real",
                   "Imaginary"],
                  [(name, abs(value), np.degrees(np.angle(value)),
                    value.real, value.imag)
                   for name, value in zip(channels, shape)])
    return plot


def draw_mac(figure, comparison, title=""):
    """The MAC matrix between the identified modes and a reference

    The pairs of modes which fit best are marked by frames.

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    comparison : strid.gui.Comparison
    title : str
    """
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    figure.clear()
    mac = comparison.mac
    if mac.size == 0:
        return draw_message(figure, "There are no modes to compare")
    axes = figure.add_subplot()
    colors = LinearSegmentedColormap.from_list("mac", ["white", "#257de0"])
    image = axes.imshow(mac, vmin=0., vmax=1., cmap=colors, aspect="auto")
    rows, columns = mac.shape
    axes.set_yticks(range(rows))
    axes.set_yticklabels(comparison.names)
    axes.set_xticks(range(columns))
    axes.set_xticklabels(comparison.reference_names,
                         rotation=90 if columns > 6 else 0)
    axes.tick_params(colors=TEXT, labelsize=8, length=0)
    axes.xaxis.tick_top()
    for spine in axes.spines.values():
        spine.set_color("#888888")
    # The numbers are written when there is room for them in the cells
    room = .7*figure.get_figwidth()*figure.dpi/columns
    if rows*columns <= 400 and room >= 24:
        for i in range(rows):
            for j in range(columns):
                axes.text(j, i, "{0:.2f}".format(mac[i, j]), ha="center",
                          va="center", fontsize=7 if columns > 10 else 8,
                          color="white" if mac[i, j] > .6 else TEXT)
    for i, j in comparison.pairs:
        axes.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                 ec=INK, lw=1.6))
    bar = figure.colorbar(image, ax=axes, fraction=.04, pad=.02)
    bar.set_label("MAC", color=INK, fontsize=9)
    bar.ax.tick_params(colors=TEXT, labelsize=8)
    bar.outline.set_edgecolor("#888888")
    if title:
        axes.set_xlabel(title, color=INK, fontsize=9)
    plot = Plot()
    plot.table = (["Mode"] + list(comparison.reference_names),
                  [(name, *row) for name, row in zip(comparison.names, mac)])
    return plot


def draw_decay(figure, decay):
    """A free decay, its envelope and the fitted envelope

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    decay : strid.gui.Decay
    """
    figure.clear()
    axes = figure.add_subplot()
    style_axes(axes)
    plot = Plot(axes)
    t = decay.t
    axes.plot(*reduce_curve(t, decay.y), color=COLORS[0], lw=.8,
              label=decay.channel)
    axes.plot(*reduce_curve(t, decay.envelope), color="#888888", lw=.8,
              label="Envelope")
    axes.plot(t, decay.fit, color=ACCENT, lw=1.6, label="Fitted envelope")
    axes.plot(t, -decay.fit, color=ACCENT, lw=1.6)
    axes.set_xlim(t[0], t[-1])
    axes.set_xlabel("Time [s]", color=INK, fontsize=9)
    axes.legend(fontsize=8, frameon=False, loc="upper right", ncols=3)
    set_title(axes, "f = {0:.4f} Hz,  ξ = {1:.3f} %".format(
        decay.f, 100*decay.xi))
    plot.table = decay.table
    plot.home = (axes.get_xlim(), axes.get_ylim())
    return plot


TRACKED = ("Frequency", "Change of frequency", "Damping ratio", "MAC")


def draw_tracking(figure, tracking, quantity="Frequency"):
    """The modes with the same names through several identifications

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    tracking : strid.gui.Tracking
    quantity : str
        One of `TRACKED`. The change of the frequency is in percent of
        the first identification where the mode is picked, and the MAC is
        with the mode shape of that identification.
    """
    figure.clear()
    if not tracking.modes or len(tracking.names) < 2:
        return draw_message(
            figure, "Pick modes with the same names in two or more "
            "identifications to follow them")
    if quantity == "Frequency":
        values, label = tracking.f, "Frequency [Hz]"
    elif quantity == "Change of frequency":
        first = np.array([row[np.isfinite(row)][0] for row in tracking.f])
        values = 100*(tracking.f/first[:, None] - 1)
        label = "Change of frequency [%]"
    elif quantity == "Damping ratio":
        values, label = 100*tracking.xi, "Damping ratio [%]"
    else:
        values, label = tracking.mac, "MAC with the first"
    axes = figure.add_subplot()
    style_axes(axes)
    plot = Plot(axes)
    x = np.arange(len(tracking.names))
    for i, (mode, y) in enumerate(zip(tracking.modes, values)):
        mask = np.isfinite(y)
        axes.plot(x[mask], y[mask], "o-", ms=4, lw=1.,
                  color=COLORS[i % len(COLORS)], label=mode)
        plot.curves.append((mode, x[mask], y[mask]))
    labels = shorten_names(
        tracking.labels, .25*figure.get_figheight()*72 if len(x) > 6
        else .7*figure.get_figwidth()*72/len(x))
    room = max(int(.8*figure.get_figwidth()*72/11), 2)
    if len(x) <= room:
        axes.set_xticks(x)
    else:  # Some of the names, and more of them after a zoom
        axes.xaxis.set_major_locator(MaxNLocator(
            room, integer=True, steps=[1, 2, 5, 10]))
    axes.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: labels[int(round(value))]
        if 0 <= round(value) < len(labels) else ""))
    axes.tick_params(
        axis="x", labelrotation=0 if len(x) <= 6 else 90, labelsize=8)
    axes.set_xlim(-.5, len(x) - .5)
    axes.set_ylabel(label, color=INK, fontsize=9)
    if len(tracking.modes) <= 20:
        axes.legend(fontsize=8, frameon=False, loc="center left",
                    bbox_to_anchor=(1., .5))
    plot.home = (axes.get_xlim(), axes.get_ylim())
    plot.table = tracking.table

    def find(px, py):
        """Mode, number of the identification and the point at a position"""
        low, high = axes.get_ylim()
        best = None
        for mode, cx, cy in plot.curves:
            if not len(cx):
                continue
            k = int(np.argmin(np.abs(cx - px)))
            distance = abs(cx[k] - px)/len(x) + abs(cy[k] - py)/(high - low)
            if best is None or distance < best[0]:
                best = distance, mode, cx[k], cy[k]
        if best is None or best[0] > .08:
            return None
        _, mode, bx, by = best
        return mode, int(bx), (bx, by)

    def describe(px, py):
        found = find(px, py)
        if found is None:
            return None
        mode, column, point = found
        row = tracking.modes.index(mode)
        return "{0}, {1}\nf = {2:.4f} Hz\nξ = {3:.3f} %".format(
            mode, tracking.names[column], tracking.f[row, column],
            100*tracking.xi[row, column]), point
    plot.describe = describe
    plot.find = find
    return plot


def draw_scenes(figure, scenes, titles, azimuth=-60., elevation=25.):
    """Draw mode shapes on the spatial model, one small picture for each

    Arguments
    ---------
    figure : matplotlib.figure.Figure
    scenes : list[Scene]
        Each with a mode shape, see `Scene.set_shape`
    titles : list[str]
    azimuth, elevation : float
        Direction to the viewer, see `project_points`
    """
    from matplotlib.collections import LineCollection
    from ._scene import find_line_width, project_points
    figure.clear()
    columns = min(len(scenes), 4)
    rows = int(np.ceil(len(scenes)/columns))
    for number, (scene, title) in enumerate(zip(scenes, titles)):
        axes = figure.add_subplot(rows, columns, number + 1)
        axes.set_aspect("equal")
        axes.axis("off")
        axes.set_title(title, fontsize=8, color=INK)
        still, _ = project_points(scene.points, azimuth, elevation)
        moved, _ = project_points(scene.find_points(), azimuth, elevation)
        if len(scene.lines):
            # The size of the picture in points, as the width of the lines
            box = axes.get_position()
            size = 72*min(figure.get_figwidth()*box.width,
                          figure.get_figheight()*box.height)
            length = max(np.ptp(still, axis=0).max(), 1e-12)
            width = find_line_width(
                still*size/length, scene.lines, widest=1.1,
                thinnest=.08, cell=6.)
            axes.add_collection(LineCollection(
                still[scene.lines], colors="#bbbbbb",
                linewidths=min(width, .6)))
            axes.add_collection(LineCollection(
                moved[scene.lines], colors=INK, linewidths=width))
        else:
            axes.plot(still[:, 0], still[:, 1], "o", color="#bbbbbb", ms=3)
        for index, direction, _ in scene.sensors:
            axes.annotate(
                "", moved[index], still[index], arrowprops=dict(
                    arrowstyle="-", color=ACCENT, lw=1.))
        indices = sorted({index for index, _, _ in scene.sensors})
        axes.plot(moved[indices, 0], moved[indices, 1], "o", color=ACCENT,
                  ms=3)
        both = np.vstack([still, moved])
        margin = .05*max(np.ptp(both, axis=0).max(), 1e-12)
        axes.set_xlim(both[:, 0].min() - margin, both[:, 0].max() + margin)
        axes.set_ylim(both[:, 1].min() - margin, both[:, 1].max() + margin)
    return Plot()
