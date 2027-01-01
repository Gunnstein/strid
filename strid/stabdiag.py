# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import PickEvent
from .utils import modal_assurance_criterion

__all__ = ["StabilizationDiagram", "filter_modes", "find_cluster_mode",
           "find_mode_clusters", "find_similar_modes",
           "find_stability_levels", "find_stable_modes"]

# Default tolerances of the stability criteria, see `find_stability_levels`
TOLERANCES = {"f": .01, "xi": .05, "mac": .02}


def filter_modes(modes):
    """Filter out modes not relevant for a stabilization diagram.

    The following modes are filtered out:

        * Unstable modes, i.e. modes with positive damping / poles
          with positive real part.
        * Modes with negative frequency, i.e. complex conjugate of
          mode / poles with negative imaginary part.

    Arguments
    ---------
    modes : dict
        Dictionary where the key is the model order and
        the value is a list of strid.Mode instances.

    Return
    ------
    dict
        Dictionary where the key is the model order and
        the value is a list of filtered strid.Mode instances.
    """
    filtered_modes = {}
    for order, ms in modes.items():
        filtered_modes[order] = [mode for mode in ms
                                 if ((mode.eigenvalue.real < 0.)
                                     and mode.eigenvalue.imag > 0.)]
    return filtered_modes


def find_stability_levels(modes, tol_f=TOLERANCES["f"],
                          tol_xi=TOLERANCES["xi"], tol_mac=TOLERANCES["mac"]):
    """Find how many of the stability criteria each mode satisfies.

    A mode is compared with the modes of the previous (lower) model
    order. The criteria are:

        * Frequency       : |f_mode-f_prev|/f_prev < tol_f
        * Damping ratio   : |xi_mode-xi_prev|/xi_prev < tol_xi
        * Mode shape (MAC): 1 - MAC(q_mode, q_prev) < tol_mac

    The level of a mode is

        * 0 : no mode of the previous order has a similar frequency,
        * 1 : the frequency is similar to that of a previous mode,
        * 2 : the frequency and the damping are similar to those of a
              previous mode,
        * 3 : the frequency, damping and mode shape are similar to those
              of a previous mode, i.e. the mode is stable.

    All modes of the lowest order have level 0.

    Arguments
    ---------
    modes : dict
        Dictionary where the key (int) is the model order and
        the value is a list of strid.Mode instances.
    tol_f, tol_xi, tol_mac : float, optional
        Tolerances of the criteria for frequency, damping and mode shape.

    Returns
    -------
    dict
        Dictionary where the key (int) is the model order and the value
        is a 1darray of int with the level of each mode of that order.

    See Also
    --------
    find_stable_modes
        The modes which satisfy all of the criteria.
    """
    orders = sorted(modes)
    levels = {order: np.zeros(len(modes[order]), dtype=int)
              for order in orders}
    f = {order: np.array([mode.f for mode in modes[order]])
         for order in orders}
    xi = {order: np.array([mode.xi for mode in modes[order]])
          for order in orders}
    for prev, current in zip(orders[:-1], orders[1:]):
        for i, mode in enumerate(modes[current]):
            with np.errstate(divide="ignore", invalid="ignore"):
                close_f = abs(f[current][i]-f[prev])/f[prev] < tol_f
                close_xi = close_f & (
                    abs(xi[current][i]-xi[prev])/xi[prev] < tol_xi)
            if not close_f.any():
                continue
            levels[current][i] = 1
            if not close_xi.any():
                continue
            levels[current][i] = 2
            # The mode shapes are only compared if the poles are close
            if any(1-modal_assurance_criterion(mode.v, modes[prev][j].v)
                   < tol_mac for j in np.flatnonzero(close_xi)):
                levels[current][i] = 3
    return levels


def find_stable_modes(modes, tol_f=TOLERANCES["f"], tol_xi=TOLERANCES["xi"],
                      tol_mac=TOLERANCES["mac"]):
    """Find all stable modes.

    A mode is considered stable if the frequency, damping and mode
    shape are the same (within the tolerances) as those of a mode from
    the previous order, see `find_stability_levels`.

    Arguments
    ---------
    modes : dict
        Dictionary where the key (int) is the model order and
        the value is a list of strid.Mode instances.
    tol_f, tol_xi, tol_mac : float, optional
        Tolerances of the criteria for frequency, damping and mode shape.

    Returns
    -------
    dict :
        Dictionary where the key (int) is the model order and
        the value is a list of stable strid.Mode instances.
    """
    levels = find_stability_levels(modes, tol_f, tol_xi, tol_mac)
    return {order: [mode for mode, level in zip(ms, levels[order])
                    if level == 3]
            for order, ms in modes.items()}


def find_mode_clusters(modes, tol_f=.01, min_mac=.9, min_share=1/3,
                       max_xi=None, **tolerances):
    """Group the stable poles of the model orders which are the same mode

    A physical mode gives a column of stable poles in the stabilization
    diagram, while the poles from noise are few and scattered. Two stable
    poles belong to the same cluster if their frequencies and mode shapes
    are similar, directly or through other poles of the cluster. The
    clusters with poles in few of the model orders are left out.

    The clusters are suggestions, look at the stabilization diagram before
    they are used.

    Arguments
    ---------
    modes : dict
        Dictionary where the key (int) is the model order and
        the value is a list of strid.Mode instances.
    tol_f : float, optional
        Largest relative difference of the frequencies of two poles which
        are joined.
    min_mac : float, optional
        Smallest MAC between the mode shapes of two poles which are
        joined.
    min_share : float, optional
        A cluster is kept if it has poles in at least this share of the
        model orders.
    max_xi : float, optional
        Poles with a higher damping ratio are left out.
    tolerances
        The tolerances `tol_f`, `tol_xi` and `tol_mac` of
        `find_stable_modes` are given as `stable_f`, `stable_xi` and
        `stable_mac`.

    Returns
    -------
    list
        The clusters, sorted by frequency. Each cluster is a list of
        tuples with the model order (int) and the strid.Mode instance,
        sorted by model order.

    See Also
    --------
    find_cluster_mode
        The pole which represents a cluster.
    """
    unknown = set(tolerances) - {"stable_f", "stable_xi", "stable_mac"}
    if unknown:
        raise TypeError("Unknown argument: {0}".format(sorted(unknown)[0]))
    stable = find_stable_modes(
        filter_modes(modes), **{key.replace("stable", "tol"): value
                                for key, value in tolerances.items()})
    poles = sorted(((order, mode) for order, ms in stable.items()
                    for mode in ms if max_xi is None or mode.xi <= max_xi),
                   key=lambda pole: pole[1].f)
    if not poles:
        return []
    f = np.array([mode.f for _, mode in poles])
    v = np.array([mode.v for _, mode in poles])
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.nan_to_num(v/np.linalg.norm(v, axis=1)[:, None])
    # Each pole points to another pole of its cluster, or to itself
    parent = np.arange(len(poles))

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    stop = 0
    for i in range(len(poles)):
        # The poles are sorted, the candidates are the next ones
        while stop < len(poles) and f[stop] - f[i] <= tol_f*f[stop]:
            stop += 1
        if stop <= i + 1:
            continue
        mac = np.abs(v[i+1:stop] @ v[i].conj())**2
        for j in np.flatnonzero(mac >= min_mac) + i + 1:
            parent[find_root(j)] = find_root(i)
    clusters = {}
    for i, pole in enumerate(poles):
        clusters.setdefault(find_root(i), []).append(pole)
    clusters = [sorted(cluster, key=lambda pole: pole[0])
                for cluster in clusters.values()
                if len({order for order, _ in cluster})
                >= min_share*len(modes)]
    return sorted(clusters, key=lambda cluster: np.median(
        [mode.f for _, mode in cluster]))


def find_cluster_mode(cluster):
    """Find the pole which represents a cluster best

    Arguments
    ---------
    cluster : list
        Tuples with model order and strid.Mode instance, see
        `find_mode_clusters`.

    Returns
    -------
    order : int
        Model order of the pole
    mode : strid.Mode
        The pole with the mode shape which is most similar to the others
        of the cluster, i.e. with the highest mean MAC. The highest model
        order is used if there are several.
    """
    v = np.array([mode.v for _, mode in cluster])
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.nan_to_num(v/np.linalg.norm(v, axis=1)[:, None])
    mean_mac = (np.abs(v @ v.conj().T)**2).mean(axis=1)
    best = np.flatnonzero(mean_mac >= mean_mac.max() - 1e-12)[-1]
    return cluster[best]


def find_similar_modes(modes, mode, tol_f=.01, min_mac=.9):
    """Find the same mode in the other model orders

    Use it with the stable poles to see how much the frequency and the
    damping ratio of a mode vary between the model orders. The poles are
    from the same data, so the uncertainty of the values can be larger.

    Arguments
    ---------
    modes : dict
        Dictionary where the key (int) is the model order and the value is
        a list of strid.Mode instances, e.g. from `find_stable_modes`.
    mode : strid.Mode
        The mode to look for
    tol_f : float, optional
        Largest relative difference from the frequency of `mode`.
    min_mac : float, optional
        Smallest MAC with the mode shape of `mode`.

    Returns
    -------
    list
        Tuples with the model order (int) and the strid.Mode instance with
        the highest MAC in that order, sorted by model order. Model orders
        without the mode are left out.
    """
    found = []
    for order in sorted(modes):
        candidates = [
            (modal_assurance_criterion(x.v, mode.v), i)
            for i, x in enumerate(modes[order])
            if abs(x.f - mode.f) <= tol_f*mode.f and len(x.v) == len(mode.v)]
        mac, i = max(candidates, default=(0., None))
        if i is not None and mac >= min_mac:
            found.append((order, modes[order][i]))
    return found


class ModePicker(object):
    """Class to pick modes (poles) from stabilization diagrams in matplotlib.

    The class alters the marker size of the picked artist and changes the
    edgecolor of a picked artist in a stabilization diagram. The `on_pick` and
    `on_remove` methods are also called after picking or removing a mode from
    the stabilization diagram.


    The `picked` attribute contains a list of picked modes from the stabilization
    diagram for further analysis.

    Use class instance as callback to a `pick_event` in a matplotlib figure.

    Example
    -------

    >>> import matplotlib.pyplot as plt
    >>> import strid
    >>> picker = strid.stabdiag.ModePicker()
    >>> fig = plt.figure()
    >>> fig.canvas.mpl_connect('pick_event', picker)

    """
    picked_edgecolor = 'k'
    picked_markersize_factor = 2

    def __init__(self):
        self._picked = []

    @property
    def picked(self):
        return sorted(self._picked, key=lambda x: x.f)

    def append(self, v):
        self._picked.append(v)

    def remove(self, v):
        self._picked.remove(v)

    def on_pick(self, event):
        """This method is called when a pole is picked

        Mode associated with the picked data point can
        be accessed with the event.artist.mode property.
        """
        mode = event.artist.mode
        print(f"Picked mode: f={mode.f:.1f} Hz, xi={mode.xi:.2%}, MPC={mode.mpc:.0%}")

    def on_remove(self, event):
        """This method is called when a pole is picked

        Mode associated with the picked data point can
        be accessed with the event.artist.mode property.
        """
        mode = event.artist.mode
        print(f"Removed mode: f={mode.f:.1f} Hz, xi={mode.xi:.2%}, MPC={mode.mpc:.0%}")

    def __call__(self, event):
        artist = event.artist
        ms = artist.get_markersize()
        figure = artist.get_figure()
        mode = artist.mode
        try:
            oms = artist._original_markersize
        except AttributeError:
            oms = ms
            artist._original_markersize = ms
        if ms == oms:
            artist.set_markersize(ms*self.picked_markersize_factor)
            artist.set_mec(self.picked_edgecolor)
            self.append(mode)
            self.on_pick(event)
        else:
            artist.set_markersize(ms/self.picked_markersize_factor)
            artist.set_mec(artist.get_mfc())
            self.remove(mode)
            self.on_remove(event)
        figure.canvas.draw_idle()
        figure.canvas.flush_events()


class TableModePicker(ModePicker):
    headings = ("#", "f [Hz]", "ξ [%]", "MPC [%]", "MAC [%]")
    row_scale = 1.3
    column_widths = (.09, .21, .19, .235, .235)

    def __init__(self, mpl_axes):
        """Display a table of the picked modes on a matplotlib axes

        A picked mode is removed by clicking on the pole again, or on
        its row in the table.

        The first column is the order the modes were picked in. The last
        column is the highest MAC with any of the other picked modes. A
        value close to 100% indicates that the same mode is picked twice, or
        that the sensors can not distinguish the two mode shapes.

        Double click on a heading to sort the table by that column, and
        again to reverse the order. This does not affect `picked`, which is
        always sorted by frequency.

        Scroll in the table if there are more modes than there is room for.

        Arguments
        ---------
        mpl_axes : matplotlib.Axes
            Axes to add the table of picked modes to

        """
        super(TableModePicker, self).__init__()
        self.mpl_axes = mpl_axes
        self._artists = {}
        self._rows = []
        self._sort_column = 1
        self._sort_descending = False
        self._first_row = 0
        self.write_table()
        canvas = mpl_axes.figure.canvas
        canvas.mpl_connect("scroll_event", self._on_scroll)
        canvas.mpl_connect("axes_enter_event", self._on_enter_or_leave)
        canvas.mpl_connect("axes_leave_event", self._on_enter_or_leave)

    def __call__(self, event):
        if hasattr(event.artist, "mode"):
            self._artists[id(event.artist.mode)] = event.artist
        else:
            row, column = self._find_cell(event)
            if row == 0 and event.mouseevent.dblclick:
                self._sort_by(column)
                event.canvas.draw_idle()
            if not row or event.mouseevent.dblclick:
                return
            # Click on a row, equivalent to a click on the picked pole
            event = PickEvent("pick_event", event.canvas, event.mouseevent,
                              self._artists[id(self._rows[row-1])])
        super(TableModePicker, self).__call__(event)

    def _find_cell(self, event):
        "Row and column of the cell that is clicked, the heading is row 0"
        x, y = event.mouseevent.x, event.mouseevent.y
        for position, cell in event.artist.get_celld().items():
            if cell.get_window_extent().contains(x, y):
                return position
        return None, None

    def _sort_by(self, column):
        "Sort the table by a column, reverse the order if it already is"
        self._sort_descending = (column == self._sort_column
                                 and not self._sort_descending)
        self._sort_column = column
        self._first_row = 0
        self.write_table()

    def _on_scroll(self, event):
        if event.inaxes is not self.mpl_axes or len(self._picked) == 0:
            return
        first_row = self._first_row
        self._first_row -= 3*int(np.sign(event.step))
        self.write_table()
        if self._first_row != first_row:
            event.canvas.draw_idle()

    def _on_enter_or_leave(self, event):
        "Avoid that a notebook scrolls the page when the table is scrolled"
        if hasattr(event.canvas, "capture_scroll"):
            event.canvas.capture_scroll = (
                event.name != "axes_leave_event"
                and event.inaxes is self.mpl_axes
                and len(self._rows) < len(self._picked))

    def _find_number_of_rows(self):
        "Number of modes there is room for below the heading"
        # Height of the rows in a matplotlib table, see `write_table`
        height = 1.2*10/72*self.mpl_axes.figure.dpi*self.row_scale
        n_rows = int(self.mpl_axes.bbox.height/height) - 1
        if len(self._picked) > n_rows:
            n_rows -= 1  # Room for the text below the table
        return max(n_rows, 1)

    def _find_max_mac(self):
        "Highest MAC of each picked mode with the other picked modes"
        modes = self._picked
        mac = np.zeros((len(modes), len(modes)))
        for i, mode in enumerate(modes):
            for j in range(i):
                mac[i, j] = mac[j, i] = modal_assurance_criterion(
                    mode.v, modes[j].v)
        return mac.max(axis=1, initial=0.)

    def on_pick(self, event):
        self.write_table(show=event.artist.mode)

    def on_remove(self, event):
        self.write_table()

    def write_table(self, show=None):
        """Write the table of picked modes

        Arguments
        ---------
        show : Mode, optional
            Scroll the table such that this mode is visible.
        """
        # The columns of the table, in the order the modes are picked
        values = [
            (i+1, mode.f, mode.xi*100, mode.mpc*100, mac*100)
            for i, (mode, mac) in enumerate(
                zip(self._picked, self._find_max_mac()))]
        rows = sorted(range(len(values)),
                      key=lambda i: values[i][self._sort_column],
                      reverse=self._sort_descending)
        n_rows = self._find_number_of_rows()
        for row, i in enumerate(rows):
            if self._picked[i] is show:
                self._first_row = min(max(self._first_row, row-n_rows+1), row)
        self._first_row = max(min(self._first_row, len(rows)-n_rows), 0)
        n_modes = len(rows)
        rows = rows[self._first_row:self._first_row+n_rows]
        self._rows = [self._picked[i] for i in rows]
        self.mpl_axes.clear()
        self.mpl_axes.axis('off')
        self.mpl_axes.set_title(
            "Picked modes", loc="left", fontsize=10, fontweight="bold")
        if len(self._rows) == 0:
            text = self.mpl_axes.text(
                0., .98, "Click on a pole to pick it. Click\nit again, or its row in this\ntable, to remove it.\n\nDouble click on a heading in\nthe table to sort by it.",
                transform=self.mpl_axes.transAxes, va="top",
                fontsize=9, color="#777777")
            text.set_in_layout(False)
            return
        cell_text = [
            (f"{number}", f"{f:.3f}", f"{xi:.2f}", f"{mpc:.1f}",
             f"{mac:.1f}" if n_modes > 1 else "-")
            for number, f, xi, mpc, mac in (values[i] for i in rows)]
        headings = [*self.headings]
        headings[self._sort_column] += "↓" if self._sort_descending else "↑"
        table = self.mpl_axes.table(
            cell_text,
            colLabels=headings,
            colWidths=self.column_widths,
            cellLoc="right",
            edges="B",
            loc="upper left")
        # The layout of the figure should not change when modes are picked
        table.set_in_layout(False)
        table.set_picker(True)
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1., self.row_scale)
        if len(rows) < n_modes:
            text = self.mpl_axes.text(
                0., 0., f"{self._first_row+1}-{self._first_row+len(rows)} of "
                f"{n_modes} modes, scroll to see the others",
                transform=self.mpl_axes.transAxes, va="bottom",
                fontsize=8, color="#777777")
            text.set_in_layout(False)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#888888" if row == 0 else "#e6e6e6")
            if row == 0:
                cell.set_text_props(fontweight="bold")


class StabilizationDiagram:
    """Stabilization diagram for selecting physical modes

    One fundamental issue in system identification is that the model
    order is an unknown parameter. The solution is to overestimate the
    model order and then separate physical modes from the spurious
    numerical ones. There exists several approaches to accomplish
    this, but a common approach is to use a _stabilization diagram_
    which plots the system poles of increasing order and identifies a
    pole as stable if it is repeated (within tolerance) for increasing
    model order.

    """
    stable_color = "#e4572e"
    unstable_color = "#bbbbbb"
    markersize = 3.0
    marker = 'o'
    pickradius = 2.0
    dpi = 100
    figsize = (10., 5.)
    picked_edgecolor = "#111111"
    picked_markersize_factor = 2
    # Tolerances of the stability criteria, see `find_stable_modes`
    tolerances = TOLERANCES

    def __init__(self, figure_name="Stabilization Diagram"):
        """Stabilization diagram with a table of picked modes

        Stabilization diagram with plot for the modes and a table
        with the modes which are picked from the modes.

        Modes are defined stable or unstable by the `check_stability`
        method.

        After picking the modes, you can access the picked modes with
        the `picked_modes` property

        Plot modes with the `plot` method.

        The PSD can be superimposed on the stabilization diagram by
        accessing/using the attribute `axes_psd` which is a matplotlib.Axes
        instance.
        """
        # `plt.figure(figure_name)` would return the existing figure if the
        # name is already used, e.g. when a notebook cell is run again, and
        # it is then not displayed. Create a new figure and name it instead.
        self.figure = plt.figure(figsize=self.figsize, dpi=self.dpi,
                                 layout="constrained")
        self.figure.set_label(figure_name)
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title(figure_name)
        self.gridspec = self.figure.add_gridspec(
            nrows=1, ncols=2, width_ratios=[2.4, 1.1], wspace=.04)

        self.axes_psd = self.figure.add_subplot(self.gridspec[0])
        self.axes_psd.set_xlabel('Frequency [Hz]')
        self.axes_psd.set_title('Stabilization diagram', loc="left",
                                fontsize=10, fontweight="bold")
        self.axes_psd.yaxis.set_visible(False)
        self.axes_psd.grid(True, axis="x", color="#e6e6e6", lw=.6)
        self.axes_psd.set_axisbelow(True)

        self.axes_plot = self.axes_psd.twinx()
        self.axes_plot.set_ylabel("Model order")
        self.axes_plot.yaxis.tick_left()
        self.axes_plot.yaxis.set_label_position("left")
        for axes in (self.axes_psd, self.axes_plot):
            axes.spines[["top", "right"]].set_visible(False)
            axes.spines[["left", "bottom"]].set_color("#888888")
            axes.tick_params(color="#888888", labelcolor="#555555")

        self.axes_table = self.figure.add_subplot(self.gridspec[1])

        self.picker = TableModePicker(self.axes_table)
        self.picker.picked_edgecolor = self.picked_edgecolor
        self.picker.picked_markersize_factor = self.picked_markersize_factor
        self._poles = {}
        self._markers = {}
        self._last_click = None
        self.figure.canvas.mpl_connect('pick_event', self._on_pick)

    @property
    def picked_modes(self):
        return self.picker.picked

    def _on_pick(self, event):
        """Find the pole that is clicked, and pass it on to the picker

        All of the poles with the same color are drawn as a single artist,
        which is much faster than one artist for each pole. The picker needs
        an artist for each picked mode, and it is therefore added when the
        mode is picked.
        """
        if event.mouseevent.name == "scroll_event":
            # Matplotlib also sends pick events when the mouse is scrolled
            return
        if event.artist not in self._poles:
            self.picker(event)
            self._remove_unused_markers()
            return
        # Stable and unstable poles may both be within reach of the click
        if event.mouseevent is self._last_click:
            return
        self._last_click = event.mouseevent
        mode, order, color = self._find_closest_pole(event.mouseevent)
        if id(mode) not in self._markers:
            marker, = self.axes_plot.plot(
                mode.f, order, self.marker, color=color, ms=self.markersize,
                scalex=False, scaley=False)
            marker.mode = mode
            self._markers[id(mode)] = marker
        self.picker(PickEvent("pick_event", event.canvas, event.mouseevent,
                              self._markers[id(mode)]))
        self._remove_unused_markers()

    def _find_closest_pole(self, mouseevent):
        "Mode, model order and color of the pole closest to the mouse"
        closest = []
        for line, modes in self._poles.items():
            if len(modes) == 0:
                continue
            xy = self.axes_plot.transData.transform(line.get_xydata())
            distance = np.hypot(*(xy - (mouseevent.x, mouseevent.y)).T)
            i = np.argmin(distance)
            closest.append((distance[i], modes[i], line.get_ydata()[i],
                            line.get_color()))
        return min(closest, key=lambda x: x[0])[1:]

    def _remove_unused_markers(self):
        picked = {id(mode) for mode in self.picked_modes}
        for key in [*self._markers]:
            if key not in picked:
                self._markers.pop(key).remove()

    def plot(self, modes):
        """Plot modes in the stabilization diagram

        This method takes in a dict where the key is the
        order of the model and the value is a list of modes
        pertaining to the model order. The `check_stability`
        method of the mode is used to determine whether a mode
        is considered to be _stable_ or not.

        Arguments
        ---------
        modes : dict
            Dictionary where the key is the model order and
            the value is a list of strid.Mode instances.

        See Also
        --------
        filter_modes
            Method to filter out modes not relevant for further analysis and
            thus not plotted in stabilization diagram.
        find_stable_modes
            Method to classify stable modes.
        """
        filtered_modes = self.filter_modes(modes)
        stable_modes = self.find_stable_modes(filtered_modes)
        poles = {self.unstable_color: [], self.stable_color: []}
        for order in sorted(filtered_modes):
            stable = {id(mode) for mode in stable_modes[order]}
            for mode in filtered_modes[order]:
                color = (self.stable_color if id(mode) in stable
                         else self.unstable_color)
                poles[color].append((mode, order))
        for color, group in poles.items():
            line, = self.axes_plot.plot(
                [mode.f for mode, _ in group],
                [order for _, order in group],
                self.marker,
                color=color,
                ms=self.markersize,
                picker=True,
                pickradius=self.pickradius)
            self._poles[line] = [mode for mode, _ in group]
        # Empty lines, only used for the legend
        handles = [
            self.axes_plot.plot([], [], self.marker, color=color,
                                ms=self.markersize, label=label)[0]
            for label, color in [("Unstable pole", self.unstable_color),
                                 ("Stable pole", self.stable_color)]]
        self.axes_plot.legend(
            handles=handles, loc="lower right", bbox_to_anchor=(1., 1.),
            ncols=2, frameon=False, borderaxespad=0., fontsize=9)

    def filter_modes(self, modes):
        """Filter out modes not relevant for further analysis.

        This method is called at the beginning of plot method to
        filter out modes that are not relevant for further analysis and
        which should be dropped in the stabilization diagram.

        In the default implementation, the following modes are filtered
        out prior to plotting the stabilization diagram:

            * Unstable modes, i.e. modes with positive damping / poles
              with positive real part.
            * Modes with negative frequency, i.e. complex conjugate of
              mode / poles with negative imaginary part.

        Arguments
        ---------
        modes : dict
            Dictionary where the key is the model order and
            the value is a list of strid.Mode instances.

        Return
        ------
        dict
            Dictionary where the key is the model order and
            the value is a list of filtered strid.Mode instances.
        """
        return filter_modes(modes)

    def find_stable_modes(self, modes):
        """Find all stable modes.

        A mode is considered stable if the frequency and damping
        is the same (within a tolerance) to a mode from the previous order.

        In the default state, the following stability criteria are
        considered:

            * Frequency       : |f_mode-f_prev|/f_prev < 1%
            * Damping ratio   : |xi_mode-xi_prev|/xi_prev < 5%
            * Mode shape (MAC): 1 - MAC(q_mode, q_other) < 2%

        Change the attribute `tolerances` to use other tolerances, e.g.
        `stabdiag.tolerances = {"f": .02, "xi": .1, "mac": .05}`, or
        subclass and redefine the method to define other stability
        criterions.

        Arguments
        ---------
        modes : dict
            Dictionary where the key (int) is the model order and
            the value is a list of strid.Mode instances.

        Returns
        -------
        dict :
            Dictionary where the key (int) is the model order and
            the value is a list of stable strid.Mode instances.
        """
        tol = self.tolerances
        return find_stable_modes(
            modes, tol_f=tol["f"], tol_xi=tol["xi"], tol_mac=tol["mac"])
