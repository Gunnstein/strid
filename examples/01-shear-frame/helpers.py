# -*- coding: utf-8 -*-
"""Functions shared by the shear frame notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import strid

INK, ACCENT, MUTED = "#111111", "#e4572e", "#bbbbbb"


def set_plot_style():
    "Use the same plot style in all of the notebooks"
    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": "#888888",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
    })


def pick_stable_modes(stabdiag, modes, max_gap=.1, min_share=1/3):
    """Pick modes from a stabilization diagram without user interaction

    The stable poles are sorted by frequency and split into groups where the
    distance between two poles is larger than `max_gap` (Hz). Groups with
    more poles than `min_share` times the number of model orders are assumed
    to be physical modes. The pole with the mode shape which is most similar
    to the others, i.e. with the highest mean MAC, is picked from each group.

    Arguments
    ---------
    stabdiag : strid.StabilizationDiagram
        Defines which poles are stable.
    modes : dict
        Dictionary where the key is the model order and the value is a list
        of strid.Mode instances.

    Returns
    -------
    list
        The picked modes, sorted by frequency.
    """
    stable = stabdiag.find_stable_modes(stabdiag.filter_modes(modes))
    poles = sorted((m for ms in stable.values() for m in ms),
                   key=lambda m: m.f)
    splits = np.flatnonzero(np.diff([m.f for m in poles]) > max_gap) + 1
    groups = [poles[i:j] for i, j in zip([0, *splits], [*splits, len(poles)])]

    def mean_mac(mode, group):
        return np.mean([strid.modal_assurance_criterion(mode.v, m.v)
                        for m in group])

    return [max(group, key=lambda m: mean_mac(m, group))
            for group in groups if len(group) > min_share*len(modes)]


def match_modes(modes, exact):
    """Find the identified mode which corresponds to each exact mode

    Returns a list with the mode with the highest MAC for each of the exact
    modes, or None if no mode has a MAC above 0.8.
    """
    matches = []
    for q in exact["true_modeshapes"]:
        best = max(modes, default=None,
                   key=lambda m: strid.modal_assurance_criterion(m.v, q))
        if (best is not None
                and strid.modal_assurance_criterion(best.v, q) < .8):
            best = None
        matches.append(best)
    return matches


def compare_with_exact(modes, exact):
    """Print a table and plot the identified modes against the exact modes

    Arguments
    ---------
    modes : list
        Identified modes, i.e. strid.Mode instances.
    exact : dict
        The exact modal properties, i.e. the data file from the first
        notebook.
    """
    f, xi = exact["true_frequencies"], exact["true_damping"]
    shapes = exact["true_modeshapes"]
    matches = match_modes(modes, exact)

    print("Mode   f [Hz]   error    xi [%]   error     MAC")
    for i, m in enumerate(matches):
        if m is None:
            print(f"{i+1:4d}   not identified")
            continue
        mac = strid.modal_assurance_criterion(m.v, shapes[i])
        print(f"{i+1:4d}   {m.f:6.2f}  {m.f/f[i]-1:+6.1%}   {m.xi*100:6.2f}"
              f"  {m.xi/xi[i]-1:+6.0%}  {mac:6.1%}")

    fig, (ax, ax_shapes) = plt.subplots(
        ncols=2, figsize=(9., 3.4), width_ratios=[1., 1.7])
    ax.plot(f, xi*100, "o", ms=8., mfc="none", mec=INK, label="Exact")
    ax.plot([m.f for m in matches if m], [m.xi*100 for m in matches if m],
            "o", ms=4., color=ACCENT, label="Identified")
    ax.set(title="Frequency and damping", xlabel="Frequency [Hz]",
           ylabel="Damping ratio [%]", ylim=(0., None))
    ax.grid(True)
    ax.legend(loc="lower right")

    floors = np.arange(shapes.shape[1] + 1)
    for i, (m, q) in enumerate(zip(matches, shapes)):
        ax_shapes.axvline(i+1, color=MUTED, lw=1., ls="--")
        ax_shapes.plot(i+1 + .8*np.r_[0., q], floors, color=INK)
        if m is not None:
            v = strid.modal_scale_factor(m.v, q) * m.v
            ax_shapes.plot(i+1 + .8*np.r_[0., v.real], floors, "o", ms=3.5,
                           color=ACCENT)
    ax_shapes.set(title="Mode shapes", xlabel="Mode", ylabel="Floor",
                  xticks=range(1, len(shapes)+1))
    return fig
