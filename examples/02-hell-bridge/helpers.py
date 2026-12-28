# -*- coding: utf-8 -*-
"""Functions shared by the Hell bridge notebooks."""
import concurrent.futures
import io
import os
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import strid

INK, ACCENT, MUTED = "#111111", "#e4572e", "#bbbbbb"

# https://doi.org/10.5281/zenodo.14632942
DATA_URL = "https://zenodo.org/api/records/14632942/files/data_100Hz.h5/content"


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


def _download(url, start, stop):
    "Download the bytes from `start` up to, but not including, `stop`"
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{stop-1}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise OSError("The server does not support partial downloads.")
        return response.read()


class RemoteFile(io.RawIOBase):
    """Read-only file on a web server, only the parts which are read are
    downloaded"""
    def __init__(self, url, block_size=2**18):
        self.url, self.block_size = url, block_size
        self._blocks, self._position = {}, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self._position,
                 io.SEEK_END: self.size}[whence]
        self._position = start + offset
        return self._position

    def readinto(self, buffer):
        if self._position >= self.size:
            return 0
        number, offset = divmod(self._position, self.block_size)
        if number not in self._blocks:
            start = number*self.block_size
            self._blocks[number] = _download(
                self.url, start, min(start + self.block_size, self.size))
        data = self._blocks[number][offset:offset+len(buffer)]
        buffer[:len(data)] = data
        self._position += len(data)
        return len(data)


def load_recording(name, h5_file="data_100Hz.h5", folder="results"):
    """Load a recording from the Hell bridge data set

    The recording is read from `h5_file` if it exists. If not, only the
    necessary parts of the file (approx. 20 MB for each recording) are
    downloaded from Zenodo. The recording is stored in `folder`, and is read
    from there the next time.

    Arguments
    ---------
    name : str
        Name of the recording, e.g. 'MVS_P2_UDS_NM_Z_01'.
    h5_file : str, optional
        Path to the complete data set, if it is already downloaded.
    folder : str, optional
        Folder where the recording is stored.

    Returns
    -------
    dict
        Dictionary with the accelerations `y` of the global sensors (one row
        for each channel), the acceleration `u` of the shaker, the sampling
        rate `fs`, and the name, direction and position of each channel.
    """
    fname = os.path.join(folder, f"{name}.npz")
    if not os.path.exists(fname):
        # Only needed here, the other notebooks do not depend on h5py
        import h5py
        local = os.path.exists(h5_file)
        source = h5_file if local else io.BufferedReader(RemoteFile(DATA_URL))
        with h5py.File(source, "r") as h5:
            group = h5[name]["acceleration"]
            sensors = [f"AG{i:02d}" for i in range(1, 19)] + ["AS"]
            channels = [(s, axis) for s in sensors for axis in group[s]]
            datasets = [group[s][axis] for s, axis in channels]
            if local:
                series = [dataset[:] for dataset in datasets]
            else:
                # The channels are uncompressed, and can be downloaded in
                # parallel directly from their position in the file.
                starts = [d.id.get_offset() for d in datasets]
                stops = [i + d.nbytes for i, d in zip(starts, datasets)]
                with concurrent.futures.ThreadPoolExecutor(8) as pool:
                    raw = [*pool.map(_download, [DATA_URL]*len(starts),
                                     starts, stops)]
                series = [np.frombuffer(b, d.dtype)
                          for b, d in zip(raw, datasets)]
            np.savez(
                fname, y=np.array(series[:-1]), u=np.array(series[-1:]),
                fs=float(h5[name].attrs["sample_rate"]),
                sensors=[s for s, _ in channels[:-1]],
                directions=[axis for _, axis in channels[:-1]],
                positions=[np.ravel(group[s].attrs["position"])
                           for s, _ in channels[:-1]])
    with np.load(fname) as data:
        return dict(data)


def pick_stable_modes(stabdiag, modes, max_gap=.05, min_share=1/3,
                      max_damping=.05):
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
    max_gap, min_share : float, optional
        See above.
    max_damping : float, optional
        Poles with a higher damping ratio are ignored, a steel bridge is
        lightly damped.

    Returns
    -------
    list
        The picked modes, sorted by frequency.
    """
    stable = stabdiag.find_stable_modes(stabdiag.filter_modes(modes))
    poles = sorted((m for ms in stable.values() for m in ms
                    if m.xi < max_damping), key=lambda m: m.f)
    splits = np.flatnonzero(np.diff([m.f for m in poles]) > max_gap) + 1
    groups = [poles[i:j] for i, j in zip([0, *splits], [*splits, len(poles)])]

    def mean_mac(mode, group):
        return np.mean([strid.modal_assurance_criterion(mode.v, m.v)
                        for m in group])

    return [max(group, key=lambda m: mean_mac(m, group))
            for group in groups if len(group) > min_share*len(modes)]


def match_modes(modes, reference, max_difference=.03, min_mac=.8):
    """Find the mode which corresponds to each of the reference modes

    Returns a list with the mode with the highest MAC for each of the
    reference modes, among the modes where the relative difference in
    frequency is less than `max_difference`. The element is None if there is
    no such mode with a MAC above `min_mac`.
    """
    def mac(m, ref):
        return strid.modal_assurance_criterion(m.v, ref.v)

    matches = []
    for ref in reference:
        candidates = [m for m in modes if abs(m.f/ref.f - 1) < max_difference
                      and mac(m, ref) > min_mac]
        matches.append(max(candidates, default=None,
                           key=lambda m: mac(m, ref)))
    return matches


def print_modes(modes):
    "Print the modal properties of the modes"
    for i, m in enumerate(modes):
        print(f"Mode {i+1:2d}: f = {m.f:5.2f} Hz, xi = {m.xi:.2%}, "
              f"MPC = {m.mpc:.1%}")


def compare_modes(reference, others):
    """Print a table and plot the modes from several methods

    Arguments
    ---------
    reference : tuple
        Name of the method and list of modes, which the others are compared to.
    others : dict
        Name of the method and list of modes for the other methods.
    """
    ref_name, ref_modes = reference
    print(f"{'':6}{ref_name:^14}" + "".join(f"{n:^23}" for n in others))
    print(f"{'Mode':6}{'f [Hz]  xi [%]':^14}"
          + f"{'f [Hz]  xi [%]  MAC':^23}"*len(others))
    matches = {n: match_modes(ms, ref_modes) for n, ms in others.items()}
    for i, ref in enumerate(ref_modes):
        row = f"{i+1:4d}  {ref.f:6.2f}  {ref.xi*100:5.2f} "
        for name in others:
            m = matches[name][i]
            if m is None:
                row += f"{'-':^23}"
            else:
                mac = strid.modal_assurance_criterion(m.v, ref.v)
                row += f"  {m.f:6.2f}  {m.xi*100:5.2f}  {mac:4.0%}  "
        print(row.rstrip())

    fig, (ax, ax_mac) = plt.subplots(ncols=2, figsize=(9., 3.4))
    ax.plot([m.f for m in ref_modes], [m.xi*100 for m in ref_modes], "o",
            ms=9., mfc="none", mec=INK, label=ref_name)
    numbers = np.arange(1, len(ref_modes)+1)
    width = .8/len(others)
    colors = [ACCENT, "#2e86ab", "#7fb069", "#f2a541"]
    for j, (name, color) in enumerate(zip(others, colors)):
        found = [(i, r, m) for i, r, m
                 in zip(numbers, ref_modes, matches[name]) if m is not None]
        ax.plot([m.f for _, _, m in found], [m.xi*100 for _, _, m in found],
                "o", ms=4., color=color, label=name)
        ax_mac.bar([i + (j + .5)*width - .4 for i, _, _ in found],
                   [strid.modal_assurance_criterion(m.v, r.v)
                    for _, r, m in found], width=.9*width, color=color)
    ax.set(title="Frequency and damping", xlabel="Frequency [Hz]",
           ylabel="Damping ratio [%]")
    ax.set_ylim(0., 1.5*ax.get_ylim()[1])  # Room for the legend
    ax.grid(True)
    ax.legend(ncols=2, loc="upper right", columnspacing=1.)
    ax_mac.set(title=f"MAC with {ref_name}", xlabel="Mode", ylabel="MAC",
               xticks=numbers, ylim=(0., 1.))
    return fig
