# -*- coding: utf-8 -*-
"""Try the merging of mode shapes with a real measurement

The recording of the Hell bridge test structure with random loading, see
`verify.py`, is divided in three parts in time. Each part gets some reference
channels and a third of the other channels, which are chosen at random, as if
the sensors were moved between three recordings. The modes are picked in the
first part, found in the others by `Project.pick_same` and merged by
`Project.merge_modes`. The merged mode shapes are compared with those from all
of the channels and the whole recording:

    python docs/gui/scripts/verify_merge.py examples/02-hell-bridge/results/MVS_P2_UDS_NM_Z_01.npz
"""
import sys
from verify import find_order, pick_modes  # Before numpy, limits the threads
import numpy as np
import scipy.signal
import strid
from strid.gui import Project


# Number of references and the seed of the random choice of channels
LAYOUTS = ((2, 4), (3, 1), (3, 5), (4, 7), (5, 2), (5, 6), (8, 3))
ORDERS, BLOCK_ROWS = range(10, 161, 2), 40


def load(path):
    """The recording with the preprocessing of the notebooks"""
    with np.load(path) as data:
        y, fs = data["y"], float(data["fs"])
        names = ["{0}{1}".format(s, d) for s, d in zip(
            data["sensors"], data["directions"])]
    y = scipy.signal.decimate(
        y[:, int(75*fs):int(935*fs)], 2, ftype="fir", axis=1)
    sos = scipy.signal.butter(4, 1., "highpass", fs=fs/2, output="sos")
    return scipy.signal.sosfiltfilt(sos, y, axis=1), fs/2, names


def identify(project, name, y, fs, channels):
    project.add_recording(name, y, fs, channels)
    project.add_identification(name + " ssi", name, orders=ORDERS,
                               block_rows=BLOCK_ROWS)
    project.run(name + " ssi")
    return project.identifications[name + " ssi"]


def compare(modes, channels, expected, names):
    """MAC between modes and those with the same names of all the channels"""
    rows = [names.index(x) for x in channels]
    return {key: strid.modal_assurance_criterion(
        mode.eigenvector, expected[key].eigenvector[rows])
        for key, mode in modes.items()}


def pick_known(project, item, expected, names):
    """Pick the known modes in the first part, as a user would do"""
    channels = list(item.result.channels)
    poles, levels = item.find_poles()
    for key, mode in expected.items():
        found = [(compare({key: pole}, channels, expected, names)[key],
                  order, pole.f)
                 for order in poles
                 for pole, level in zip(poles[order], levels[order])
                 if level == 3 and abs(pole.f/mode.f - 1.) < .04]
        if found and max(found)[0] >= .8:
            project.pick(item.name, max(found)[1], max(found)[2], key)


def describe(title, macs):
    values = np.array(list(macs.values()))
    print("{0:30s} {1:2d} modes, median MAC {2:.3f}, {3:2d} above .9".format(
        title, len(values), np.median(values), (values > .9).sum()), end="")


def main(path):
    y, fs, names = load(path)
    size = y.shape[1]//3
    project = Project()
    item = identify(project, "all", y, fs, names)
    for mode in pick_modes(item.result.modes):
        project.pick(item.name, find_order(item.result.modes, mode), mode.f)
    expected = {x.name: x for x in item.picked}
    print("{0} modes from {1} channels and {2:.0f} s".format(
        len(expected), len(names), y.shape[1]/fs))

    first = identify(project, "first", y[:, :size], fs, names)
    project.pick_same("all ssi")
    describe("All channels, a third of time", compare(
        {x.name: x for x in first.picked}, names, expected, names))
    print()

    for number, seed in LAYOUTS:
        rng = np.random.default_rng(seed)
        references = rng.choice(len(names), number, replace=False).tolist()
        others = [i for i in rng.permutation(len(names)).tolist()
                  if i not in references]
        project = Project()
        for part in range(3):
            rows = references + others[part::3]
            item = identify(
                project, "part {0}".format(part + 1),
                y[rows, part*size:(part + 1)*size], fs,
                [names[i] for i in rows])
            if part == 0:
                pick_known(project, item, expected, names)
        project.pick_same("part 1 ssi")
        merged = project.merge_modes()
        macs = compare(dict(zip(merged.names, merged.modes)),
                       merged.channels, expected, names)
        describe("{0} references, {1} sensors".format(
            number, len(references + others[::3])), macs)
        warned = [x.split(" may ")[0]
                  for x in project.check_merge(merged.parts)]
        print(", below .8: {0}, warning: {1}".format(*[
            ", ".join("{0} ({1:.2f})".format(x[5:], macs[x])
                      for x in macs if x in keys) or "none"
            for keys in ([x for x in macs if macs[x] < .8], warned)]))


if __name__ == "__main__":
    main(sys.argv[1])
