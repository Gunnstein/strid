# -*- coding: utf-8 -*-
"""Check that the user interface gives the same numbers as plain strid

The same analysis is done twice: with the project of the user interface
(`strid.gui.Project`, which the menus and dialogs use), and with strid, numpy
and scipy in a plain script. The poles of all model orders must be equal.

1. The shear frame of `example.py`, with covariance driven SSI.
2. The Hell bridge test structure, as in the notebooks of
   `examples/02-hell-bridge`: the recording with random loading is cut,
   decimated to 50 Hz and highpass filtered, and identified by covariance
   driven SSI, data driven SSI and pLSCF from the PSD. Give the file with
   the recording, which `helpers.load_recording("MVS_P2_UDS_NM_Z_01")` of
   the notebooks saves, as the argument:

       python docs/gui/scripts/verify.py examples/02-hell-bridge/results/MVS_P2_UDS_NM_Z_01.npz

The script also saves the session of the user interface as a script, runs
that script, and checks that it gives the same picked modes.
"""
import contextlib
import io
import os
import sys
import tempfile
import time
# With one thread for each logical processor, the linear algebra can be a
# hundred times slower when another program is busy. This must be set before
# numpy is imported, and a value which is set already is kept.
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(
    max(1, min((os.cpu_count() or 2)//2, 8))))
import numpy as np
import scipy.signal
import strid
from strid.gui import Project


def find_difference(result, modes):
    """Largest difference between the poles of the project and the script"""
    largest = 0.
    for order, expected in modes.items():
        found = result.modes[order]
        assert len(found) == len(expected), "Order {0}".format(order)
        a = np.array([m.eigenvalue for m in found])
        b = np.array([m.eigenvalue for m in expected])
        ok = np.isfinite(b)
        assert np.array_equal(np.isfinite(a), ok)
        u = np.array([m.eigenvector for m in found])
        v = np.array([m.eigenvector for m in expected])
        if ok.any():
            largest = max(largest, np.abs(a[ok] - b[ok]).max(),
                          np.abs(u[ok] - v[ok]).max())
    return largest


def pick_modes(modes, max_gap=.05, min_share=1/3, max_damping=.05):
    """Pick modes without a user, as `helpers.pick_stable_modes`"""
    stable = strid.find_stable_modes(strid.filter_modes(modes))
    poles = sorted((m for ms in stable.values() for m in ms
                    if m.xi < max_damping), key=lambda m: m.f)
    if not poles:
        return []
    splits = np.flatnonzero(np.diff([m.f for m in poles]) > max_gap) + 1
    groups = [poles[i:j] for i, j in zip([0, *splits], [*splits, len(poles)])]
    return [max(group, key=lambda m: np.mean(
        [strid.modal_assurance_criterion(m.v, x.v) for x in group]))
        for group in groups if len(group) > min_share*len(modes)]


def find_order(modes, mode):
    for order, items in modes.items():
        if any(m is mode for m in items):
            return order


def check(title, project, name, modes):
    """Compare an identification of the project with the modes of a script"""
    start = time.perf_counter()
    project.run(name)
    elapsed = time.perf_counter() - start
    item = project.identifications[name]
    difference = find_difference(item.result, modes)
    picked = pick_modes(modes)
    for mode in picked:
        project.pick(name, find_order(modes, mode), mode.f)
    same = len(item.picked) == len(picked) and all(
        a.eigenvalue == b.eigenvalue and np.array_equal(
            a.eigenvector, b.eigenvector)
        for a, b in zip(item.picked, sorted(picked, key=lambda m: m.f)))
    print("{0:34s} {1:3d} orders, largest difference of the poles {2:.1e}, "
          "{3:2d} modes picked, {4}, {5:.1f} s".format(
              title, len(modes), difference, len(picked),
              "equal" if same else "NOT EQUAL", elapsed))
    return difference == 0. and same


def check_script(project):
    """Run the session as a script, and compare its modes with the project"""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "session.py")
        project.save_script(path)
        with open(path, encoding="utf-8") as fp:
            text = fp.read()
        values = {"__file__": path}
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(
                all="ignore"):
            exec(compile(text, path, "exec"), values)
    same = True
    for name, item in project.identifications.items():
        modes = values[name.replace("-", "_") + "_modes"]
        same = same and len(modes) == len(item.picked) and all(
            a.eigenvalue == b.eigenvalue and np.array_equal(
                a.eigenvector, project.find_shape(name, b.name)[0])
            for a, b in zip(modes, item.picked))
    print("{0:34s} {1}".format(
        "The session as a script", "equal" if same else "NOT EQUAL"))
    return same


def check_shear_frame():
    """The shear frame of example.py"""
    rng = np.random.default_rng(1)
    frame = strid.utils.ShearFrame(5, 1e3, 1e6)
    w = np.array([frame.get_natural_frequency(i) for i in range(1, 6)])
    frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
    fs = 30.
    t = np.arange(0., 1200., 1/fs)
    acc, _, _ = frame.simulate(t, rng.normal(size=(frame.n, t.size)))
    y = acc + .1 * acc.std() * rng.normal(size=acc.shape)

    ssi = strid.CovarianceDrivenStochasticSID(y, fs)
    modes = {}
    for order in range(2, 41):
        A, C, G, R0 = ssi.perform(order, 20)
        modes[order] = strid.Mode.find_modes_from_ss(A, C, fs)

    project = Project()
    project.add_recording("frame", y, fs)
    project.add_identification("ssi", "frame", orders=range(2, 41),
                               block_rows=20)
    print("Shear frame of example.py")
    ok = check("  Covariance driven SSI", project, "ssi", modes)
    for picked, f in zip(project.identifications["ssi"].picked,
                         strid.w2f(w)):
        print("    {0}: {1:.3f} Hz, exact {2:.3f} Hz, damping {3:.2f} %"
              .format(picked.name, picked.f, f, 100*picked.xi))
    return check_script(project) and ok


def check_hell_bridge(path):
    """The recording with random loading of the Hell bridge test structure"""
    with np.load(path) as data:
        y_raw, u_raw, fs_raw = data["y"], data["u"], float(data["fs"])
        names = ["{0}{1}".format(s, d) for s, d in zip(
            data["sensors"], data["directions"])]

    # As in 00-measured-data.ipynb
    samples = slice(int(75*fs_raw), int(935*fs_raw))
    y = scipy.signal.decimate(y_raw[:, samples], 2, ftype="fir", axis=1)
    fs = fs_raw/2
    sos = scipy.signal.butter(4, 1., "highpass", fs=fs, output="sos")
    y = scipy.signal.sosfiltfilt(sos, y, axis=1)

    project = Project()
    with tempfile.TemporaryDirectory() as folder:
        # Through a file, as the import dialog does
        fname = os.path.join(folder, "noise.npy")
        np.save(fname, np.vstack([y_raw, u_raw]))
        project.load_recording(fname, fs=fs_raw)
    for number, name in enumerate(names + ["shaker"]):
        project.set_channel("noise", number, name=name)
    project.set_channel("noise", "shaker", kind="input", enabled=False)
    project.add_step("noise", "cut", start=75., stop=935.)
    project.add_step("noise", "decimate", factor=2)
    project.add_step("noise", "filter", type="highpass", low=1., order=4)
    print("Hell bridge, random loading: {0} channels, {1:.0f} s at {2:g} "
          "Hz".format(len(y), y.shape[1]/fs, fs))
    difference = np.abs(project.recordings["noise"].y - y).max()
    print("{0:34s} largest difference {1:.1e}".format(
        "  Preprocessing", difference))
    ok = difference == 0.

    # As in 01-stochastic-subspace-identification.ipynb
    block_rows, orders = 40, range(10, 161, 2)
    for name, cls, title in (
            ("ssi-cov", strid.CovarianceDrivenStochasticSID,
             "  Covariance driven SSI"),
            ("ssi-data", strid.DataDrivenStochasticSID,
             "  Data driven SSI")):
        estimator = cls(y, fs)
        modes = {}
        for order in orders:
            A, C = estimator.perform(order, block_rows)[:2]
            modes[order] = strid.Mode.find_modes_from_ss(A, C, fs)
        project.add_identification(name, "noise", method=name, orders=orders,
                                   block_rows=block_rows)
        ok = check(title, project, name, modes) and ok

    # As in 02-poly-reference-least-squares-complex-frequency.ipynb
    orders = range(2, 26)
    S = strid.find_positive_psd_matrix(y, y, nfft=2**11)
    estimator = strid.PolyReferenceLSCF.from_psd(S, fs)
    modes = {}
    for order in orders:
        N, D = estimator.perform(order, max(orders))
        with np.errstate(divide="ignore", invalid="ignore"):
            modes[order] = strid.Mode.find_modes_from_rmfd(N, D, fs)
    project.add_identification("plscf-psd", "noise", method="plscf-psd",
                               orders=orders, nfft=2**11)
    ok = check("  pLSCF from PSD", project, "plscf-psd", modes) and ok
    print("  Modes of covariance driven SSI [Hz]: " + ", ".join(
        "{0:.2f}".format(m.f)
        for m in project.identifications["ssi-cov"].picked))
    return check_script(project) and ok


if __name__ == "__main__":
    print("strid {0}".format(strid.__version__))
    all_ok = check_shear_frame()
    if len(sys.argv) > 1:
        all_ok = check_hell_bridge(sys.argv[1]) and all_ok
    else:
        print("Give the file with the Hell bridge recording to check it too")
    print("All equal" if all_ok else "THERE ARE DIFFERENCES")
    sys.exit(0 if all_ok else 1)
