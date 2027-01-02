# -*- coding: utf-8 -*-
"""Make the pictures of the guide, docs/gui/images/*.png

The window is drawn without a screen, with the simulated shear frame of
example.py. Run it from the folder of the repository:

    python docs/gui/scripts/make_images.py
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
import strid  # noqa: E402
from strid.gui._dialogs import (  # noqa: E402
    IdentificationDialog, ImportDialog)
from strid.gui._decay_dialog import DecayDialog  # noqa: E402
from strid.gui._forms import FormDialog  # noqa: E402
from strid.gui._stabilization import SuggestDialog  # noqa: E402
from strid.gui._tracking_panel import MergeDialog  # noqa: E402
from strid.gui._window import MainWindow  # noqa: E402

FOLDER = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "images"))


def simulate():
    """The shear frame of example.py, and its exact modes"""
    rng = np.random.default_rng(1)
    frame = strid.utils.ShearFrame(5, 1e3, 1e6)
    w = np.array([frame.get_natural_frequency(i) for i in range(1, 6)])
    frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
    fs = 30.
    t = np.arange(0., 1200., 1/fs)
    acc, _, _ = frame.simulate(t, rng.normal(size=(frame.n, t.size)))
    y = acc + .1*acc.std()*rng.normal(size=acc.shape)
    y += .002*t  # A drift, which the preprocessing removes
    exact = [strid.Mode(1j*w[i], frame.get_mode_shape(i+1))
             for i in range(5)]
    return t, y, fs, exact


def make_spatial_model(n=5):
    """Two columns with `n` storeys, sensors in x on the left column"""
    spatial = strid.spatial
    left = [spatial.Node([0., 0., 3.*i]) for i in range(n+1)]
    right = [spatial.Node([4., 0., 3.*i]) for i in range(n+1)]
    elements = [spatial.LineElement(a, b)
                for nodes in (left, right) for a, b in zip(nodes, nodes[1:])]
    elements += [spatial.LineElement(a, b)
                 for a, b in zip(left[1:], right[1:])]
    constraints = [spatial.LinearConstraint([node.dofs[i]], [1.])
                   for node in left + right for i in (1, 2)]
    constraints += [spatial.LinearConstraint([nodes[0].dofs[0]], [1.])
                    for nodes in (left, right)]
    constraints += [spatial.LinearConstraint([a.dofs[0], b.dofs[0]],
                                             [1., -1.])
                    for a, b in zip(left[1:], right[1:])]
    return spatial.SpatialModel(
        spatial.Mesh(nodes=left + right, elements=elements),
        [node.dofs[0] for node in left[1:]], constraints)


def main():
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont("Segoe UI", 9))
    os.makedirs(FOLDER, exist_ok=True)
    if sys.platform == "win32":  # The offscreen platform has no such font
        QFont.insertSubstitution("monospace", "Consolas")
    # The pictures show the names of the files, without any folders
    work, before = tempfile.TemporaryDirectory(), os.getcwd()
    os.chdir(work.name)
    t, y, fs, exact = simulate()

    def process(count=5):
        for _ in range(count):
            app.processEvents()

    # The screen without a window is low, and the dialogs would be scrolled
    FormDialog._find_room = lambda self: 1000

    def save(widget, name):
        process()
        while isinstance(widget, FormDialog) and widget._fits > 0:
            QTest.qWait(10)  # The height follows the wrapped texts
        widget.grab().save(os.path.join(FOLDER, name + ".png"))
        print(name)

    window = MainWindow()
    window.resize(1280, 800)
    window.show()

    def run(command):
        window.run_command(command)
        process(3)
        if window.notice.text() not in (
                "", "The identifications are finished"):
            raise RuntimeError(window.notice.text())

    # Files to read
    with open("frame.csv", "w") as fp:
        fp.write("Shear frame with five storeys\n")
        fp.write("time [s]," + ",".join(
            "floor {0} [m/s2]".format(i+1) for i in range(5)) + "\n")
        for i in range(len(t)):
            fp.write("{0:.6f},".format(t[i]) + ",".join(
                "{0:.6f}".format(x) for x in y[:, i]) + "\n")
    channels = ["floor {0}".format(i+1) for i in range(5)]
    strid.save_modes("fe_model.json", exact, channels,
                     ["FE {0}".format(i+1) for i in range(5)])
    make_spatial_model().save("frame_model.json")

    dialog = ImportDialog("frame.csv", [], True)
    dialog.show()
    save(dialog, "import")
    dialog.accept()
    run(dialog.command)

    run('project.add_step("frame", "detrend")')
    run('project.add_step("frame", "filter", type="lowpass", high=12.)')
    window.data.view.setCurrentText("PSD")
    window.data.canvas.draw()
    save(window, "data")
    window.data.view.setCurrentText("Singular values")
    window.data.canvas.draw()
    save(window, "singular-values")

    dialog = IdentificationDialog(
        window.project, "frame", None, {"last_order": 40, "block_rows": 20})
    dialog.show()
    process(20)
    save(dialog, "identification")
    dialog.run.setChecked(False)
    dialog.accept()
    run(dialog.command)
    name = list(window.project.identifications)[0]
    run('gui.run("{0}")'.format(name))
    run("gui.wait()")
    process()

    dialog = SuggestDialog(window.project.identifications[name])
    dialog.show()
    process(20)
    save(dialog, "suggest")
    dialog.reject()

    # Pick the modes with the mouse
    canvas = window.stabilization.canvas
    for number, mode in enumerate(exact):
        if number == 3:
            # The check of the picked modes, with three of the five
            background = window.stabilization.background
            background.setCurrentText("Picked modes and PSD")
            process(5)
            canvas.draw()
            save(window.stabilization.canvas, "modal-psd")
            background.setCurrentText("Singular values")
            process(5)
        canvas.draw()
        x, y_ = window.stabilization.plot.axes.transData.transform(
            (mode.f, 36))
        ratio = canvas.devicePixelRatioF()
        position = QPoint(int(round(x/ratio)),
                          int(round(canvas.height() - y_/ratio)))
        QTest.mouseMove(canvas, position)
        process(2)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, position)
        process(3)
    canvas.draw()
    QTest.mouseMove(canvas, position)
    save(window, "stabilization")

    run('project.load_spatial_model("{0}")'.format(
        "frame_model.json"))
    window.show_item(name)
    window.show_mode(name, "Mode 2")
    window.show_panel("Mode shapes")
    process()
    window.modes.view.phase = 0.
    window.modes.canvas.draw()
    save(window, "mode-shapes")

    run('project.load_reference("{0}")'.format("fe_model.json"))
    window.show_panel("Comparison")
    process()
    window.compare.table.selectRow(2)
    process()
    window.compare.canvas.draw()
    save(window, "comparison")

    window.show_panel("Console")
    run("project")
    run('project.identifications["{0}"].picked'.format(name))
    process(10)
    save(window, "console")

    # The frame is loaded for 20 s, and then left to itself
    frame = strid.utils.ShearFrame(5, 1e3, 1e6)
    w = [frame.get_natural_frequency(i) for i in (1, 5)]
    frame.set_rayleigh_damping_matrix(w, [.02, .02])
    rng = np.random.default_rng(3)
    time = np.arange(0., 60., 1/fs)
    load = rng.normal(size=(5, time.size))
    load[:, time >= 20.] = 0.
    window.shell.user_ns["y"] = frame.simulate(time, load)[0]
    run('project.add_recording("release", y, {0})'.format(fs))
    dialog = DecayDialog(window.project, "release", "ch5", (20.5, 45.))
    dialog._fields["low"].setText("0.8")
    dialog._fields["high"].setText("2.2")
    dialog.show()
    dialog.update_decay()
    process(20)
    dialog.panel.canvas.draw()
    save(dialog, "decay")
    dialog.reject()

    # The same frame, which gets softer from day to day
    run("project = Project()")
    for day, stiffness in enumerate((1e6, .99e6, .97e6, .94e6, .90e6, .85e6)):
        frame = strid.utils.ShearFrame(5, 1e3, stiffness)
        w = [frame.get_natural_frequency(i) for i in (1, 5)]
        frame.set_rayleigh_damping_matrix(w, [.02, .02])
        rng = np.random.default_rng(day)
        time = np.arange(0., 600., 1/fs)
        window.shell.user_ns["y"] = frame.simulate(
            time, rng.normal(size=(5, time.size)))[0]
        run('project.add_recording("day {0}", y, {1})'.format(day + 1, fs))
    run('project.add_identification("ssi", "day 1", orders=range(10, 41, 2),'
        ' block_rows=30)')
    run('project.run("ssi")')
    run('project.pick_suggested("ssi")')
    run('project.copy_identification("ssi")')
    run("gui.run(); gui.wait()")
    run('project.pick_same("ssi")')
    window.show_panel("Tracking")
    process()
    window.tracking.quantity.setCurrentText("Change of frequency")
    process()
    window.tracking.canvas.draw()
    save(window, "tracking")

    # A frame of eight storeys, where two of four sensors are moved
    run("project = Project()")
    frame = strid.utils.ShearFrame(8, 1e3, 1e6)
    w = [frame.get_natural_frequency(i) for i in range(1, 9)]
    frame.set_rayleigh_damping_matrix([w[0], w[4]], [.01, .01])
    time = np.arange(0., 300., 1/25.)
    for part, storeys in enumerate(([4, 8, 1, 2], [4, 8, 3, 5],
                                    [4, 8, 6, 7]), 1):
        rng = np.random.default_rng(part)
        window.shell.user_ns["y"] = frame.simulate(
            time, rng.normal(size=(8, time.size)))[0][
                [i - 1 for i in storeys]]
        run('project.add_recording("part {0}", y, 25., {1})'.format(
            part, ["storey {0}".format(i) for i in storeys]))
    run('project.add_identification("ssi", "part 1", orders=range(20, 31, 2),'
        ' block_rows=20)')
    run('project.run("ssi")')
    for f in strid.w2f(np.array(w[:3])):
        run('project.pick("ssi", 30, {0:.3f})'.format(f))
    run('project.copy_identification("ssi")')
    run("gui.run(); gui.wait()")
    run('project.pick_same("ssi")')
    dialog = MergeDialog(window.project)
    dialog.show()
    process(20)
    save(dialog, "merge")
    dialog.accept()
    run(dialog.command)

    # The extensions, as before any of them is installed
    from strid.gui import _extension_list
    _extension_list.find_installed = dict
    dialog = window.open_extensions()
    dialog.resize(760, 300)
    dialog.tree.setCurrentItem(dialog.tree.topLevelItem(0))
    # Not the folder of strid on this computer
    dialog.text.setText(dialog.text.text().split(" is in ")[0]
                        + " is in the folder extensions of strid")
    process(20)
    save(dialog, "extensions")
    dialog.close()

    window._confirm = lambda action: True
    window.close()
    process()
    os.chdir(before)
    work.cleanup()


if __name__ == "__main__":
    main()
