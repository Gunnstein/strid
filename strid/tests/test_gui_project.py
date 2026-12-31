# -*- coding: utf-8 -*-
"""The project of the user interface, which does not need Qt"""
import json
import numpy as np
import os
import scipy.signal
import subprocess
import sys
import tempfile
import unittest
import zipfile

import strid
from strid.gui import (
    Project, ProjectError, ReadError, Step, check_data, read_file)
from strid.gui._preprocess import process


def simulate(duration=300., fs=30., seed=1):
    """Noisy accelerations of a shear frame with five storeys"""
    rng = np.random.default_rng(seed)
    frame = strid.utils.ShearFrame(5, 1e3, 1e6)
    w = np.array([frame.get_natural_frequency(i) for i in range(1, 6)])
    frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
    t = np.arange(0., duration, 1/fs)
    acc, _, _ = frame.simulate(t, rng.normal(size=(frame.n, t.size)))
    y = acc + .1 * acc.std() * rng.normal(size=acc.shape)
    return y, fs, strid.w2f(w)


class TestImport(unittest.TestCase):
    def test_strid_does_not_import_qt(self):
        code = ("import sys, strid, strid.gui; "
                "assert 'PySide6' not in sys.modules; "
                "assert 'qtconsole' not in sys.modules")
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_message_without_packages(self):
        code = ("import sys; sys.modules['PySide6'] = None; "
                "import strid.gui; strid.gui.main([])")
        result = subprocess.run([sys.executable, "-c", code],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install "strid[gui]"', result.stderr)


class TestPreprocess(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.normal(size=(3, 2000)) + 5.
        self.fs = 100.

    def test_raw_data_is_kept(self):
        y = self.y.copy()
        process(self.y, self.fs, [Step("detrend"), Step("scale", factor=2.)])
        np.testing.assert_array_equal(y, self.y)

    def test_detrend(self):
        y, fs = process(self.y, self.fs, [Step("detrend")])
        np.testing.assert_allclose(y, scipy.signal.detrend(self.y))
        self.assertEqual(fs, self.fs)

    def test_switched_off(self):
        y, fs = process(self.y, self.fs, [Step("detrend", enabled=False)])
        np.testing.assert_array_equal(y, self.y)

    def test_order_matters(self):
        a = process(self.y, self.fs, [
            Step("scale", factor=2.), Step("cut", start=1., stop=5.)])[0]
        b = process(self.y, self.fs, [
            Step("cut", start=1., stop=5.), Step("scale", factor=2.)])[0]
        np.testing.assert_allclose(a, b)
        self.assertEqual(a.shape, (3, 400))

    def test_decimate(self):
        y, fs = process(self.y, self.fs, [Step("decimate", factor=4)])
        self.assertEqual(fs, 25.)
        np.testing.assert_allclose(y, scipy.signal.decimate(
            self.y, 4, ftype="fir", zero_phase=True))

    def test_resample(self):
        y, fs = process(self.y, self.fs, [Step("resample", new_fs=40.)])
        self.assertEqual(fs, 40.)
        self.assertEqual(y.shape[1], 800)

    def test_filter(self):
        t = np.arange(4000)/self.fs
        y = np.sin(2*np.pi*2*t) + np.sin(2*np.pi*30*t)
        out, _ = process(y[None], self.fs, [
            Step("filter", type="lowpass", high=10.)])
        np.testing.assert_allclose(
            out[0, 500:-500], np.sin(2*np.pi*2*t)[500:-500], atol=1e-3)

    def test_integrate_and_differentiate(self):
        t = np.arange(2000)/self.fs
        y = np.sin(2*np.pi*t)[None]
        out, _ = process(y, self.fs, [Step("integrate"),
                                      Step("differentiate")])
        np.testing.assert_allclose(out[0, 5:-5], y[0, 5:-5], atol=1e-2)

    def test_code_gives_the_same(self):
        steps = [Step("detrend"), Step("filter", type="bandpass", low=1.,
                                       high=20.),
                 Step("decimate", factor=2), Step("cut", start=1.)]
        expected, fs_expected = process(self.y, self.fs, steps)
        variables = {"y": self.y.copy(), "fs": self.fs, "np": np,
                     "scipy": scipy}
        fs = self.fs
        for step in steps:
            exec("import scipy.signal\n" + step.to_code(fs), variables)
            fs = variables["fs"]
        np.testing.assert_allclose(variables["y"], expected)
        self.assertEqual(variables["fs"], fs_expected)

    def test_unknown_parameter(self):
        with self.assertRaises(ValueError):
            Step("detrend", factor=2)


class TestReaders(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        rng = np.random.default_rng(0)
        self.y = rng.normal(size=(3, 200))
        self.t = np.arange(200)/50.

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def test_csv_with_time_and_units(self):
        path = self.path("a.csv")
        with open(path, "w") as file:
            file.write("Measured on the bridge\n")
            file.write("time [s];a1 [m/s2];a2 [m/s2];a3 [m/s2]\n")
            for i in range(200):
                file.write(";".join(repr(float(x)) for x in (
                    self.t[i], *self.y[:, i])) + "\n")
        data = read_file(path, time_column=0)
        np.testing.assert_allclose(data.data, self.y)
        self.assertAlmostEqual(data.fs, 50.)
        self.assertEqual(data.names, ["a1", "a2", "a3"])
        self.assertEqual(data.units, ["m/s2"]*3)

    def test_decimal_comma(self):
        path = self.path("a.txt")
        with open(path, "w") as file:
            for i in range(200):
                file.write("\t".join("{0:.8f}".format(x).replace(".", ",")
                                     for x in self.y[:, i]) + "\n")
        data = read_file(path, fs=50.)
        np.testing.assert_allclose(data.data, self.y, atol=1e-7)

    def test_sampling_rate_is_needed(self):
        path = self.path("a.npy")
        np.save(path, self.y)
        with self.assertRaises(ReadError):
            read_file(path)
        data = read_file(path, fs=50., scale=2., unit="g")
        np.testing.assert_allclose(data.data, 2*self.y)
        self.assertEqual(data.units, ["g"]*3)

    def test_orientation(self):
        path = self.path("a.npy")
        np.save(path, self.y.T)
        np.testing.assert_allclose(read_file(path, fs=50.).data, self.y)

    def test_npz_with_input(self):
        path = self.path("a.npz")
        np.savez(path, y=self.y, u=self.y[:1], fs=50.)
        data = read_file(path)
        self.assertEqual(data.data.shape, (4, 200))
        self.assertEqual(sorted(data.kinds), ["input"] + ["output"]*3)
        self.assertEqual(data.fs, 50.)

    def test_mat(self):
        import scipy.io
        path = self.path("a.mat")
        scipy.io.savemat(path, {"acc": self.y, "fs": 50.})
        data = read_file(path)
        np.testing.assert_allclose(data.data, self.y)
        self.assertEqual(data.fs, 50.)

    def test_excel(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl is not installed")
        path = self.path("a.xlsx")
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.append(["t", "a1", "a2", "a3"])
        for i in range(200):
            sheet.append([float(self.t[i]), *map(float, self.y[:, i])])
        book.save(path)
        data = read_file(path, time_column=0)
        np.testing.assert_allclose(data.data, self.y)
        self.assertAlmostEqual(data.fs, 50.)

    def test_warnings(self):
        y = self.y.copy()
        y[0, 10] = np.nan
        y[1] = 1.
        y[2] = np.clip(y[2], -.5, .5)
        t = self.t.copy()
        t[100:] += .3
        text = " ".join(check_data(y, ["a", "b", "c"], t)).lower()
        for word in ("missing", "uneven", "constant", "clipp"):
            self.assertIn(word, text)
        self.assertEqual(check_data(self.y, ["a", "b", "c"], self.t), [])


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.fs, cls.f_true = simulate()
        cls.orders = range(2, 41, 2)
        project = Project()
        project.add_recording("frame", cls.y, cls.fs)
        project.add_step("frame", "detrend")
        project.add_identification(
            "ssi", "frame", orders=cls.orders, block_rows=20)
        project.run("ssi")
        project.record()
        cls.base = project

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        path = os.path.join(self.folder.name, "base.strid")
        self.base.save_copy(path)
        self.project = Project.open(path)

    def test_same_as_script(self):
        y = scipy.signal.detrend(self.y)
        ssi = strid.CovarianceDrivenStochasticSID(y, self.fs)
        modes = self.base.identifications["ssi"].result.modes
        for order in self.orders:
            A, C, G, R0 = ssi.perform(order, 20)
            expected = strid.Mode.find_modes_from_ss(A, C, self.fs)
            self.assertEqual(len(modes[order]), len(expected))
            for a, b in zip(modes[order], expected):
                self.assertEqual(a.eigenvalue, b.eigenvalue)
                np.testing.assert_array_equal(a.eigenvector, b.eigenvector)

    def test_pick(self):
        project = self.project
        for f in self.f_true:
            project.pick("ssi", order=40, f=f)
        picked = project.identifications["ssi"].picked
        self.assertEqual([m.name for m in picked],
                         ["Mode {0}".format(i) for i in range(1, 6)])
        np.testing.assert_allclose([m.f for m in picked], self.f_true,
                                   rtol=.02)
        project.rename_mode("ssi", "Mode 2", "Second")
        project.unpick("ssi", "Mode 1")
        self.assertEqual([m.name for m in picked][:2], ["Second", "Mode 3"])
        with self.assertRaises(ValueError):
            project.pick("ssi", order=41, f=1.)

    def test_stability_is_from_strid(self):
        item = self.project.identifications["ssi"]
        modes, levels = item.find_poles()
        expected = strid.stabdiag.find_stability_levels(
            strid.stabdiag.filter_modes(item.result.modes))
        self.assertEqual(sorted(levels), sorted(expected))
        for order in expected:
            np.testing.assert_array_equal(levels[order], expected[order])
        count = sum((x > 0).sum() for x in levels.values())
        self.project.set_tolerances("ssi", f=.0001)
        self.assertLess(sum((x > 0).sum()
                            for x in item.find_poles()[1].values()), count)

    def test_undo(self):
        project = self.project
        project.record()
        self.assertFalse(project.can_undo)
        project.pick("ssi", order=40, f=self.f_true[0])
        self.assertTrue(project.record())
        self.assertFalse(project.record())
        project.add_step("frame", "decimate", factor=2)
        project.record()
        self.assertEqual(project.undo_label[:8], "Add step")
        self.assertTrue(project.is_outdated("ssi"))
        project.undo()
        self.assertFalse(project.is_outdated("ssi"))
        self.assertEqual(len(project.recordings["frame"].steps), 1)
        self.assertEqual(project.undo()[:11], "Pick Mode 1")
        self.assertEqual(project.identifications["ssi"].picked, [])
        project.redo()
        project.redo()
        self.assertEqual(len(project.identifications["ssi"].picked), 1)
        self.assertEqual(len(project.recordings["frame"].steps), 2)
        with self.assertRaises(ProjectError):
            project.redo()
        # The measurements are shared by the steps of the history
        self.assertIs(project.recordings["frame"].data,
                      project._history[0][2]["recordings/0/data"])

    def test_save_and_open(self):
        project = self.project
        project.pick("ssi", order=40, f=self.f_true[1], mode_name="Sway")
        project.set_channel("frame", "ch1", unit="m/s2",
                            position=[0., 0., 3.], direction=[1., 0., 0.])
        path = os.path.join(self.folder.name, "a.strid")
        self.assertTrue(project.is_changed)
        project.save(path)
        self.assertFalse(project.is_changed)
        other = Project.open(path)
        self.assertFalse(other.is_changed)
        self.assertEqual(other._dump()[0], project._dump()[0])
        np.testing.assert_array_equal(other.recordings["frame"].data, self.y)
        mode = other.identifications["ssi"].picked[0]
        self.assertEqual(mode.name, "Sway")
        self.assertEqual(
            mode.eigenvalue,
            project.identifications["ssi"].picked[0].eigenvalue)
        self.assertFalse(other.is_outdated("ssi"))

    def test_file_is_open_format(self):
        path = os.path.join(self.folder.name, "a.strid")
        self.project.save(path)
        with zipfile.ZipFile(path) as file:
            content = json.loads(file.read("project.json"))
            self.assertEqual(content["format"], "strid-project")
            self.assertEqual(content["version"], 1)
            self.assertEqual(content["strid_version"], strid.__version__)
            names = [x for x in file.namelist() if x != "project.json"]
            self.assertTrue(all(x.endswith(".npy") for x in names))
            with file.open("arrays/recordings/0/data.npy") as fp:
                np.testing.assert_array_equal(
                    np.load(fp, allow_pickle=False), self.y)

    def test_newer_version_is_refused(self):
        path = os.path.join(self.folder.name, "a.strid")
        with zipfile.ZipFile(path, "w") as file:
            file.writestr("project.json", json.dumps(
                {"format": "strid-project", "version": 99}))
        with self.assertRaises(ProjectError):
            Project.open(path)
        with open(path, "w") as file:
            file.write("not a project")
        with self.assertRaises(ProjectError):
            Project.open(path)

    def test_linked_recording(self):
        data = os.path.join(self.folder.name, "y.npy")
        np.save(data, self.y)
        project = Project()
        project.load_recording(data, fs=self.fs, embed=False)
        path = os.path.join(self.folder.name, "a.strid")
        project.save(path)
        self.assertLess(os.path.getsize(path), 10000)
        other = Project.open(path)
        np.testing.assert_array_equal(other.recordings["y"].data, self.y)
        self.assertEqual(other.warnings, [])
        np.save(data, 2*self.y)
        self.assertTrue(Project.open(path).warnings)
        os.remove(data)
        with self.assertRaises(ProjectError):
            Project.open(path)

    def test_channels(self):
        project = self.project
        project.set_channel("frame", "ch5", enabled=False)
        project.set_channels("frame", ["ch1", "ch2"], reference=True)
        self.assertTrue(project.is_outdated("ssi"))
        result = project.run("ssi")
        self.assertEqual(result.channels, ["ch1", "ch2", "ch3", "ch4"])
        y = scipy.signal.detrend(self.y)[:4]
        ssi = strid.CovarianceDrivenStochasticSID(
            y, self.fs, ix_references=[0, 1])
        A, C, G, R0 = ssi.perform(20, 20)
        expected = strid.Mode.find_modes_from_ss(A, C, self.fs)
        np.testing.assert_array_equal(
            [m.eigenvalue for m in result.modes[20]],
            [m.eigenvalue for m in expected])

    def test_errors(self):
        project = self.project
        with self.assertRaises(ProjectError):
            project.add_step("none", "detrend")
        with self.assertRaises(ValueError):
            project.add_step("frame", "unknown")
        with self.assertRaises(ProjectError):
            project.add_identification("x", "none")
        with self.assertRaises(ValueError):
            project.add_identification("x", "frame", method="unknown")
        with self.assertRaises(ProjectError):
            project.add_recording("frame", self.y, self.fs)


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


class TestShapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.fs, cls.f_true = simulate(120.)

    def setUp(self):
        project = self.project = Project()
        project.add_recording("frame", self.y, self.fs)
        project.add_identification("ssi", "frame", orders=range(20, 31, 2))
        project.run("ssi")
        project.pick("ssi", order=30, f=self.f_true[0])
        project.record()
        self.mode = project.identifications["ssi"].picked[0]

    def test_normalization(self):
        project = self.project
        shape, channels = project.find_shape("ssi", "Mode 1")
        self.assertEqual(channels, ["ch1", "ch2", "ch3", "ch4", "ch5"])
        np.testing.assert_allclose(shape, strid.normalize_mode_shape(
            self.mode.eigenvector, "max"))
        self.assertAlmostEqual(np.abs(shape).max(), 1.)
        project.set_normalization("dof", "ch2")
        shape, _ = project.find_shape("ssi", "Mode 1")
        self.assertAlmostEqual(shape[1], 1.)
        self.assertTrue(project.record())
        project.set_normalization("real")
        shape, _ = project.find_shape("ssi", "Mode 1")
        self.assertAlmostEqual(np.linalg.norm(shape), 1.)
        self.assertLess(np.abs(shape.imag).max(), .05)
        with self.assertRaises(ProjectError):
            project.set_normalization("other")
        with self.assertRaises(ProjectError):
            project.set_normalization("dof")
        project.set_normalization("dof", "none")
        with self.assertRaises(ProjectError):
            project.find_shape("ssi", "Mode 1")

    def test_spatial_model(self):
        project, model = self.project, make_spatial_model()
        with self.assertRaises(ProjectError):
            project.find_sensor_shape("ssi", "Mode 1")
        project.set_spatial_model(model)
        shape = project.find_sensor_shape("ssi", "Mode 1")
        np.testing.assert_array_equal(
            shape, project.find_shape("ssi", "Mode 1")[0])
        project.set_sensor_channels(["ch5", "ch4", "ch3", "ch2", "ch1"])
        np.testing.assert_array_equal(
            project.find_sensor_shape("ssi", "Mode 1"), shape[::-1])
        with self.assertRaises(ProjectError):
            project.set_sensor_channels(["ch1"])
        project.set_sensor_channels(["a", "ch4", "ch3", "ch2", "ch1"])
        with self.assertRaises(ProjectError):
            project.find_sensor_shape("ssi", "Mode 1")
        with self.assertRaises(ProjectError):
            project.set_spatial_model("model")
        with self.assertRaises(ProjectError):
            project.set_spatial_model(strid.spatial.SpatialModel(
                model.mesh, model.sensors))  # No constraints

    def test_spatial_model_is_saved(self):
        project, model = self.project, make_spatial_model()
        project.set_spatial_model(model, ["ch1", "ch2", "ch3", "ch4", "ch5"])
        project.set_normalization("unit")
        self.assertTrue(project.record())
        self.assertFalse(project.record())
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.strid")
            project.save(path)
            other = Project.open(path)
        self.assertEqual(other.normalization["method"], "unit")
        self.assertEqual(other.sensor_channels, project.sensor_channels)
        np.testing.assert_array_equal(other.spatial_model.X0, model.X0)
        np.testing.assert_allclose(
            other.spatial_model.U(other.find_sensor_shape("ssi", "Mode 1")),
            model.U(project.find_sensor_shape("ssi", "Mode 1")))
        project.undo()
        self.assertIsNone(project.spatial_model)
        project.redo()
        np.testing.assert_array_equal(project.spatial_model.X0, model.X0)
        project.remove_spatial_model()
        self.assertIsNone(project.spatial_model)

    def test_load_spatial_model(self):
        import pickle
        project, model = self.project, make_spatial_model()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.json")
            model.save(path)
            project.load_spatial_model(path)
            np.testing.assert_array_equal(project.spatial_model.X0, model.X0)
            path = os.path.join(folder, "model.pkl")
            with open(path, "wb") as file:
                pickle.dump(model, file)
            project.remove_spatial_model()
            with self.assertRaises(ProjectError) as context:
                project.load_spatial_model(path)
            self.assertIn("can run any code", str(context.exception))
            self.assertIsNone(project.spatial_model)
            project.load_spatial_model(path, allow_pickle=True)
            np.testing.assert_array_equal(project.spatial_model.X0, model.X0)

    def test_scene(self):
        from strid.gui._scene import Scene, project_points
        model = make_spatial_model()
        scene = Scene.from_model(model, ["a", "b", "c", "d", "e"])
        self.assertEqual(scene.points.shape, (12, 3))
        self.assertEqual(len(scene.lines), 15)
        self.assertEqual([s[2] for s in scene.sensors], list("abcde"))
        self.assertEqual([s[0] for s in scene.sensors], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(scene.find_points(), model.X0)
        self.assertAlmostEqual(scene.size, np.hypot(4., 15.))
        shape = np.array([1., 2., 3., 4., 5.])*1j
        scene.set_shape(shape)
        moved = scene.find_points(-np.pi/2) - model.X0
        self.assertAlmostEqual(np.abs(moved).max(), .1*scene.size)
        np.testing.assert_allclose(moved[5], moved[11])  # Both columns
        np.testing.assert_allclose(moved[:, 1:], 0., atol=1e-12)
        np.testing.assert_allclose(scene.find_points(0.), model.X0,
                                   atol=1e-12)
        np.testing.assert_allclose(
            scene.find_points(-np.pi/2, 2.) - model.X0, 2*moved)
        # Seen along the x-axis, y is to the right and z is up
        xy, depth = project_points([[1., 2., 3.]], 0., 0.)
        np.testing.assert_allclose(xy, [[2., 3.]], atol=1e-12)
        np.testing.assert_allclose(depth, [1.])
        xy, depth = project_points([[1., 2., 3.]], 0., 90.)
        np.testing.assert_allclose(depth, [3.])

    def test_scene_from_channels(self):
        from strid.gui._scene import Scene
        project = self.project
        channels = project.recordings["frame"].channels
        self.assertIsNone(Scene.from_channels(channels))
        for i in (1, 3):
            project.set_channel("frame", "ch{0}".format(i+1),
                                position=[0., 0., 3.*i],
                                direction=[2., 0., 0.])
        scene = Scene.from_channels(channels)
        self.assertEqual(len(scene.points), 2)
        scene.set_shape(np.array([9., 1., 9., -2., 9.]))
        moved = scene.find_points() - scene.points
        np.testing.assert_allclose(
            moved, np.array([[.5, 0., 0.], [-1., 0., 0.]])*.1*scene.size)


class TestMethods(unittest.TestCase):
    """Each method gives the same modes as strid in a plain script"""
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        frame = strid.utils.ShearFrame(5, 1e3, 1e6)
        w = np.array([frame.get_natural_frequency(i) for i in range(1, 6)])
        frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
        cls.fs = 30.
        t = np.arange(0., 200., 1/cls.fs)
        cls.u = rng.normal(size=(frame.n, t.size))
        acc, _, _ = frame.simulate(t, cls.u)
        cls.y = acc + .05 * acc.std() * rng.normal(size=acc.shape)
        cls.f_true = strid.w2f(w)

    def make_project(self, with_input):
        project = Project()
        if with_input:
            project.add_recording("frame", np.vstack([self.u, self.y]),
                                  self.fs)
            project.set_channels(
                "frame", ["ch{0}".format(i) for i in range(1, 6)],
                kind="input")
        else:
            project.add_recording("frame", self.y, self.fs)
        return project

    def check(self, result, find_modes, orders):
        for order in orders:
            expected = find_modes(order)
            self.assertEqual(len(result.modes[order]), len(expected))
            # Also equal where the poles are not finite
            np.testing.assert_array_equal(
                [m.eigenvalue for m in result.modes[order]],
                [m.eigenvalue for m in expected])
            np.testing.assert_array_equal(
                [m.eigenvector for m in result.modes[order]],
                [m.eigenvector for m in expected])

    def check_frequencies(self, project, name, order, rtol=.02, first=0):
        for f in self.f_true[first:]:
            project.pick(name, order=order, f=f)
        picked = project.identifications[name].picked
        np.testing.assert_allclose([m.f for m in picked],
                                   self.f_true[first:], rtol=rtol)

    def test_data_driven(self):
        project = self.make_project(False)
        orders = range(10, 21, 2)
        project.add_identification("a", "frame", method="ssi-data",
                                   orders=orders, block_rows=15)
        ssi = strid.DataDrivenStochasticSID(self.y, self.fs)

        def find_modes(order):
            A, C = ssi.perform(order, 15)[:2]
            return strid.Mode.find_modes_from_ss(A, C, self.fs)
        self.check(project.run("a"), find_modes, orders)
        self.check_frequencies(project, "a", 20)

    def test_combined(self):
        project = self.make_project(True)
        orders = range(8, 15, 2)
        project.add_identification("a", "frame", method="csi",
                                   orders=orders, block_rows=15)
        csi = strid.CombinedDeterministicStochasticSID(
            self.u, self.y, self.fs)

        def find_modes(order):
            A, C = csi.perform(order, 15)[:2]
            return strid.Mode.find_modes_from_ss(A, C, self.fs)
        result = project.run("a")
        self.assertEqual(result.channels,
                         ["ch{0}".format(i) for i in range(6, 11)])
        self.check(result, find_modes, orders)
        self.check_frequencies(project, "a", 10)

    def test_plscf_from_frf(self):
        project = self.make_project(True)
        orders = range(2, 9)
        project.add_identification("a", "frame", method="plscf-frf",
                                   orders=orders, nperseg=1024)
        H = strid.find_frf_matrix(self.u, self.y, fs=self.fs, nperseg=1024)
        estimator = strid.PolyReferenceLSCF(H, self.fs)

        def find_modes(order):
            N, D = estimator.perform(order, 8)
            with np.errstate(divide="ignore", invalid="ignore"):
                return strid.Mode.find_modes_from_rmfd(N, D, self.fs)
        self.check(project.run("a"), find_modes, orders)
        # The segments are too short for the first mode, also in strid
        self.check_frequencies(project, "a", 8, first=1)

    def test_plscf_from_psd(self):
        project = self.make_project(False)
        orders = range(2, 13)
        project.add_identification(
            "a", "frame", method="plscf-psd", orders=orders, nfft=1024,
            references=["ch1", "ch5"])
        S = strid.find_positive_psd_matrix(
            self.y[[0, 4]], self.y, nfft=1024)
        estimator = strid.PolyReferenceLSCF.from_psd(S, self.fs)

        def find_modes(order):
            N, D = estimator.perform(order, 12)
            with np.errstate(divide="ignore", invalid="ignore"):
                return strid.Mode.find_modes_from_rmfd(N, D, self.fs)
        self.check(project.run("a"), find_modes, orders)
        self.check_frequencies(project, "a", 12, rtol=.05)

    def test_input_is_needed(self):
        project = self.make_project(False)
        project.add_identification("a", "frame", method="csi")
        with self.assertRaises(ValueError):
            project.run("a")

    def test_cancel(self):
        from strid.gui._identify import Cancelled
        project = self.make_project(False)
        project.add_identification("a", "frame", orders=range(2, 21))
        fractions = []
        with self.assertRaises(Cancelled):
            project.compute("a", fractions.append,
                            lambda: len(fractions) >= 3)
        self.assertEqual(len(fractions), 3)
        self.assertIsNone(project.identifications["a"].result)


if __name__ == "__main__":
    unittest.main()
