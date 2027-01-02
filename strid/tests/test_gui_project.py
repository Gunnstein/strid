# -*- coding: utf-8 -*-
"""The project of the user interface, which does not need Qt"""
import json
import numpy as np
import contextlib
import io
import os
import scipy.signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

import strid
from strid.gui import (
    Project, ProjectError, ReadError, Step, check_data, read_file)
from strid.gui import _figures
from strid.gui._preprocess import process
from strid.gui._tables import write_table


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


class TestCommand(unittest.TestCase):
    def test_help_and_version(self):
        # Answered without the packages of the user interface
        import contextlib
        import io
        import strid.gui
        for option, text in (("--help", "usage: strid-gui"),
                             ("--version", strid.__version__)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(strid.gui.main([option]), 0)
            self.assertIn(text, out.getvalue())
        with self.assertRaises(SystemExit) as raised:
            strid.gui.main(["--unknown"])
        self.assertIn("Unknown option: --unknown", str(raised.exception))


class TestThreads(unittest.TestCase):
    def test_limit_threads(self):
        from unittest import mock
        from strid.gui import _threads
        names = _threads._VARIABLES
        libraries = _threads.find_libraries()
        before = [library.threads for library in libraries]

        def restore():
            for library, threads in zip(libraries, before):
                library.threads = threads
        self.addCleanup(restore)
        with mock.patch.dict(os.environ):
            for name in names:
                os.environ.pop(name, None)
            limit = _threads.find_default_threads()
            self.assertIn(limit, range(1, 9))
            self.assertEqual(_threads.limit_threads(),
                             limit if libraries else None)
            self.assertEqual([library.threads for library in libraries],
                             [min(limit, threads) for threads in before])
            # Never more than there are, and the choice of the user is kept
            for library in libraries:
                library.threads = 1
            _threads.limit_threads()
            self.assertEqual([library.threads for library in libraries],
                             [1]*len(libraries))
            restore()
            os.environ[names[0]] = "3"
            self.assertIsNone(_threads.limit_threads())
            self.assertEqual([library.threads for library in libraries],
                             before)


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
        steps = [Step("detrend"), Step("remove_spikes", limit=2.5),
                 Step("remove_spikes", limit=2., channels=[1]),
                 Step("filter", type="bandpass", low=1., high=20.),
                 Step("decimate", factor=2), Step("cut", start=1.)]
        expected, fs_expected = process(self.y, self.fs, steps)
        variables = {"y": self.y.copy(), "fs": self.fs, "np": np,
                     "strid": strid,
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


class TestStepNumber(unittest.TestCase):
    def test_number_of_a_broken_step(self):
        project = Project()
        project.add_recording("a", np.arange(200.).reshape(2, 100), 10.)
        project.add_step("a", "detrend")
        project.add_step("a", "filter")
        project.set_step("a", 0, enabled=False)
        # Its number in the list, also when others are switched off
        with self.assertRaisesRegex(ValueError, r"^Step 2 \(Lowpass \?"):
            project.recordings["a"].process()


class TestSpikes(unittest.TestCase):
    def test_warning_and_step(self):
        """One spike hides the modes, and the step brings them back"""
        y, fs, f_true = simulate(200.)
        y[1, 2000] = 1e6
        project = Project()
        recording = project.add_recording("a", y, fs)
        self.assertIn("Spikes: 1 sample is far from the samples around, in "
                      "ch2.", " ".join(recording.check()))
        project.add_identification("x", "a", method="plscf-psd",
                                   orders=range(5, 16))

        def find_errors():
            project.unpick_all("x")
            project.run("x")
            for f in f_true:
                try:
                    project.pick("x", order=15, f=f)
                except ProjectError:  # The pole is picked already
                    return np.inf
            return max(abs(f/m.f - 1) for f, m in zip(
                f_true, project.identifications["x"].picked))
        self.assertGreater(find_errors(), .1)
        project.add_step("a", "remove_spikes")
        self.assertEqual(recording.check(), [])
        self.assertLess(find_errors(), .02)
        project.set_step("a", 0, enabled=False)
        self.assertEqual(len(recording.check()), 1)
        project.set_step("a", 0, enabled=True, channels=[0, 2])
        self.assertEqual(len(recording.check()), 1)
        self.assertEqual(recording.process()[0][1].max(), 1e6)
        project.set_step("a", 0, channels=[1])
        self.assertEqual(recording.check(), [])
        self.assertLess(recording.process()[0][1].max(), 1e6)
        with self.assertRaisesRegex(ValueError, "from 0 to 4"):
            project.add_step("a", "remove_spikes", channels=[5])
            recording.process()
        project.remove_step("a", 1)
        project.set_step("a", 0, enabled=False)
        # The force from a hammer
        project.set_channel("a", "ch2", kind="input")
        self.assertEqual(recording.check(), [])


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

    def write(self, header, times=None, delimiter=",", decimal=".",
              footer="", encoding="utf-8", change=None):
        rows = []
        for i in range(200):
            row = ["{0:.8f}".format(x) for x in self.y[:, i]]
            if times is None:
                row.insert(0, "{0:.2f}".format(self.t[i]))
            row = [x.replace(".", decimal) for x in row]
            if times is not None:
                row.insert(0, times[i])
            rows.append(row)
        if change is not None:
            change(rows)
        path = self.path("file.csv")
        with open(path, "w", encoding=encoding) as file:
            file.write(header + "".join(
                delimiter.join(row) + "\n" for row in rows) + footer)
        return path

    def check(self, path, names=("a", "b", "c"), units=("", "", ""),
              warnings=0, **options):
        data = read_file(path, **dict(dict(time_column=0), **options))
        np.testing.assert_allclose(data.data, self.y, atol=1e-7)
        self.assertAlmostEqual(data.fs, 50.)
        self.assertEqual(data.names, list(names))
        self.assertEqual(data.units, list(units))
        self.assertEqual(len(data.warnings), warnings, data.warnings)
        return data

    def test_headers(self):
        units = ["m/s2", "m/s2", "g"]
        for header in (
                "a file, from a logger\nRate: 50 Hz\n\nt,a,b,c\n"
                "s,m/s2,m/s2,g\n", "t,a,b,c\n[s],[m/s2],[m/s2],[g]\n",
                "t [s],a [m/s2],b (m/s2),c [g]\n"):
            self.check(self.write(header), units=units)
        self.check(self.write("# from a logger\n# t a b c\n", None, " "))
        self.check(self.write("t [s] a [m/s2] b [m/s2] c [g]\n", None, " "),
                   units=units)
        self.check(self.write('t,"a, x",b,c\n'), names=["a, x", "b", "c"])
        # The names are not used when they do not fit the columns
        self.check(self.write("a,b,c,d,e,f\n"), names=["ch1", "ch2", "ch3"])
        self.check(self.write("t,a,b,c\n", encoding="utf-16"))
        self.check(self.write("t,a,b,c\n" + "\n"*300))

    def test_cells(self):
        def quote(rows):
            rows[:] = [['"{0}"'.format(x) for x in row] for row in rows]
        self.check(self.write('"t","a","b","c"\n', change=quote))
        self.check(self.write("t,a,b,c\n", decimal=",", change=quote))

        def separate(rows):
            rows[:] = [row + [""] for row in rows]
        self.check(self.write("t,a,b,c,\n", change=separate))
        self.check(self.write("t,a,b,c\n", change=separate))

        def add_status(rows):
            rows[:] = [row[:2] + ["OK"] + row[2:] for row in rows]
        data = self.check(self.write("t,a,status,b,c\n", change=add_status),
                          warnings=1)
        self.assertIn("status", data.warnings[0])
        # An unfinished row or text at the end
        for footer in ("4.0,0.1\n", "End of file\n", "4.0\n\nstop, x\n"):
            self.check(self.write("t,a,b,c\n", footer=footer), warnings=1)

        def add_text(rows):
            rows[1][2] = rows[100][3] = "OVER"
        data = read_file(self.write("t,a,b,c\n", change=add_text),
                         time_column=0)
        self.assertEqual(data.data.shape, (3, 200))
        self.assertEqual(data.names, ["a", "b", "c"])
        self.assertEqual(np.argwhere(np.isnan(data.data)).tolist(),
                         [[1, 1], [2, 100]])
        self.assertIn("2 values are text", data.warnings[0])

        def remove(rows):
            rows[100].pop()
        with self.assertRaisesRegex(ReadError, "line 102 has 3"):
            read_file(self.write("t,a,b,c\n", change=remove), time_column=0)

    def test_date_and_time(self):
        import datetime
        start = datetime.datetime(2024, 1, 31, 23, 59, 58)  # Past midnight
        times = [start + datetime.timedelta(seconds=float(t))
                 for t in self.t]
        for form in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S.%fZ",
                     "%d.%m.%Y %H:%M:%S,%f", "%m/%d/%Y %I:%M:%S.%f PM"):
            texts = [x.strftime(form) for x in (
                times if "PM" not in form else
                [x - datetime.timedelta(hours=3) for x in times])]
            self.check(self.write("t;a;b;c\n", texts, ";", ","))
            if "," not in form:
                self.check(self.write("t,a,b,c\n", texts))
        # The date in another column
        texts = [x.strftime("%Y-%m-%d %H:%M:%S.%f") for x in [
            x - datetime.timedelta(hours=3) for x in times]]
        path = self.write("d t a b c\n", texts, " ")
        self.check(path, time_column=1, warnings=1)

    def test_sampling_from_time(self):
        from strid.gui._readers import find_sampling
        t = np.arange(1000)/128.
        for digits in (2, 3, 6):
            fs, is_even = find_sampling(np.round(t, digits))
            self.assertAlmostEqual(fs, 128., delta=.1)
            self.assertTrue(is_even)
        for gap in (10, 500, 990):  # Missing samples
            fs, is_even = find_sampling(np.delete(t, gap))
            self.assertAlmostEqual(fs, 128.)
            self.assertFalse(is_even)
        for wrong in (t[::-1], np.zeros(9), np.array([0., np.nan, 2.])):
            with self.assertRaises(ReadError):
                find_sampling(wrong)

    def test_mat_with_structure(self):
        import scipy.io
        path = self.path("a.mat")
        scipy.io.savemat(path, {"data": {"acc": self.y.T, "fs": 50.,
                                         "name": "bridge"}})
        self.check(path, ["acc1", "acc2", "acc3"], time_column=None)
        self.check(path, ["acc1", "acc2", "acc3"], time_column=None,
                   variable="data.acc")
        # One array for each channel, and the time
        scipy.io.savemat(path, dict(zip("abct", [*self.y, self.t])))
        self.check(path, time_column=None)
        np.save(self.path("a.npy"), self.y + 1j)
        with self.assertRaisesRegex(ReadError, "complex"):
            read_file(self.path("a.npy"), fs=50.)

    def test_mat_of_version_73(self):
        """The arrays of these files are transposed, as MATLAB writes them"""
        try:
            import h5py
        except ImportError:
            self.skipTest("h5py is not installed")
        path = self.path("a.mat")
        # The first 512 bytes are a header, and the version is in it
        with h5py.File(path, "w", userblock_size=512) as fp:
            fp["data/acc"] = self.y  # One column for each channel in MATLAB
            fp["data/fs"] = np.array([[50.]])
            fp["name"] = np.array([[98, 114]], dtype="uint16")
            fp["name"].attrs["MATLAB_class"] = np.bytes_("char")
            fp["#refs#/a"] = np.zeros((9, 900))
        with open(path, "r+b") as fp:
            fp.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")
        self.check(path, ["acc1", "acc2", "acc3"], time_column=None)
        with self.assertRaisesRegex(ReadError, "it has: data.acc, data.fs$"):
            read_file(path, variable="acc")

    def test_excel_with_dates(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl is not installed")
        import datetime
        start = datetime.datetime(2024, 5, 1, 12)
        book = openpyxl.Workbook()
        sheet = book.active
        for row in (["Logger 1"], [], ["t", "a", "b", "c"],
                    ["s", "m/s2", "m/s2", "g"]):
            sheet.append(row)
        for i in range(200):
            sheet.append([start + datetime.timedelta(seconds=i/50),
                          *map(float, self.y[:, i])])
        sheet.append(["Mean", "=AVERAGE(B5:B204)"])
        path = self.path("a.xlsx")
        book.save(path)
        self.check(path, units=["m/s2", "m/s2", "g"], warnings=1)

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

    def test_wrong_values(self):
        """Values which can not be used give a message, not a result"""
        project = self.project
        nan, inf = float("nan"), float("inf")
        for function, arguments, values, text in (
                (project.add_recording, ("a", self.y, inf), {}, "positive"),
                (project.add_recording, ("a", self.y, nan), {}, "positive"),
                (project.set_channel, ("frame", 0), dict(
                    position=[nan, 0, 0]), "three values"),
                (project.set_channel, ("frame", 0), dict(
                    direction=[0, 0, 0]), "can not be zero"),
                (project.set_channel, ("frame", 0), dict(name=" "),
                 "needs a name"),
                (project.add_identification, ("b", "frame"), dict(
                    orders=[2.5]), "whole numbers"),
                (project.add_identification, ("b", "frame"), dict(
                    orders=[nan]), "whole numbers"),
                (project.set_tolerances, ("ssi",), dict(mac=inf),
                 "positive"),
                (project.pick, ("ssi",), dict(order=6, f=nan),
                 "must be a number")):
            with self.assertRaises(ValueError, msg=text) as raised:
                function(*arguments, **values)
            self.assertIn(text, str(raised.exception))
        self.assertEqual(self.project.identifications["ssi"].picked, [])
        # A step is checked when the data is processed
        recording = project.recordings["frame"]
        for kind, values, text in (
                ("filter", dict(type="lowpass", high=nan), "cut-off"),
                ("filter", dict(type="lowpass", high=3., order=0),
                 "1 or larger"),
                ("filter", dict(type="lowpass", high=3., order=2.5),
                 "whole number"),
                ("decimate", dict(factor=2.5), "whole number"),
                ("resample", dict(new_fs=inf), "positive"),
                ("cut", dict(start=nan), "must be numbers"),
                ("scale", dict(factor=nan), "must be a number"),
                ("scale", dict(factor=2., channels=[99]), "from 0 to 4")):
            project.add_step("frame", kind, **values)
            with self.assertRaises(ValueError, msg=kind) as raised:
                recording.process()
            self.assertIn(text, str(raised.exception))
            project.remove_step("frame", len(recording.steps) - 1)
        recording.process()
        # The block rows of a subspace method
        for rows, text in ((0, "1 or larger"), (2.5, "whole number"),
                           (10**6, "need more than 2000000 samples")):
            project.add_identification(
                "b", "frame", orders=[2, 4], block_rows=rows)
            with self.assertRaises(ValueError) as raised:
                project.run("b")
            self.assertIn(text, str(raised.exception))
            project.remove_identification("b")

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

    def test_damaged_project_file(self):
        """The message is for the user, also when the file is damaged"""
        import random
        path = os.path.join(self.folder.name, "damaged.strid")
        self.project.save(path)
        with open(path, "rb") as fp:
            data = fp.read()
        with zipfile.ZipFile(path) as fp:
            text = fp.read("project.json").decode()
        generator = random.Random(0)
        for i in range(150):
            changed = bytearray(data[:generator.randrange(len(data))]
                                if i % 3 == 0 else data)
            for _ in range(20):
                if changed:
                    changed[generator.randrange(len(changed))] = (
                        generator.randrange(256))
            with open(path, "wb") as fp:
                fp.write(changed)
            try:
                Project.open(path)
            except ProjectError:
                pass
        for change in (
                lambda x: [], lambda x: dict(x, recordings=[{}]),
                lambda x: dict(x, recordings=None),
                lambda x: dict(x, identifications="x")):
            with zipfile.ZipFile(path, "w") as fp:
                fp.writestr("project.json",
                            json.dumps(change(json.loads(text))))
            with self.assertRaises(ProjectError):
                Project.open(path)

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


class TestLineWidth(unittest.TestCase):
    def test_names_beside_points(self):
        from strid.gui._scene import place_names
        rng = np.random.default_rng(0)
        points = rng.uniform(0, 300, (60, 2))
        sizes = np.tile([40., 9.], (60, 1))
        places = place_names(points, sizes, 300., first=50)
        self.assertIsNotNone(places[50])
        boxes = np.array([[x, y - 9, x + 40, y] for x, y in filter(
            None, places)])
        self.assertTrue(10 < len(boxes) < 60)
        self.assertTrue(boxes[:, 0].min() >= 0 and boxes[:, 2].max() <= 300)
        for i, a in enumerate(boxes):
            for b in boxes[:i]:
                self.assertFalse((a[:2] < b[2:]).all()
                                 and (b[:2] < a[2:]).all())
        # All have a place when there is room
        points = np.c_[np.full(20, 10.), 20.*np.arange(1, 21)]
        self.assertNotIn(None, place_names(points, sizes[:20], 300.))
        # The first has its name also when the picture is too small
        self.assertEqual(place_names(points[:1], sizes, 20., 0), [(14., 17.)])
        self.assertEqual(place_names(points[:1], sizes, 20.), [None])
        self.assertEqual(place_names([], [], 20.), [])

    def test_dense_lines_are_thin(self):
        from strid.gui._scene import find_line_width
        def make_ladder(count):  # With 500 pixels from end to end
            y = np.linspace(0, 500, count)
            xy = np.vstack([np.c_[0*y, y], np.c_[0*y + 100, y]])
            i = np.arange(count - 1)
            return xy, np.vstack([
                np.c_[i, i+1], np.c_[i, i+1] + count,
                np.c_[np.arange(count), np.arange(count) + count]])
        sparse, dense, denser = (
            find_line_width(*make_ladder(n)) for n in (6, 250, 5000))
        self.assertEqual(sparse, 1.6)
        self.assertTrue(.5 < dense < 1.3)
        self.assertEqual(denser, .2)
        # The view along the lines, one point, and nothing
        xy, lines = make_ladder(6)
        self.assertEqual(find_line_width(xy*[0., 1.], lines), 1.6)
        self.assertEqual(find_line_width(xy*0., lines), 1.6)
        self.assertEqual(find_line_width(xy, lines[:0]), 1.6)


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

    def test_names_of_sensors_in_file(self):
        """Another program can write the channels in the file"""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "model.json")
        project = Project()
        project.add_recording("a", np.ones((6, 100)), 10., channels=[
            "a1", "a2", "a3", "a4", "a5", "load"])
        order = ["a5", "a4", "a3", "a2", "a1"]
        for names, expected in (
                (order, order), (["b"] + order[1:], ["b"] + order[1:]),
                (order[1:], None), ("a1", None), (None, None)):
            content = dict(make_spatial_model().to_dict(), channels=names)
            # Some programs write a mark (BOM) at the start of the file
            with open(path, "w", encoding="utf-8-sig") as file:
                json.dump(content, file)
            project.load_spatial_model(path)
            self.assertEqual(project.sensor_channels, expected)
        project.load_spatial_model(path, channels=order)
        self.assertEqual(project.sensor_channels, order)

        # They are kept in a file, also when it is read before the recording
        project.save_spatial_model(path)
        other = Project()
        other.load_spatial_model(path)
        self.assertEqual(other.sensor_channels, order)
        names = ["a1", "a2", "a3", "a4", "a5"]
        np.testing.assert_array_equal(
            other.to_sensors(np.arange(5.), names), [4., 3., 2., 1., 0.])
        with self.assertRaisesRegex(ProjectError, "Choose the channel"):
            other.to_sensors(np.arange(5.), ["b1", "b2", "b3", "b4", "b5"])
        strid.spatial.SpatialModel.load(path)
        with self.assertRaisesRegex(ProjectError, "no spatial model"):
            Project().save_spatial_model(path)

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
        # Two sensors at the same place move one point
        project.set_channel("frame", "ch5", position=[0., 0., 9.],
                            direction=[0., 0., 1.])
        scene = Scene.from_channels(channels)
        self.assertEqual(len(scene.points), 2)
        self.assertEqual([index for index, _, _ in scene.sensors], [0, 1, 1])
        scene.set_shape(np.array([9., 0., 9., 3., 4.]))
        moved = scene.find_points() - scene.points
        np.testing.assert_allclose(
            moved, np.array([[0., 0., 0.], [.75, 0., 1.]])*.1*scene.size)


class TestCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, cls.fs, cls.f_true = simulate(200.)
        frame = strid.utils.ShearFrame(5, 1e3, 1e6)
        cls.shapes = [frame.get_mode_shape(i) for i in range(1, 6)]

    def setUp(self):
        project = self.project = Project()
        project.add_recording("frame", self.y, self.fs)
        project.add_identification("ssi", "frame", orders=range(20, 31, 2))
        project.run("ssi")
        for f in self.f_true[:4]:
            project.pick("ssi", order=30, f=f)
        project.record()
        # The exact modes, without damping and in another order
        self.exact = [strid.Mode(2j*np.pi*f, shape) for f, shape in zip(
            self.f_true[::-1], self.shapes[::-1])]
        self.channels = ["ch{0}".format(i) for i in range(1, 6)]

    def test_compare(self):
        project = self.project
        project.add_reference("exact", self.exact, self.channels,
                              ["E5", "E4", "E3", "E2", "E1"])
        result = project.compare("ssi", "exact")
        self.assertEqual(result.mac.shape, (4, 5))
        self.assertEqual(result.pairs, [(0, 4), (1, 3), (2, 2), (3, 1)])
        picked = project.identifications["ssi"].picked
        for i, j in result.pairs:
            self.assertAlmostEqual(result.mac[i, j], strid.
                                   modal_assurance_criterion(
                picked[i].eigenvector, self.exact[j].eigenvector))
            self.assertGreater(result.mac[i, j], .98)
        row = result.rows[0]
        self.assertEqual(row[0], "Mode 1")
        self.assertEqual(row[2], "E1")
        self.assertAlmostEqual(row[1], picked[0].f)
        self.assertAlmostEqual(row[3], self.f_true[0])
        self.assertAlmostEqual(
            row[4], 100*(picked[0].f - self.f_true[0])/self.f_true[0])
        self.assertLess(abs(row[4]), 2.)
        self.assertAlmostEqual(row[5], 100*picked[0].xi)
        self.assertIsNone(row[6])
        self.assertIsNone(row[7])
        # The reference scaled to the identified mode
        scaled = result.find_scaled_reference(0, 4)
        np.testing.assert_allclose(scaled, result.shapes[0], atol=.1*np.abs(
            result.shapes[0]).max())
        self.assertEqual(project.compare("ssi", "exact", 2.).pairs, [])

    def test_channels(self):
        project = self.project
        # Other names, one sensor the other way and in another unit
        names = ["a", "b", "c", "d", "e"]
        modes = [strid.Mode(m.eigenvalue, m.eigenvector*[1, -1, 1, 1, 1000.])
                 for m in self.exact]
        project.add_reference("exact", modes, names)
        with self.assertRaises(ProjectError):
            project.compare("ssi", "exact")
        for name, target in zip(names, self.channels):
            project.set_reference_channel("exact", name, target)
        self.assertLess(project.compare("ssi", "exact").mac.max(), .9)
        project.set_reference_channel("exact", "b", sign=-1)
        project.set_reference_channel("exact", "e", scale=.001)
        result = project.compare("ssi", "exact")
        self.assertEqual(result.pairs, [(0, 4), (1, 3), (2, 2), (3, 1)])
        self.assertGreater(min(result.mac[i, j] for i, j in result.pairs),
                           .98)
        # Without one of the channels
        project.set_reference_channel("exact", "c", "")
        result = project.compare("ssi", "exact")
        self.assertEqual(result.channels, [
            ("ch1", "a"), ("ch2", "b"), ("ch4", "d"), ("ch5", "e")])
        self.assertEqual(result.shapes.shape, (4, 4))
        with self.assertRaises(ProjectError):
            project.set_reference_channel("exact", "x", "ch1")
        with self.assertRaises(ProjectError):
            project.set_reference_channel("exact", "a", sign=2)
        project.set_reference_channel("exact", "a", "ch2")
        with self.assertRaises(ProjectError):
            project.compare("ssi", "exact")

    def test_files_and_history(self):
        project = self.project
        with tempfile.TemporaryDirectory() as folder:
            for name in ("exact.json", "exact.csv"):
                path = os.path.join(folder, name)
                strid.save_modes(path, self.exact, self.channels)
                reference = project.load_reference(path)
                self.assertEqual(reference.name, name.split(".")[0] + (
                    "-2" if name.endswith("csv") else ""))
                np.testing.assert_allclose(
                    [m.f for m in reference.modes], self.f_true[::-1])
            project.record()
            self.assertEqual(project.undo_label,
                             "Add reference exact and 1 more")
            project.set_reference_channel("exact", "ch1", sign=-1)
            path = os.path.join(folder, "a.strid")
            project.save(path)
            other = Project.open(path)
            self.assertEqual(list(other.references), ["exact", "exact-2"])
            self.assertEqual(other.references["exact"].mapping["ch1"]["sign"],
                             -1)
            np.testing.assert_allclose(
                other.compare("ssi", "exact").mac,
                project.compare("ssi", "exact").mac)
            project.undo()
            self.assertEqual(
                project.references["exact"].mapping["ch1"]["sign"], 1)
            project.remove_reference("exact-2")
            self.assertEqual(list(project.references), ["exact"])
            with self.assertRaises(ProjectError):
                project.load_reference(path)
            # The picked modes are saved with their scaled shapes
            path = os.path.join(folder, "picked.csv")
            project.save_modes("ssi", path)
            modes, channels, names = strid.load_modes(path)
            self.assertEqual(channels, self.channels)
            self.assertEqual(names, ["Mode 1", "Mode 2", "Mode 3", "Mode 4"])
            picked = project.identifications["ssi"].picked
            np.testing.assert_allclose([m.f for m in modes],
                                       [m.f for m in picked])
            np.testing.assert_allclose([m.xi for m in modes],
                                       [m.xi for m in picked])
            np.testing.assert_allclose(
                modes[1].eigenvector, project.find_shape("ssi", "Mode 2")[0])

    def test_two_identifications(self):
        project = self.project
        project.add_identification("other", "frame", method="ssi-data",
                                   orders=range(20, 31, 2), block_rows=15)
        project.run("other")
        for f in self.f_true[:3]:
            project.pick("other", order=30, f=f)
        result = project.compare("ssi", "other")
        self.assertEqual(result.pairs, [(0, 0), (1, 1), (2, 2)])
        self.assertGreater(min(result.mac[i, i] for i in range(3)), .99)
        self.assertIsNotNone(result.rows[0][7])
        with self.assertRaises(ProjectError):
            project.compare("ssi", "none")
        with self.assertRaises(ProjectError):
            project.add_reference("other", self.exact, self.channels)


class TestScript(unittest.TestCase):
    def test_script(self):
        """The exported script gives the same modes as the project"""
        rng = np.random.default_rng(3)
        frame = strid.utils.ShearFrame(5, 1e3, 1e6)
        w = np.array([frame.get_natural_frequency(i) for i in range(1, 6)])
        frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
        fs, f_true = 30., strid.w2f(w)
        t = np.arange(0., 300., 1/fs)
        u = rng.normal(size=(frame.n, t.size))
        y, _, _ = frame.simulate(t, u)
        y += .05*y.std()*rng.normal(size=y.shape)
        project = Project()
        project.add_recording("Frame 1", np.vstack([y, u]), fs)
        project.set_channels(
            "Frame 1", ["ch{0}".format(i) for i in range(6, 11)],
            kind="input")
        project.set_channel("Frame 1", "ch2", enabled=False)
        project.add_step("Frame 1", "detrend")
        project.add_step("Frame 1", "filter", type="bandpass", low=.3,
                         high=12.)
        project.add_step("Frame 1", "filter", type="lowpass", high=13.,
                         zero_phase=False)
        project.add_step("Frame 1", "cut", start=2., stop=280.)
        project.add_step("Frame 1", "scale", factor=2., channels=[0, 3])
        project.add_step("Frame 1", "scale", factor=.5)
        project.add_step("Frame 1", "resample", new_fs=27.)
        project.add_step("Frame 1", "detrend", type="constant")
        project.add_step("Frame 1", "decimate", factor=3)
        project.set_step("Frame 1", 8, enabled=False)
        project.add_step("Frame 1", "integrate")
        project.add_step("Frame 1", "differentiate")
        project.add_identification(
            "ssi", "Frame 1", orders=range(10, 31, 2), block_rows=25,
            references=["ch1", "ch5"])
        project.add_identification(
            "data 2", "Frame 1", method="ssi-data", orders=[20, 30])
        project.add_identification(
            "psd", "Frame 1", method="plscf-psd", orders=range(5, 16),
            nfft=1024)
        project.add_identification(
            "csi", "Frame 1", method="csi", orders=[20, 24])
        project.add_identification(
            "frf", "Frame 1", method="plscf-frf", orders=range(6, 11),
            nperseg=1024)
        for name, order in (("ssi", 30), ("data 2", 30), ("psd", 15),
                            ("csi", 24), ("frf", 10)):
            project.run(name)
            for f in f_true[1:4]:
                project.pick(name, order=order, f=f)
        project.set_normalization("dof", "ch3")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "session.py")
            project.save_script(path)
            self.assertTrue(os.path.exists(
                os.path.join(folder, "session_data.npz")))
            with open(path, encoding="utf-8") as fp:
                text = fp.read()
            self.assertNotIn("strid.gui", text)
            self.assertNotIn("project", text)
            values = {"__file__": path}
            output = io.StringIO()
            with contextlib.redirect_stdout(output), np.errstate(all="ignore"):
                exec(compile(text, path, "exec"), values)
        self.assertIn("Mode 2", output.getvalue())
        for name, key in (("ssi", "ssi"), ("data 2", "data_2"),
                          ("psd", "psd"), ("csi", "csi"), ("frf", "frf")):
            item = project.identifications[name]
            modes = values[key + "_modes"]
            self.assertEqual(len(modes), 3)
            self.assertEqual(values[key + "_names"],
                             [x.name for x in item.picked])
            for mode, picked in zip(modes, item.picked):
                self.assertEqual(mode.eigenvalue, picked.eigenvalue)
                np.testing.assert_array_equal(
                    mode.eigenvector,
                    project.find_shape(name, picked.name)[0])


class TestFigureLabels(unittest.TestCase):
    def test_modes_close_to_each_other(self):
        """The names of picked modes are not on top of each other"""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        figure = Figure((8, 5), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        axes.set_xlim(0., 25.)
        axes.set_ylim(0., 80.)
        labels = [axes.annotate("Mode {0}".format(i), (f, 60.), (0, 8),
                                textcoords="offset points", ha="center",
                                zorder=5)
                  for i, f in enumerate((6.4, 3.1, 3.2, 3.3, 6.9))]
        axes.add_artist(_figures._LabelPlacer(labels))
        canvas.draw()
        boxes = [label.get_window_extent() for label in labels]
        for i, box in enumerate(boxes):
            self.assertFalse(any(box.overlaps(x) for x in boxes[:i]))
        # There is room for all of them above the points after a zoom
        axes.set_xlim(3., 3.4)
        canvas.draw()
        self.assertEqual([label.get_position()[1] for label in labels[1:4]],
                         [8, 8, 8])

    def test_long_names(self):
        """Long names are shortened in the figures, but not in the tables"""
        from matplotlib.figure import Figure
        self.assertEqual(_figures.shorten("ch1", 10.), "ch1")
        text = _figures.shorten("acceleration of sensor 12 y", 65.)
        self.assertEqual(text, "accele…or 12 y")
        names = ["acceleration of sensor {0} in y".format(i)
                 for i in (1, 2, 10, 11, 12)]
        figure = Figure((3.5, 3.))
        plot = _figures.draw_complexity(figure, np.ones(5), names)
        shown = [x.get_text() for x in figure.axes[1].get_xticklabels()]
        self.assertEqual(shown, ["…1…", "…2…", "…10…", "…11…", "…12…"])
        self.assertEqual(_figures.shorten_names(["a b", "a b"], 90.),
                         ["a b", "a b"])
        self.assertEqual(len(_figures.shorten_names([names[0]]*2, 65.)), 2)
        self.assertEqual([row[0] for row in plot.table[1]], names)

    def test_names_of_many_channels(self):
        from matplotlib.figure import Figure
        figure = Figure((5, 4))
        names = ["ch{0}".format(i+1) for i in range(35)]
        _figures.draw_complexity(figure, np.ones(35), names)
        shown = [x.get_text() for x in figure.axes[1].get_xticklabels()]
        self.assertEqual(shown, names[::2])  # Room for 18 names


class TestComplexityLabels(unittest.TestCase):
    def test_labels(self):
        """No names on top of each other in the complexity plot"""
        shape = np.array([.76, 1., .97, -.28, -.92, 0.])
        labels, rotation = _figures._find_labels(shape + 0j)
        self.assertEqual(sorted(labels), [0, 1, 3, 4, 5])
        self.assertEqual(rotation, 60.)
        self.assertEqual(_figures._find_labels(1j*shape), (labels, 0.))
        self.assertEqual(len(_figures._find_labels(np.zeros(3))[0]), 3)


class TestCompression(unittest.TestCase):
    def test_compression(self):
        """Only arrays which become smaller are compressed"""
        y = np.random.default_rng(0).normal(size=(2, 50000))
        project = Project()
        project.add_recording("noise", y, 50.)
        project.add_recording("counts", np.round(10*y), 50.)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.strid")
            project.save(path)
            with zipfile.ZipFile(path) as file:
                kinds = sorted(x.compress_type for x in file.infolist()
                               if x.filename.startswith("arrays/"))
            self.assertEqual(kinds, [zipfile.ZIP_STORED,
                                     zipfile.ZIP_DEFLATED])
            opened = Project.open(path)
            for name, item in project.recordings.items():
                np.testing.assert_array_equal(
                    opened.recordings[name].data, item.data)


class TestInputs(unittest.TestCase):
    def test_messages(self):
        """What is wrong with the inputs or the segments"""
        y = np.random.default_rng(0).normal(size=(5, 1500))
        equal = y.copy()
        equal[1] = equal[0]
        constant = y.copy()
        constant[0] = 0.
        for data, values, text in (
                (y, dict(nperseg=1024), "shorter segments"),
                (y, dict(nperseg=1), "8 or more"),
                (y, dict(nperseg=100, estimator="H2"), "Use H1"),
                (constant, dict(nperseg=100), "constant"),
                (equal, dict(nperseg=100), "some of them are equal")):
            project = Project()
            project.add_recording("a", data, 50.)
            for channel in (0, 1):
                project.set_channel("a", channel, kind="input")
            project.add_identification(
                "frf", "a", method="plscf-frf", orders=[4], **values)
            with self.assertRaisesRegex(ValueError, text):
                project.run("frf")
        project.add_identification(
            "psd", "a", method="plscf-psd", orders=[4], nfft=1)
        with self.assertRaisesRegex(ValueError, "8 or more"):
            project.run("psd")

    def run_method(self, y, method, references=None, inputs=0, **values):
        project = Project()
        project.add_recording("a", y, 30.)
        for channel in range(inputs):
            project.set_channel("a", channel, kind="input")
        project.add_identification(
            "x", "a", method=method, orders=[4, 20], references=references,
            **values)
        return project.run("x")

    def test_bad_channels(self):
        """Dead and equal channels are named in the message"""
        y = np.random.default_rng(0).normal(size=(7, 1500))
        dead = y.copy()
        dead[3] = 9.81
        for method, inputs in (("csi", 2), ("plscf-psd", 0)):
            with self.assertRaisesRegex(ValueError, "constant channel: ch4"):
                self.run_method(dead, method, inputs=inputs)
            # As the message says
            self.run_method(dead, method, ["ch5", "ch6"], inputs)
        for method in ("ssi-cov", "ssi-data"):
            zero = dead - dead.mean(axis=1, keepdims=True)
            for vector in self.run_method(zero, method).eigenvectors:
                self.assertLess(abs(vector[3]), 1e-6*abs(vector).max())
            with self.assertRaisesRegex(ValueError, "nothing to identify"):
                self.run_method(dead, method, ["ch4"])
        equal = np.vstack([y[:3], -2*y[:1]])
        # The rounding decides if the matrix is singular, which is not the
        # same on all processors
        with mock.patch.object(strid.PolyReferenceLSCF, "perform",
                               side_effect=np.linalg.LinAlgError("Singular")):
            with self.assertRaisesRegex(ValueError, "ch1 and ch4 are equal"):
                self.run_method(equal, "plscf-psd")
            with self.assertRaisesRegex(ValueError, "failed .Singular"):
                self.run_method(y, "plscf-psd")

    def test_short_recording(self):
        """The shortest recording is the one which the message says"""
        y = np.random.default_rng(0).normal(size=(7, 1500))
        for method, inputs in (("ssi-data", 0), ("csi", 2)):
            for references in (None, ["ch3", "ch4"]):
                values = dict(references=references, inputs=inputs,
                              block_rows=10)
                with self.assertRaisesRegex(
                        ValueError, "need at least") as context:
                    self.run_method(y[:, :40], method, **values)
                size = int(str(context.exception).split("at least ")[1]
                           .split()[0])
                self.run_method(y[:, :size], method, **values)
                with self.assertRaisesRegex(ValueError, "need at least"):
                    self.run_method(y[:, :size-1], method, **values)

    def test_one_channel(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = self.run_method(simulate()[0][:1], "ssi-cov")
            for mode in result.modes[20]:
                self.assertEqual(mode.mpc, 1.)


class TestScriptNames(unittest.TestCase):
    def test_names_and_failed_identification(self):
        """Names can have any characters, and not all is identified"""
        y, fs, f_true = simulate(100.)
        project = Project()
        for name in ("file", 'a "b"\nx = 1/0', "m\u00b2", "back\\slash"):
            project.add_recording(name, y, fs)
            project.set_channel(name, 0, name='"""\n' + name)
            project.add_identification(name, name, orders=[10], block_rows=20)
            project.run(name)
            project.pick(name, 10, float(f_true[0]), name)
        project.add_identification("not run", "file", orders=[400])
        project.set_normalization("dof", "ch2")
        project.set_channel("file", "ch2", enabled=False)  # It is outdated
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, '1 b.py')
            project.save_script(path)
            with open(path, encoding="utf-8") as fp:
                text = fp.read()
            values = {"__file__": path}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(text, path, "exec"), values)
        self.assertIn("Identification not run has not been run", text)
        self.assertIn("The data or the settings were changed", text)
        self.assertIn("The mode shapes are not scaled, ch2 is not", text)
        found = [key for key in values if key.endswith("_modes")
                 and isinstance(values[key], list)]
        self.assertEqual(len(found), 4)
        for name in ("m\u00b2", "back\\slash"):
            key, = [k for k in values if k.endswith("_names")
                    and values[k] == [name]]
            np.testing.assert_array_equal(
                values[key.replace("_names", "_modes")][0].eigenvector,
                project.find_shape(name, name)[0])

    def test_failed_commands_change_nothing(self):
        project = Project()
        project.add_recording("a", np.arange(200.).reshape(2, 100), 10.)
        project.add_reference("ref", [strid.Mode(1j, np.ones(2))],
                              ["ch1", "ch2"])
        project.record()
        for values in (dict(sign=3), dict(scale=0.), dict(scale=np.inf)):
            with self.assertRaises(ProjectError):
                project.set_reference_channel(
                    "ref", "ch1", target="x", **values)
        self.assertFalse(project.record())
        for channel in (5, "x"):
            with self.assertRaisesRegex(ValueError, "^There is no channel"):
                project.set_channel("a", channel, unit="g")


class TestSuggest(unittest.TestCase):
    def test_variation(self):
        """The same mode in the other model orders, among the stable poles"""
        y, fs, f_true = simulate(120.)
        project = Project()
        project.add_recording("frame", y, fs)
        project.add_identification("ssi", "frame", orders=range(4, 31, 2))
        item = project.identifications["ssi"]
        project.run("ssi")
        mode = project.pick("ssi", 20, float(f_true[0])).mode
        with np.errstate(divide="ignore", invalid="ignore"):
            stable = strid.find_stable_modes(
                strid.filter_modes(item.result.modes))
        expected = strid.find_similar_modes(stable, mode)
        self.assertGreater(len(expected), 5)
        self.assertEqual(item.find_variation(mode),
                         [x for _, x in expected])
        # Stricter criteria leave fewer poles
        project.set_tolerances("ssi", xi=1e-4)
        self.assertLess(len(item.find_variation(mode)), len(expected))

    def test_suggest_modes(self):
        y, fs, f_true = simulate(300.)
        project = Project()
        project.add_recording("frame", y, fs)
        project.add_identification("ssi", "frame", orders=range(2, 41, 2))
        with self.assertRaises(ProjectError):
            project.suggest_modes("ssi")
        project.run("ssi")
        suggestions = project.suggest_modes("ssi")
        self.assertEqual(len(suggestions), 5)
        np.testing.assert_allclose(
            [mode.f for _, mode, _ in suggestions], f_true, rtol=.02)
        item = project.identifications["ssi"]
        for order, mode, count in suggestions:
            self.assertIn(mode, item.result.modes[order])
            self.assertGreater(count, 6)
        self.assertEqual(item.picked, [])
        # A mode which is picked is not suggested again
        project.pick("ssi", 30, f_true[1])
        self.assertEqual(len(project.suggest_modes("ssi")), 4)
        project.record()
        picked = project.pick_suggested("ssi")
        self.assertEqual(len(picked), 4)
        self.assertEqual(len(item.picked), 5)
        self.assertEqual(project.suggest_modes("ssi"), [])
        project.record()
        self.assertEqual(project.undo_label, "Pick 4 suggested modes in ssi")
        project.undo()
        self.assertEqual(len(project.identifications["ssi"].picked), 1)
        # Stricter demands give fewer suggestions
        self.assertLess(len(project.suggest_modes("ssi", min_share=.99)), 4)
        # A picked pole which is not stable is the same mode as its column
        project.unpick_all("ssi")
        modes, levels = item.find_poles()
        order, mode = next(
            (order, mode) for order in sorted(modes)
            for mode, level in zip(modes[order], levels[order])
            if level < 3 and abs(mode.f - f_true[0]) < .02*f_true[0])
        project.pick("ssi", order, mode.f)
        suggestions = project.suggest_modes("ssi")
        self.assertEqual(len(suggestions), 4)
        self.assertGreater(min(x.f for _, x, _ in suggestions), 2.)


class TestConfig(unittest.TestCase):
    """The settings files, which can be changed by hand"""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.join(folder.name, "not made yet")

    def write(self, text, name="config.toml"):
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, name), "wb") as fp:
            fp.write(text)

    def test_save_and_read(self):
        from strid.gui._config import Config, DEFAULTS
        config = Config(self.folder)
        self.assertEqual(config.settings, DEFAULTS)
        config.settings["log"]["folder"] = 'C:\\ø "x"\n\t\x7f\u2028'
        config.settings["stability"]["mac"] = 1e-05
        config.settings["data"]["embed"] = False
        self.assertTrue(config.save_settings())
        other = Config(self.folder)
        self.assertEqual(other.settings, config.settings)
        self.assertEqual(other.problems, [])
        self.assertEqual(os.listdir(self.folder), ["config.toml"])
        # Nothing is written without a folder
        self.assertFalse(Config().save_settings())

    def test_wrong_values(self):
        from strid.gui._config import Config, DEFAULTS
        self.write(b"""[spectra]
nperseg = 0
background = "Red"
[identification]
method = "magic"
last_order = 40
block_rows = 2.5
[stability]
frequency = 2
damping = nan
mac = -1.0
[unknown]
x = 1
[data]
embed = "yes"
""")
        config = Config(self.folder)
        expected = {key: dict(x) for key, x in DEFAULTS.items()}
        expected["identification"]["last_order"] = 40
        expected["stability"]["frequency"] = 2.
        self.assertEqual(config.settings, expected)
        self.assertEqual(len(config.problems), 7)
        self.assertIn("spectra.nperseg in config.toml", config.problems[0])
        # The file is kept beside the new one, for the user to correct
        config.save_settings()
        self.assertEqual(sorted(os.listdir(self.folder)),
                         ["config.toml", "config.toml.old"])
        self.assertEqual(Config(self.folder).problems, [])
        self.assertEqual(Config(self.folder)._others, {"unknown": {"x": 1}})

    def test_damaged_files(self):
        from strid.gui._config import Config, DEFAULTS, STATE
        for text in (b"[spectra\nnperseg", b"\xff\xfe\x00", b"spectra = 3",
                     b"\x00"*100):
            self.write(text)
            self.write(text, "state.toml")
            config = Config(self.folder)
            self.assertEqual(config.settings, DEFAULTS)
            self.assertEqual(config.state, STATE)
            self.assertEqual(len(config.problems), 2)

    def test_recent_files(self):
        from strid.gui._config import Config, MAX_RECENT
        os.makedirs(self.folder)
        paths = [os.path.join(self.folder, "{0}.strid".format(i))
                 for i in range(MAX_RECENT + 2)]
        first, second = Config(self.folder), Config(self.folder)
        for path in paths:
            open(path, "w").close()
            first.add_recent(path)
        self.assertEqual(first.find_recent(), paths[:1:-1])
        # Another window keeps the files of the first
        second.add_recent(paths[5])
        self.assertEqual(second.find_recent()[:2], [paths[5], paths[-1]])
        self.assertEqual(len(second.find_recent()), MAX_RECENT)
        os.remove(paths[5])
        self.assertNotIn(paths[5], second.find_recent())

    def test_names_of_methods(self):
        from strid.gui._config import METHOD_NAMES
        from strid.gui._identify import METHODS
        self.assertEqual(sorted(METHOD_NAMES), sorted(METHODS))


class TestProgramLog(unittest.TestCase):
    def test_log(self):
        import logging
        import sys
        from strid.gui._program_log import ProgramLog
        hook, shown = sys.excepthook, []
        with tempfile.TemporaryDirectory() as folder:
            log = ProgramLog(os.path.join(folder, "log"), "WARNING")
            self.addCleanup(log.close)
            logging.getLogger("strid.gui.x").info("not important")
            logging.getLogger("strid.gui.x").warning("important")
            log.on_error = shown.append
            sys.excepthook = lambda *args: None  # Keep the output clean
            log.catch_errors()
            try:
                raise ZeroDivisionError("here")
            except ZeroDivisionError:
                sys.excepthook(*sys.exc_info())
            with open(log.path, encoding="utf-8") as fp:
                text = fp.read()
            log.close()
            sys.excepthook = hook
            self.assertNotIn("not important", text)
            self.assertIn("important", text)
            self.assertIn("ZeroDivisionError: here", text)
            self.assertIn("Show log: ZeroDivisionError: here", shown[0])
            # A folder which can not be made
            path = os.path.join(folder, "file")
            open(path, "w").close()
            log = ProgramLog(os.path.join(path, "log"))
            self.assertIn("can not be written", log.problem)
            self.assertIsNone(log.path)


class TestTracking(unittest.TestCase):
    def test_many_recordings(self):
        """The same identification of several recordings, and its modes"""
        project = Project()
        f_true = []
        for number, stiffness in enumerate((1e6, .96e6, .92e6)):
            rng = np.random.default_rng(number)
            frame = strid.utils.ShearFrame(5, 1e3, stiffness)
            w = np.array([frame.get_natural_frequency(i)
                          for i in range(1, 6)])
            frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
            t = np.arange(0., 200., 1/30.)
            y, _, _ = frame.simulate(t, rng.normal(size=(5, t.size)))
            project.add_recording("day {0}".format(number + 1), y, 30.)
            f_true.append(strid.w2f(w))
        f_true = np.array(f_true).T
        project.add_identification("ssi", "day 1", orders=range(10, 31, 2),
                                   block_rows=25)
        project.set_tolerances("ssi", f=.02)
        names = project.copy_identification("ssi")
        self.assertEqual(names, ["ssi, day 2", "ssi, day 3"])
        copy = project.identifications["ssi, day 3"]
        self.assertEqual(copy.recording, "day 3")
        self.assertEqual(copy.orders, list(range(10, 31, 2)))
        self.assertEqual(copy.parameters["block_rows"], 25)
        self.assertEqual(copy.tolerances["f"], .02)
        self.assertEqual(project.copy_identification("ssi", ["day 2"]),
                         ["ssi, day 2-2"])
        project.remove_identification("ssi, day 2-2")
        with self.assertRaises(ProjectError):
            project.pick_same("ssi")
        # The others are not run yet, which is told
        project.run("ssi")
        project.pick("ssi", 30, f_true[0, 0])
        with self.assertRaisesRegex(ProjectError, "Run the other"):
            project.pick_same("ssi")
        project.unpick("ssi", "Mode 1")
        for name in project.identifications:
            project.run(name)
        for f in f_true[:4, 0]:
            project.pick("ssi", 30, f)
        project.rename_mode("ssi", "Mode 1", "First bending")
        counts = project.pick_same("ssi")
        self.assertEqual(counts, {"ssi, day 2": 4, "ssi, day 3": 4})
        self.assertEqual(
            [x.name for x in copy.picked],
            ["First bending", "Mode 2", "Mode 3", "Mode 4"])
        # Nothing more the second time
        self.assertEqual(project.pick_same("ssi"),
                         {"ssi, day 2": 0, "ssi, day 3": 0})
        tracking = project.track_modes()
        self.assertEqual(tracking.names, ["ssi", "ssi, day 2", "ssi, day 3"])
        self.assertEqual(tracking.modes, ["First bending", "Mode 2",
                                          "Mode 3", "Mode 4"])
        np.testing.assert_allclose(tracking.f, f_true[:4], rtol=.02)
        self.assertTrue((np.diff(tracking.f, axis=1) < 0).all())
        self.assertTrue((tracking.mac > .95).all())
        np.testing.assert_allclose(tracking.mac[:, 0], 1.)
        headers, rows = tracking.table
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[1][:2], ("First bending", "ssi, day 2"))
        headers, rows = tracking.summary
        self.assertEqual(rows[0][:2], ("First bending", 3))
        self.assertAlmostEqual(rows[0][2], tracking.f[0].mean())
        # A mode which is missing in one identification
        project.unpick("ssi, day 2", "Mode 3")
        tracking = project.track_modes()
        self.assertTrue(np.isnan(tracking.f[2, 1]))
        self.assertEqual(tracking.summary[1][2][1], 2)
        self.assertEqual(len(tracking.table[1]), 11)
        # Nothing is changed when it fails
        project.record()
        project.add_recording("few", np.zeros((2, 100)), 30.)
        project.identifications["ssi"].references = ["ch1", "ch5"]
        count = len(project.identifications)
        with self.assertRaises(ProjectError) as context:
            project.copy_identification("ssi", ["day 2", "few"])
        self.assertIn("do not fit the recording few", str(context.exception))
        self.assertEqual(len(project.identifications), count)
        project.identifications["ssi"].references = None
        project.add_identification("not run", "day 2")
        project.unpick_all("ssi, day 2")
        with self.assertRaises(ProjectError):
            project.pick_same("ssi", ["ssi, day 2", "not run"])
        self.assertEqual(project.identifications["ssi, day 2"].picked, [])
        project.pick_same("ssi", ["ssi, day 2"])
        # Modes which were picked with other channels
        project.set_channel("day 1", "ch1", enabled=False)
        project.run("ssi")
        with self.assertRaises(ProjectError) as context:
            project.pick_same("ssi")
        self.assertIn("Pick them again", str(context.exception))
        project.set_channel("day 1", "ch1", enabled=True)
        project.run("ssi")
        # A demand which no pole satisfies
        project.unpick_all("ssi, day 3")
        self.assertEqual(project.pick_same(
            "ssi", ["ssi, day 3"], max_difference=1e-6), {"ssi, day 3": 0})


def simulate_decay():
    """A frame which is loaded for 20 s and then left to itself"""
    rng = np.random.default_rng(3)
    frame = strid.utils.ShearFrame(3, 1e3, 1e6)
    w = np.array([frame.get_natural_frequency(i) for i in (1, 2, 3)])
    frame.set_rayleigh_damping_matrix(w[[0, 2]], [.02, .02])
    fs = 50.
    t = np.arange(0., 60., 1/fs)
    load = rng.normal(size=(3, t.size))
    load[:, t >= 20.] = 0.
    y = frame.simulate(t, load)[0]
    return y, fs, strid.w2f(w)


def simulate_parts(duration=160.):
    """A frame of 8 storeys which is measured by 4 sensors, three times

    The sensors at storeys 4 and 8 stay, and the two others are moved.
    """
    rng = np.random.default_rng(7)
    frame = strid.utils.ShearFrame(8, 1e3, 1e6)
    w = np.array([frame.get_natural_frequency(i) for i in range(1, 9)])
    frame.set_rayleigh_damping_matrix(w[[0, 4]], [.01, .01])
    fs = 25.
    t = np.arange(0., duration, 1/fs)
    parts = []
    for scale, storeys in ((1., [4, 8, 1, 2]), (-3., [3, 4, 5, 8]),
                           (.4, [8, 6, 7, 4])):
        acc = frame.simulate(t, rng.normal(size=(8, t.size)))[0]
        y = acc + .02*acc.std()*rng.normal(size=acc.shape)
        parts.append((storeys, scale*y[[i - 1 for i in storeys]]))
    shapes = np.array([frame.get_mode_shape(i) for i in range(1, 9)])
    return parts, fs, strid.w2f(w), shapes


def make_parts_project():
    """A project where the first three modes are picked in each part"""
    parts, fs, f_true, _ = simulate_parts()
    project = Project()
    for number, (storeys, y) in enumerate(parts, 1):
        name = "part {0}".format(number)
        project.add_recording(name, y, fs, ["s{0}".format(i)
                                            for i in storeys])
        for i in storeys:
            project.set_channel(name, "s{0}".format(i),
                                position=(0., 0., 3.*i), direction=(1, 0, 0))
        project.add_identification(name + " ssi", name,
                                   orders=range(22, 31, 2), block_rows=20)
        project.run(name + " ssi")
    for f in f_true[:3]:
        project.pick("part 1 ssi", order=30, f=f)
    project.pick_same("part 1 ssi")
    return project


class TestMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = make_parts_project()
        _, _, cls.f_true, cls.shapes = simulate_parts(1.)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        path = os.path.join(self.folder.name, "a.strid")
        self.base.save_copy(path)
        self.project = Project.open(path)

    def test_merge(self):
        project = self.project
        reference = project.merge_modes()
        self.assertEqual(reference.names, ["Mode 1", "Mode 2", "Mode 3"])
        self.assertEqual(sorted(reference.channels),
                         ["s{0}".format(i) for i in range(1, 9)])
        rows = [int(x[1:]) - 1 for x in reference.channels]
        for number in range(3):
            mode = reference.modes[number]
            self.assertAlmostEqual(mode.f/self.f_true[number], 1., 2)
            self.assertGreater(strid.modal_assurance_criterion(
                mode.eigenvector, self.shapes[number][rows]), .998)
        # Shown, compared and saved as other modes
        shape, channels = project.find_shape("Merged modes", "Mode 2")
        self.assertAlmostEqual(np.abs(shape).max(), 1.)
        _, _, sensors = project.find_picked("Merged modes")
        self.assertEqual([x.name for x in sensors], channels)
        comparison = project.compare("part 2 ssi", "Merged modes")
        self.assertGreater(min(row[-1] for row in comparison.rows), .998)
        path = os.path.join(self.folder.name, "modes.json")
        project.save_modes("Merged modes", path)
        self.assertEqual(strid.load_modes(path)[1], reference.channels)
        # Kept in the file, replaced and undone
        project.record()
        project.save(os.path.join(self.folder.name, "b.strid"))
        other = Project.open(os.path.join(self.folder.name, "b.strid"))
        self.assertEqual(other.references["Merged modes"].parts,
                         reference.parts)
        # An identification which is made again, and is not run
        project.record()
        project.remove_identification("part 1 ssi")
        project.add_identification("part 1 ssi", "part 1")
        self.assertTrue(project.is_outdated("Merged modes"))
        with self.assertRaisesRegex(ProjectError, "has not been run"):
            project.merge_modes(names=["part 1 ssi", "part 3 ssi"])
        project.undo()
        project.merge_modes(names=["part 1 ssi", "part 3 ssi"])
        project.record()
        project.set_normalization("unit")
        project.record()
        history = project.history
        project.undo()
        project.record()  # Nothing is changed by saving and reading
        self.assertEqual(project.history, history[1:])
        self.assertEqual(len(project.references["Merged modes"].channels), 6)
        project.undo()
        self.assertEqual(len(project.references["Merged modes"].channels), 8)

    def test_same_at_references(self):
        """Modes which look the same at the references are told apart"""
        from strid.gui._project import _match_poles
        from strid.gui._report import make_report
        shapes = [[1., 1.], [1., -1.], [1., 1.02], [1., -.3]]
        f, change = np.array([1., 2., 2.1, 3.]), .95
        # A second pole which has a higher MAC, but another frequency
        poles = [[1., 1.02], [1., -1.], [1., 1.03], [1., -.3], [1., 1.02]]
        pole_f = np.append(f*change, 2.25)
        found = _match_poles(shapes, f, [8]*4, poles, pole_f, [8]*5, .8, .1)
        self.assertEqual(found, [0, 1, 2, 3])
        # One mode changes more than the others: only the MAC chooses
        # between the poles of a mode, not the common change
        found = _match_poles(
            shapes, f, [8]*4, poles[:4] + [[1., -1.]],
            np.append(f*change, 2.*change*1.015), [4, 4, 4, 4, 8], .8, .1)
        self.assertEqual(found, [0, 4, 2, 3])
        # Nothing is similar, and a mode which is missing
        self.assertEqual(_match_poles(
            shapes[:2], f[:2], [8]*2, [[1., 1.]], [1.], [8], .8, .1),
            [0, None])
        self.assertEqual(_match_poles(
            shapes[:1], f[:1], [8], [[1., -1.]], [1.], [8], .8, .1), [None])

        project = self.project
        name = project.merge_modes().name
        parts = project.references[name].parts
        self.assertEqual(project.check_merge(parts), [])
        self.assertNotIn("may not be the same", make_report(project))
        # The second part as measured on a cold day, and then a wrong mode
        item = project.identifications["part 2 ssi"]
        for picked in item.picked:
            picked.mode.eigenvalue *= 1.05
        self.assertEqual(project.check_merge(parts), [])
        item.find_mode("Mode 2").mode.eigenvalue *= 1.05
        project.merge_modes()
        messages = project.check_merge(parts)
        self.assertEqual(len(messages), 1)
        self.assertIn("Mode 2 may not be the same", messages[0])
        self.assertIn(messages[0], make_report(project))

    def test_changed_parts(self):
        """The parts are renamed, picked again and removed after the merge"""
        from strid.gui._report import make_report
        from strid.gui._script import make_script
        project = self.project
        name = project.merge_modes().name
        with self.assertRaisesRegex(ProjectError, "a reference named"):
            project.rename_identification("part 1 ssi", name)
        project.rename_identification("part 1 ssi", "low")
        self.assertEqual(project.references[name].parts,
                         ["low", "part 2 ssi", "part 3 ssi"])
        self.assertFalse(project.is_outdated(name))
        self.assertIn("Merged from low, part 2", make_report(project))
        self.assertIn("merged from low, part 2", make_script(project, "a"))
        project.rename_mode("low", "Mode 3", "Other")
        self.assertTrue(project.is_outdated(name))
        self.assertIn("changed after they were merged", make_report(project))
        self.assertIn("is left out", make_script(project, "a"))
        project.merge_modes()
        self.assertFalse(project.is_outdated(name))
        f = project.identifications["low"].find_mode("Mode 1").mode.f
        project.unpick("low", "Mode 1")
        project.pick("low", 22, f, "Mode 1")
        self.assertTrue(project.is_outdated(name))
        self.assertIn("not the same as there", make_script(project, "a"))
        project.merge_modes()
        project.remove_identification("low")
        self.assertTrue(project.is_outdated(name))
        project.add_reference("fe", project.references[name].modes,
                              project.references[name].channels)
        self.assertFalse(project.is_outdated("fe"))

    def test_report_and_script(self):
        from strid.gui._report import make_report
        project = self.project
        reference = project.merge_modes("All <storeys>")
        text = make_report(project)
        self.assertIn("<h2>Merged modes</h2><h3>All &lt;storeys&gt;</h3>",
                      text.replace("\n", ""))
        self.assertIn("Merged from part 1 ssi, part 2 ssi, part 3 ssi, with "
                      "8 channels", text)
        # A channel which is not in all of the parts
        project.set_normalization("dof", "s1")
        self.assertIn("scaled by the channel", make_report(project))
        for method in (("max",), ("dof", "s1")):
            project.set_normalization(*method)
            path = os.path.join(self.folder.name, "script.py")
            project.save_script(path)
            variables = {"__file__": path, "__name__": "script"}
            with open(path, encoding="utf-8") as fp, \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(fp.read(), variables)
            for name, mode in zip(reference.names, reference.modes):
                merged, channels = variables["merged"][name]
                self.assertEqual(channels, reference.channels)
                self.assertAlmostEqual(merged.f, mode.f)
                self.assertAlmostEqual(strid.modal_assurance_criterion(
                    merged.eigenvector, mode.eigenvector), 1.)

    def test_errors(self):
        project = self.project
        names = list(project.identifications)
        with self.assertRaisesRegex(ProjectError, "two or more"):
            project.merge_modes(names=names[:1])
        with self.assertRaisesRegex(ProjectError, "another reference"):
            project.merge_modes(names[0])
        project.set_channel("part 2", "s3", name="s1")
        project.run("part 2 ssi")
        with self.assertRaisesRegex(ProjectError, "s1 has another position"):
            project.merge_modes()
        project.copy_identification(names[0], ["part 1"])
        same = [x for x in project.identifications if x not in names]
        project.run(same[0])
        project.pick_same(names[0], same)
        with self.assertRaisesRegex(ProjectError, "have the same channels"):
            project.merge_modes(names=[names[0], same[0]])
        project.unpick_all(names[2])
        project.pick(names[2], order=30, f=self.f_true[0], mode_name="x")
        with self.assertRaisesRegex(ProjectError, "No mode is picked"):
            project.merge_modes(names=[names[0], names[2]])
        self.assertEqual(len(project.references), 0)


class TestDecay(unittest.TestCase):
    def test_find_decay(self):
        y, fs, f_true = simulate_decay()
        project = Project()
        project.add_recording("release", y, fs)
        project.record()
        with self.assertLogs("strid.gui", "INFO") as log:
            decay = project.find_decay("release", "ch3", start=20.5,
                                       band=(.5*f_true[0], 1.5*f_true[0]))
        self.assertIn("Free decay of ch3 in release", log.output[0])
        self.assertAlmostEqual(decay.f, f_true[0], delta=.01)
        self.assertAlmostEqual(decay.xi, .02, delta=.001)
        self.assertEqual(decay.t[0], 20.5)
        self.assertEqual(decay.t.size, decay.y.size)
        self.assertEqual(decay.t.size, decay.fit.size)
        self.assertIn("xi = ", repr(decay))
        headers, rows = decay.table
        self.assertEqual(len(headers), 4)
        self.assertEqual(len(rows), decay.t.size)
        # The third mode, by the number of the channel and with a stop
        decay = project.find_decay(
            "release", 0, 20.5, 40., (.8*f_true[2], 1.2*f_true[2]))
        self.assertAlmostEqual(decay.f, f_true[2], delta=.03)
        self.assertAlmostEqual(decay.xi, .02, delta=.003)
        self.assertEqual(decay.channel, "ch1")
        self.assertLessEqual(decay.t[-1], 40.)
        # The time is that of the recording, also after a cut
        project.add_step("release", "cut", start=10.)
        cut = project.find_decay("release", "ch3", start=20.5,
                                 band=(.5*f_true[0], 1.5*f_true[0]))
        self.assertAlmostEqual(cut.t[0], 20.5)
        self.assertAlmostEqual(cut.t[-1], 60. - 1/fs)
        self.assertAlmostEqual(cut.xi, .02, delta=.001)
        whole = project.find_decay("release", "ch3")
        self.assertAlmostEqual(whole.t[0], 10.)
        project.remove_step("release", 0)
        project.record()
        with self.assertRaises(ProjectError):
            project.find_decay("release", "ch3", 20.5, band=(1., 2., 3.))
        # The project is not changed
        project.record()
        self.assertEqual(project.undo_label, "Add recording release")
        self.assertFalse(project._labels)
        # The preprocessing is used
        project.add_step("release", "decimate", factor=2)
        decay = project.find_decay("release", "ch3", start=20.5,
                                   band=(.5*f_true[0], 1.5*f_true[0]))
        self.assertAlmostEqual(decay.t[1] - decay.t[0], 2/fs)
        self.assertAlmostEqual(decay.xi, .02, delta=.001)
        for arguments in (("release", "none"), ("release", "ch1", 70.),
                          ("release", "ch1", 20., 20.1),
                          ("release", "ch1", 20., None, (3., 1.))):
            with self.assertRaises(ProjectError):
                project.find_decay(*arguments)


class TestTables(unittest.TestCase):
    headers = ["Mode", "f [Hz]", "Order"]
    rows = [("=A1", np.float64(1.25), np.int64(4)), ("æ, \x01b", np.nan, 6),
            ("c", None, 8)]

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "table.csv")
            write_table(path, self.headers, self.rows[:1])
            with open(path, encoding="utf-8") as fp:
                self.assertEqual(fp.read().splitlines(),
                                 ["Mode,f [Hz],Order", "=A1,1.25,4"])

    def test_excel(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl is not installed")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "table.XLSX")
            write_table(path, self.headers, self.rows)
            with open(path, "rb") as file:
                book = openpyxl.load_workbook(file)
            sheet = book.active
            self.assertEqual(
                list(sheet.values),
                [tuple(self.headers), ("=A1", 1.25, 4), ("æ, b", None, 6),
                 ("c", None, 8)])
            self.assertEqual(sheet["A2"].data_type, "s")  # Not a formula
            self.assertEqual(sheet["B2"].data_type, "n")
            book.close()
            path = os.path.join(folder, "large.xlsx")
            with self.assertRaisesRegex(ValueError, "Save it as CSV"):
                write_table(path, ["x"], [(1,)]*1048576)
            self.assertFalse(os.path.exists(path))


class TestMeanPhase(unittest.TestCase):
    def test_mean_phase(self):
        from strid.gui._identify import find_mean_phase
        rng = np.random.default_rng(3)
        real = np.array([.3, -.8, 1., .5])
        self.assertAlmostEqual(find_mean_phase(real), 0.)
        self.assertAlmostEqual(find_mean_phase(-real), 0.)
        # The scale of the shape does not count
        shape = real + .1j*rng.normal(size=4)
        value = find_mean_phase(shape)
        self.assertLess(abs(value), .2)
        for factor in (1j, -2., np.exp(2.5j), .01*np.exp(-1j)):
            self.assertAlmostEqual(find_mean_phase(factor*shape), value)
        # Out of phase with the largest component
        other = find_mean_phase([1., .5j, .6j, -.7j])
        self.assertAlmostEqual(other, np.pi/2)
        self.assertTrue(np.isnan(find_mean_phase(np.zeros(3))))
        self.assertTrue(np.isnan(find_mean_phase([])))
        self.assertAlmostEqual(find_mean_phase([2j]), 0.)


class TestExample(unittest.TestCase):
    def test_example(self):
        from strid.gui._example import make_example
        alone = Project()
        alone.add_example(duration=60.)
        alone.add_identification("ssi", "Example frame",
                                 orders=range(10, 21, 2), block_rows=20)
        alone.run("ssi")
        alone.pick("ssi", 20, 1.43)
        with self.assertRaisesRegex(ProjectError, "no other identif"):
            alone.pick_same("ssi")
        y, u, modes = make_example(duration=60.)
        self.assertEqual(u.shape, y.shape)
        self.assertEqual(y.shape, (5, 1800))
        f = np.array([mode.f for mode in modes])
        xi = np.array([mode.xi for mode in modes])
        np.testing.assert_allclose(
            f, [1.4325, 4.1815, 6.5917, 8.4679, 9.6581], atol=1e-4)
        np.testing.assert_allclose(xi[[0, -1]], .02)
        project = Project()
        recording = project.add_example()
        self.assertEqual(recording.name, "Example frame")
        self.assertEqual(recording.data.shape, (5, 18000))
        self.assertEqual(recording.channels[4].name, "floor 5")
        self.assertEqual(len(project.spatial_model.sensors), 5)
        model = project.spatial_model
        project.record()
        self.assertEqual(project.undo_label, "Add example data")
        second = project.add_example()
        self.assertEqual(second.name, "Example frame 2")
        # Another load and noise, to follow the modes with
        self.assertEqual(second.data.shape, recording.data.shape)
        self.assertGreater(np.abs(second.data - recording.data).max(), .01)
        self.assertIs(project.spatial_model, model)
        self.assertEqual(list(project.references), ["Exact modes"])
        # The modes of the frame are found, as in the docstring
        project.add_identification(
            "ssi", "Example frame", orders=range(2, 41, 2), block_rows=20)
        project.run("ssi")
        picked = project.pick_suggested("ssi")
        found = sorted(m.f for m in project.identifications["ssi"].picked)
        self.assertEqual(len(found), 5, picked)
        np.testing.assert_allclose(found, f, rtol=.01)
        comparison = project.compare("ssi", "Exact modes")
        self.assertEqual(len(comparison.pairs), 5)
        self.assertGreater(
            min(comparison.mac[i, j] for i, j in comparison.pairs), .98)
        # With the load, for the methods which use it
        third = project.add_example(duration=120., load=True)
        self.assertEqual([c.kind for c in third.channels],
                         ["output"]*5 + ["input"]*5)
        self.assertEqual(third.channels[5].name, "load 1")
        project.add_identification(
            "csi", third.name, method="csi", orders=range(10, 31, 4),
            block_rows=20)
        project.run("csi")
        found = sorted(mode.f for _, mode, _ in project.suggest_modes(
            "csi"))
        np.testing.assert_allclose(found, f, rtol=.01)
        # And a script gives the same data
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "p.strid")
            project.save(path)
            other = Project.open(path)
        np.testing.assert_array_equal(
            other.recordings["Example frame"].data, recording.data)


class TestSlowFiles(unittest.TestCase):
    def test_is_slow(self):
        """Large files, and Excel files from a tenth of that size"""
        from strid.gui import _readers
        with tempfile.TemporaryDirectory() as folder:
            paths = [os.path.join(folder, name)
                     for name in ("a.csv", "b.XLSX", "c.npy")]
            for path, size in zip(paths, (600000, 150000, 600000)):
                with open(path, "wb") as fp:
                    fp.write(b"1"*size)
            self.assertFalse(_readers.is_slow(paths[:1]))
            self.assertTrue(_readers.is_slow(paths[1:2]))
            self.assertTrue(_readers.is_slow([paths[0], paths[2]]))
            self.assertFalse(_readers.is_slow([]))
            self.assertFalse(_readers.is_slow(
                [os.path.join(folder, "none.csv")]))


class TestFileFormat(unittest.TestCase):
    """A file format which another package adds"""
    def setUp(self):
        from strid.gui import _readers
        self.readers = _readers
        formats, extra = dict(_readers.FORMATS), dict(_readers._EXTRA)

        def restore():
            _readers.FORMATS.clear()
            _readers.FORMATS.update(formats)
            _readers._EXTRA.clear()
            _readers._EXTRA.update(extra)
        self.addCleanup(restore)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "a.Frame")
        self.y = np.random.RandomState(1).normal(size=(2, 100))
        np.save(self.path + ".npy", self.y)
        os.replace(self.path + ".npy", self.path)

        def find_variables(path):
            y = np.load(path)
            return {"deck.north [g]": y[0], "deck.south [g]": y[1],
                    "deck.time": np.arange(100)/20., "note": "text",
                    "cube": np.zeros((2, 2, 2))}
        strid.gui.add_file_format("frame", ["FRAME", ".frm"], find_variables)

    def test_read(self):
        data = strid.gui.read_file(self.path)
        np.testing.assert_allclose(data.data, self.y)
        self.assertEqual(data.names, ["north", "south"])
        self.assertEqual(data.units, ["g", "g"])
        np.testing.assert_allclose(data.fs, 20.)
        self.assertEqual(data.options["format"], "frame")
        data = strid.gui.read_file(self.path, variable="deck.south [g]",
                                   fs=5.)
        np.testing.assert_allclose(data.data, self.y[1:])
        self.assertEqual(data.fs, 5.)

    def test_format_by_name_and_in_the_dialog(self):
        readers = self.readers
        other = self.path + ".bin"
        os.replace(self.path, other)
        data = strid.gui.read_file(other, format="frame")
        self.assertEqual(data.names, ["north", "south"])
        self.assertTrue(readers.has_variables("frame"))
        self.assertFalse(readers.has_variables("npy"))
        self.assertEqual(readers.list_variables(other, "frame")[
            "deck.north [g]"], (100,))
        self.assertIn("*.frame", readers.find_filters())
        self.assertIn("*.frm", readers.find_filters())
        self.assertIn("*.csv", readers.find_filters())

    def test_project(self):
        project = Project()
        project.load_recording(self.path, embed=False)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "p.strid")
            project.save(path)
            again = Project.open(path)
        np.testing.assert_allclose(
            again.recordings["a"].data, self.y)

    def test_sampling_rate_of_each_group(self):
        y = self.y

        def find_variables(path):
            return {"a.y": y, "a.fs": 50., "b.y": y[:, :40], "b.fs": 2.,
                    "c.y": y[:, :30]}
        strid.gui.add_file_format("frame", [".frame"], find_variables)
        self.assertEqual(strid.gui.read_file(self.path).fs, 50.)
        self.assertEqual(
            strid.gui.read_file(self.path, variable="b.y").fs, 2.)
        # Not known which of the two it is
        with self.assertRaisesRegex(strid.gui.ReadError, "sampling rate"):
            strid.gui.read_file(self.path, variable="c.y")

        def find_variables(path):
            return {"a.y": y, "settings.fs": 50., "fs": 10., "b.y": y}
        strid.gui.add_file_format("frame", [".frame"], find_variables)
        self.assertEqual(strid.gui.read_file(self.path).fs, 10.)

        def find_variables(path):
            return {"a.y": y, "settings.fs": 50., "more.fs": 50.}
        strid.gui.add_file_format("frame", [".frame"], find_variables)
        self.assertEqual(strid.gui.read_file(self.path).fs, 50.)

    def test_format_of_an_extension_which_is_not_installed(self):
        self.readers.FORMATS.pop(".h5", None)
        path = self.path + ".h5"
        os.replace(self.path, path)
        with self.assertRaisesRegex(strid.gui.ReadError, "strid-files"):
            strid.gui.read_file(path)
        strid.gui.add_file_format("frame", [".h5"], lambda path: {
            "y": self.y, "fs": 10.})
        self.assertEqual(strid.gui.read_file(path).fs, 10.)

    def test_unit_of_a_matrix(self):
        strid.gui.add_file_format("frame", [".frame"], lambda path: {
            "deck.acc [m/s2]": self.y, "fs": 10.})
        data = strid.gui.read_file(self.path)
        self.assertEqual(data.names, ["acc1", "acc2"])
        self.assertEqual(data.units, ["m/s2", "m/s2"])

    def test_error_of_the_reader(self):
        def fail(path):
            raise strid.gui.ReadError("This file is from another logger")
        strid.gui.add_file_format("frame", [".frame"], fail)
        with self.assertRaisesRegex(strid.gui.ReadError, "another logger"):
            strid.gui.read_file(self.path)
        self.assertNotIn(".frm", self.readers.FORMATS)  # Added again

    def test_wrong_format(self):
        for name in ("text", "mat"):
            with self.assertRaisesRegex(ValueError, "part of strid"):
                strid.gui.add_file_format(name, [".x"], dict)
        with self.assertRaisesRegex(ValueError, "extensions"):
            strid.gui.add_file_format("frame", [], dict)


class TestModalPSD(unittest.TestCase):
    """The spectrum of the picked modes over that of the measurement"""
    def setUp(self):
        self.project = project = Project()
        project.add_example()
        project.add_identification("ssi", "Example frame",
                                   orders=range(20, 31, 2), block_rows=20)
        project.run("ssi")
        self.item = project.identifications["ssi"]
        self.recording = project.recordings["Example frame"]
        self.y, self.fs = self.recording.y, self.recording.fs_processed

    def find(self, frequencies):
        from strid.gui._spectra import find_modal_psd
        for f in frequencies:
            self.project.pick("ssi", 30, f)
        return find_modal_psd(
            self.y, self.fs, [x.mode for x in self.item.picked], 2048)

    def test_all_modes_follow_the_measurement(self):
        f, measured, modal, share = self.find(
            [1.43, 4.18, 6.59, 8.47, 9.66])
        self.assertEqual(f.shape, measured.shape)
        self.assertEqual(f.shape, modal.shape)
        np.testing.assert_allclose(f[-1], self.fs/2)
        self.assertGreater(share, .8)
        for mode in (x.mode for x in self.item.picked):
            k = np.argmin(abs(f - mode.f))
            np.testing.assert_allclose(modal[k], measured[k], rtol=.5)

    def test_a_mode_which_is_not_picked_is_not_followed(self):
        f, measured, modal, share = self.find([1.43, 4.18, 6.59])
        self.assertLess(share, .75)
        k = np.argmin(abs(f - 8.47))
        self.assertLess(modal[k], .1*measured[k])
        k = np.argmin(abs(f - 4.18))
        np.testing.assert_allclose(modal[k], measured[k], rtol=.5)
        more = self.find([8.47, 9.66])[3]
        self.assertGreater(more, share + .1)

    def test_no_modes(self):
        f, measured, modal, share = self.find([])
        self.assertFalse(modal.any())
        self.assertEqual(share, 0.)
        self.assertGreater(measured.max(), 0.)

    def test_same_level_as_the_psd_of_welch(self):
        from strid.gui._spectra import find_psd
        f, measured, _, _ = self.find([])
        f2, psd = find_psd(self.y, self.fs, 2048)
        np.testing.assert_allclose(f, f2)
        welch = np.abs(np.trace(psd))
        # The mean over the band, the estimates have different windows
        np.testing.assert_allclose(
            measured[5:].mean(), welch[5:].mean(), rtol=.05)

    def test_figure_and_report(self):
        from matplotlib.figure import Figure
        for f in (1.43, 4.18):
            self.project.pick("ssi", 30, f)
        figure = Figure()
        _figures.draw_stabilization(
            figure, self.item, self.recording, "Picked modes and PSD")
        labels = [text.get_text() for legend in figure.legends
                  for text in legend.get_texts()] + [
            text.get_text() for axes in figure.axes
            if axes.get_legend() is not None
            for text in axes.get_legend().get_texts()]
        self.assertTrue(any(
            x.startswith("PSD of the picked modes, ") for x in labels),
            labels)
        self.assertIn("PSD (trace)", labels)
        # Without picked modes there is only the measurement
        self.project.unpick_all("ssi")
        figure = Figure()
        _figures.draw_stabilization(
            figure, self.item, self.recording, "Picked modes and PSD")
        lines = [line for axes in figure.axes for line in axes.lines
                 if line.get_label().startswith("PSD of the picked")]
        self.assertEqual(lines, [])
        # The channels which are left are used, if one is switched off
        self.project.pick("ssi", 30, 1.43)
        self.project.set_channel("Example frame", 0, enabled=False)
        recording = self.project.recordings["Example frame"]

        def count():
            figure = Figure()
            _figures.draw_stabilization(
                figure, self.item, recording, "Picked modes and PSD")
            return len([line for axes in figure.axes for line in axes.lines
                        if line.get_label().startswith("PSD of the pick")])
        self.assertEqual(count(), 1)
        for number in range(1, 5):
            self.project.set_channel(
                "Example frame", number, name="x{0}".format(number))
        self.assertEqual(count(), 0)  # None of the channels is known
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "report.html")
            self.project.save_report(path, background="Picked modes and PSD")
            self.assertGreater(os.path.getsize(path), 10000)


class TestGuide(unittest.TestCase):
    def test_markdown(self):
        from strid.gui._guide import convert_markdown
        text = convert_markdown("""# A `b` & c?

First *line*
and **second** with `x*y*z <a>`, 2*a*b and [link](other.md#part).

- One
  more
- Two

  ![Picture](images/a.png)

1. First
2. Second

| a | b |
| --- | --- |
| 1 | `c` |

```python
x = "<1>"  # *no*
```
""", find_url=lambda path: "file:///" + path)
        for part in (
                '<h1 id="a-b--c">A <code>b</code> &amp; c?</h1>',
                "<p>First <em>line</em> and <strong>second</strong> with "
                "<code>x*y*z &lt;a&gt;</code>, 2*a*b and "
                '<a href="other.html#part">link</a>.</p>',
                "<ul>\n<li>One more</li>",
                '<img src="file:///images/a.png" alt="Picture">',
                "<ol>\n<li>First</li>\n<li>Second</li>\n</ol>",
                "<tr><th>a</th><th>b</th></tr>\n"
                "<tr><td>1</td><td><code>c</code></td></tr>",
                '<pre><code>x = "&lt;1&gt;"  # *no*</code></pre>',
                "<title>A `b` &amp; c?</title>"):
            self.assertIn(part, text)

    def test_links_and_pictures(self):
        """The guide is converted, and its links lead somewhere"""
        import re
        import urllib.parse
        import urllib.request
        from strid.gui._guide import PAGES, build_guide, find_guide_folder
        self.assertIsNotNone(find_guide_folder())
        with tempfile.TemporaryDirectory() as folder:
            path = build_guide(folder)
            self.assertEqual(os.path.basename(path), "guide.html")
            pages = {}
            for name in PAGES:
                with open(os.path.join(folder, name + ".html"),
                          encoding="utf-8") as fp:
                    pages[name + ".html"] = fp.read()
        count = 0
        for name, text in pages.items():
            body = re.sub(r"<pre>.*?</pre>|<code>.*?</code>", "",
                          text.split("<body>")[1], flags=re.S)
            # Nothing of the Markdown is left
            self.assertIsNone(
                re.search(r"\*\*|\]\(|`|^#|^\|", re.sub(
                    "<[^>]+>", "", body), re.M), name)
            ids = {key: set(re.findall(r'<h\d id="([^"]+)"', value))
                   for key, value in pages.items()}
            for url in re.findall(r'(?:href|src)="([^"]+)"', body):
                count += 1
                if url.startswith("file:"):
                    self.assertTrue(os.path.exists(urllib.request.url2pathname(
                        urllib.parse.urlparse(url).path)), url)
                elif not url.startswith("http"):
                    page, _, part = url.partition("#")
                    self.assertIn(page or name, pages, url)
                    if part:
                        self.assertIn(part, ids[page or name], url)
        self.assertGreater(count, 30)
        self.assertGreater(pages["guide.html"].count("<img "), 10)


class TestManyNames(unittest.TestCase):
    def test_names_below_the_tracking_figure(self):
        """Some of the names when there is no room, and all after a zoom"""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from types import SimpleNamespace
        for count in (4, 30, 300):
            names = ["r{0}".format(i) for i in range(count)]
            values = np.ones((1, count))
            figure = Figure(figsize=(9., 3.4))
            FigureCanvasAgg(figure)
            _figures.draw_tracking(figure, SimpleNamespace(
                names=names, labels=names, modes=["Mode 1"], f=values,
                table=None))
            axes, = figure.axes

            def find_names():
                figure.canvas.draw()
                low, high = axes.get_xlim()
                return [x.get_text() for x in axes.get_xticklabels()
                        if x.get_text() and low <= x.get_position()[0] <= high]

            shown = find_names()
            if count == 300:
                self.assertTrue(10 < len(shown) < 60)
                axes.set_xlim(99.5, 120.5)
                names = names[100:121]
                shown = find_names()
            self.assertEqual(shown, names)


class TestManyRecordings(unittest.TestCase):
    def test_data_is_checked_once(self):
        y = simulate(20.)[0]
        y[1], y[2, 50] = 0., 1e3*y[2].max()
        project = Project()
        project.add_recording("a", y, 30.)
        expected = check_data(y, project.recordings["a"].names)
        self.assertEqual(len(expected), 2)
        self.assertEqual(project.recordings["a"].check(), expected)
        project.record()
        with mock.patch("strid.gui._recording.check_data",
                        return_value=[]) as check:
            project.set_channel("a", 1, name=r"to\1p")
            self.assertEqual(
                project.recordings["a"].check(),
                [x.replace("ch2", r"to\1p") for x in expected])
            project.undo()
            self.assertEqual(project.recordings["a"].check(), expected)
            check.assert_not_called()
            # Spikes are not searched for in an input
            project.set_channel("a", 2, kind="input")
            project.recordings["a"].check()
            check.assert_called_once()

    def test_load_recordings(self):
        y = simulate(20.)[0]
        with tempfile.TemporaryDirectory() as folder:
            names = ["day {0}.npy".format(i) for i in (1, 2, 10)]
            for i, name in enumerate(names):
                np.save(os.path.join(folder, name), y + i)
            project = Project()
            calls = []
            project._on_progress = lambda *args: calls.append(args)
            found = project.load_recordings(names, folder=folder, fs=30.)
            self.assertEqual([x.name for x in found],
                             ["day 1", "day 2", "day 10"])
            self.assertEqual([x[1] for x in calls], names)
            np.testing.assert_array_equal(
                project.recordings["day 10"].data, y + 2)
            # A pattern, sorted by the numbers
            other = Project()
            other.load_recordings(os.path.join(folder, "*.npy"), fs=30.)
            self.assertEqual(list(other.recordings),
                             ["day 1", "day 2", "day 10"])
            for name, recording in other.recordings.items():
                self.assertEqual(recording.checksum,
                                 project.recordings[name].checksum)
            with self.assertRaisesRegex(ProjectError, "no files"):
                other.load_recordings("*.mat", folder=folder)
            # Nothing is added when one is wrong
            with open(os.path.join(folder, names[1]), "w") as file:
                file.write("x")
            with self.assertRaisesRegex(ProjectError, "1 of the 3 .* day 2"):
                other.load_recordings(names + [], folder=folder, fs=30.)
            self.assertEqual(len(other.recordings), 3)

    def test_copy_steps_and_channels(self):
        y = simulate(20.)[0]
        project = Project()
        for name in ("a", "b", "c"):
            project.add_recording(name, y, 30.)
        project.add_recording("d", y[:3], 30.)
        project.add_step("b", "filter", type="lowpass", high=10.)
        project.add_step("b", "detrend")
        project.set_step("b", 1, enabled=False)
        project.add_step("a", "detrend")
        project.copy_steps("b")
        for name in "acd":
            self.assertEqual(
                [x.to_dict() for x in project.recordings[name].steps],
                [x.to_dict() for x in project.recordings["b"].steps])
        project.set_step("b", 0, high=5.)  # The others are not changed
        self.assertEqual(
            project.recordings["a"].steps[0].parameters["high"], 10.)
        project.set_channel("a", 0, name="top", unit="g", enabled=False,
                            position=(0., 0., 3.))
        with self.assertRaisesRegex(ProjectError, "d has another number"):
            project.copy_channels("a")
        self.assertEqual(project.recordings["b"].names[0], "ch1")
        project.copy_channels("a", ["b", "c"])
        for name in "bc":
            self.assertEqual(
                [x.to_dict() for x in project.recordings[name].channels],
                [x.to_dict() for x in project.recordings["a"].channels])
        project.set_channel("b", 0, name="other")
        self.assertEqual(project.recordings["a"].names[0], "top")


class TestReport(unittest.TestCase):
    def test_report(self):
        y, fs, f_true = simulate(100.)
        project = Project()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "empty.html")
            project.save_report(path)
            with open(path, encoding="utf-8") as fp:
                self.assertIn("There are no recordings", fp.read())
            project.add_recording("frame <1>", y, fs)
            project.add_step("frame <1>", "decimate", factor=2)
            project.add_identification("not run", "frame <1>")
            project.add_identification("ssi", "frame <1>",
                                       orders=range(20, 31, 2))
            project.run("ssi")
            for f in f_true[:3]:
                project.pick("ssi", order=30, f=f)
            project.set_spatial_model(make_spatial_model())
            project.add_reference(
                "other", [x.mode for x in
                          project.identifications["ssi"].picked],
                ["ch{0}".format(i) for i in range(1, 6)])
            path = os.path.join(folder, "report.html")
            project.save_report(path, title="Frame & more")
            with open(path, encoding="utf-8") as fp:
                text = fp.read()
        for part in ("<h1>Frame &amp; more</h1>", "frame &lt;1&gt;",
                     "Decimate by 2", "The identification is not run",
                     "<h2>Comparison</h2>", "ssi and other", "ξ range [%]",
                     "strid " + strid.__version__):
            self.assertIn(part, text)
        # Time series, singular values, stabilization, shapes and MAC
        self.assertEqual(text.count("<img "), 5)
        self.assertNotIn("from recording to recording", text)
        # The same modes in another identification
        project.copy_identification("ssi", ["frame <1>"])
        project.run("ssi, frame <1>")
        project.pick_same("ssi")
        from strid.gui._report import make_report
        text = make_report(project)
        self.assertIn("<h2>Modes from recording to recording</h2>", text)
        self.assertIn("ssi, frame &lt;1&gt;", text)
        self.assertEqual(text.count("<img "), 5 + 3 + 3)
        # Only some of the recordings
        project.add_recording("spare", y[:, :500], fs)
        calls = []
        text = make_report(project, recordings=["spare"],
                           on_progress=lambda *args: calls.append(args))
        self.assertEqual(calls, [(0., "spare"), (.5, "the comparisons")])
        self.assertIn("2 recordings, and 1 of them is described", text)
        self.assertIn("ssi, frame &lt;1&gt;</td>", text)
        self.assertNotIn("<h3>ssi", text)
        self.assertEqual(text.count("<img "), 2 + 3)
        with self.assertRaisesRegex(ValueError, "no recording 'b'"):
            make_report(project, recordings=["b"])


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

    def test_cancel_a_long_recording(self):
        """Progress also before the first order, where the time is used"""
        from strid.gui._identify import Cancelled
        project = Project()
        y = np.random.default_rng(0).normal(size=(3, 4000))
        project.add_recording("a", y, 10.)
        project.set_channel("a", 0, kind="input")
        for method in ("ssi-cov", "ssi-data", "csi"):
            project.add_identification(method, "a", method, block_rows=5,
                                       orders=range(2, 9, 2))
            whole = project.compute(method)
            with mock.patch("strid._subspaceid.MAX_SIZE", 20000):
                fractions = []
                result = project.compute(method, fractions.append)
                self.assertGreater(len(fractions), 6)
                self.assertEqual(fractions, sorted(set(fractions)))
                self.assertAlmostEqual(fractions[-1], 1.)
                for order, modes in whole.modes.items():
                    np.testing.assert_allclose(
                        [x.f for x in result.modes[order]],
                        [x.f for x in modes], rtol=1e-6)
                fractions = []
                with self.assertRaises(Cancelled):
                    project.compute(method, fractions.append,
                                    lambda: len(fractions) >= 2)
                self.assertEqual(len(fractions), 2)
                self.assertLess(fractions[-1], .8)


if __name__ == "__main__":
    unittest.main()
