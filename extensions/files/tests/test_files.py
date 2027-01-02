# -*- coding: utf-8 -*-
import os
import tempfile
import unittest
import numpy as np

import h5py
from nptdms import ChannelObject, TdmsWriter

import strid_files
from strid.gui import Project, ReadError, read_file


class FilesTestCase(unittest.TestCase):
    fs = 50.

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        rng = np.random.RandomState(1)
        self.y = rng.normal(size=(3, 400))

    def find_path(self, name):
        return os.path.join(self.folder, name)


class TestTDMS(FilesTestCase):
    def write(self, name="a.tdms", rates=(50., 50., 50.), units="m/s2"):
        path = self.find_path(name)
        with TdmsWriter(path) as writer:
            writer.write_segment([
                ChannelObject("Deck", "acc.{0}".format(i+1), row, properties={
                    "wf_increment": 1/rate, "unit_string": units})
                for i, (row, rate) in enumerate(zip(self.y, rates))] + [
                ChannelObject("Deck", "note", np.array(["a", "b"])),
                ChannelObject("Other", "short", np.arange(3.))])
        return path

    def test_read(self):
        data = read_file(self.write())
        np.testing.assert_allclose(data.data, self.y)
        self.assertEqual(data.fs, self.fs)
        self.assertEqual(data.names, ["acc_1", "acc_2", "acc_3"])
        self.assertEqual(data.units, ["m/s2"]*3)
        self.assertEqual(data.options["format"], "tdms")

    def test_variables(self):
        variables = strid_files.find_tdms_variables(self.write())
        self.assertEqual(sorted(variables), [
            "Deck.acc_1 [m/s2]", "Deck.acc_2 [m/s2]", "Deck.acc_3 [m/s2]",
            "Deck.fs", "Other.short"])

    def test_one_channel(self):
        data = read_file(self.write(), variable="Deck.acc_2 [m/s2]")
        np.testing.assert_allclose(data.data, self.y[1:2])
        self.assertEqual(data.names, ["acc_2"])

    def test_different_rates_need_the_rate(self):
        path = self.write(rates=(50., 50., 100.))
        with self.assertRaisesRegex(ReadError, "sampling rate"):
            read_file(path)
        self.assertEqual(read_file(path, fs=20.).fs, 20.)

    def test_groups_with_different_rates(self):
        path = self.find_path("groups.tdms")
        with TdmsWriter(path) as writer:
            writer.write_segment([
                ChannelObject("fast", "a", self.y[0],
                              properties={"wf_increment": .01}),
                ChannelObject("fast", "b", self.y[1],
                              properties={"wf_increment": .01}),
                ChannelObject("slow", "temperature", self.y[2, :40],
                              properties={"wf_increment": 2.})])
        data = read_file(path)
        np.testing.assert_allclose(data.data, self.y[:2])
        np.testing.assert_allclose(data.fs, 100.)
        data = read_file(path, variable="slow.temperature")
        np.testing.assert_allclose(data.data, self.y[2:, :40])
        np.testing.assert_allclose(data.fs, .5)

    def test_channel_with_date_and_time(self):
        path = self.find_path("stamps.tdms")
        start = np.datetime64("2026-05-01T12:00:00")
        with TdmsWriter(path) as writer:
            writer.write_segment([
                ChannelObject("g", "Time", start + (
                    np.arange(400)*40).astype("timedelta64[ms]")),
                ChannelObject("g", "a", self.y[0]),
                ChannelObject("g", "b", self.y[1])])
        data = read_file(path)
        np.testing.assert_allclose(data.data, self.y[:2])
        np.testing.assert_allclose(data.fs, 25.)
        self.assertEqual(data.names, ["a", "b"])

    def test_not_a_tdms_file(self):
        path = self.find_path("wrong.tdms")
        with open(path, "w") as fp:
            fp.write("not a file of this kind")
        with self.assertRaises(ReadError):
            read_file(path)

    def test_project(self):
        project = Project()
        recording = project.load_recording(self.write())
        self.assertEqual(len(recording.channels), 3)
        self.assertEqual(recording.fs, self.fs)


class TestHDF5(FilesTestCase):
    def test_one_array_with_the_rate_as_attribute(self):
        path = self.find_path("a.h5")
        with h5py.File(path, "w") as fp:
            fp.create_dataset("bridge/acc", data=self.y.T)
            fp["bridge"].attrs["sampling_rate"] = self.fs
            fp.create_dataset("bridge/text", data=np.bytes_("hello"))
        data = read_file(path)
        np.testing.assert_allclose(data.data, self.y)
        self.assertEqual(data.fs, self.fs)
        self.assertEqual(data.names, ["acc1", "acc2", "acc3"])
        self.assertEqual(data.options["variable"], "bridge.acc")

    def test_one_dataset_for_each_channel(self):
        path = self.find_path("a.hdf5")
        with h5py.File(path, "w") as fp:
            for i, row in enumerate(self.y):
                dataset = fp.create_dataset("span 1/a{0}".format(i), data=row)
                dataset.attrs["units"] = "g"
            fp.create_dataset("span 1/time", data=np.arange(400)/self.fs)
        data = read_file(path)
        np.testing.assert_allclose(data.data, self.y)
        np.testing.assert_allclose(data.fs, self.fs)
        self.assertEqual(data.names, ["a0", "a1", "a2"])
        self.assertEqual(data.units, ["g"]*3)

    def test_rate_as_a_value(self):
        for name, value in (("fs", 50.), ("dt", .02), ("sample_rate", 50.)):
            path = self.find_path(name + ".h5")
            with h5py.File(path, "w") as fp:
                fp.create_dataset("y", data=self.y)
                fp.create_dataset("settings/" + name, data=value)
            np.testing.assert_allclose(read_file(path).fs, self.fs)

    def test_recordings_with_different_rates(self):
        path = self.find_path("two.h5")
        with h5py.File(path, "w") as fp:
            fp.create_dataset("a/acc", data=self.y.T)
            fp.create_dataset("b/acc", data=self.y[:, :100].T)
            fp["a"].attrs["dt"] = .02
            fp["b/acc"].attrs["fs"] = 2.
        np.testing.assert_allclose(read_file(path).fs, 50.)
        data = read_file(path, variable="b.acc")
        np.testing.assert_allclose(data.data, self.y[:, :100])
        np.testing.assert_allclose(data.fs, 2.)

    def test_rate_as_text_and_unit_of_a_matrix(self):
        for text, fs in (("100 Hz", 100.), (b"0.5 kHz", 500.), ("20", 20.),
                         ("10 ms", 100.), ("0.02 s", 50.), ("1e2Hz", 100.)):
            path = self.find_path("text.h5")
            with h5py.File(path, "w") as fp:
                dataset = fp.create_dataset("deck/acc", data=self.y.T)
                dataset.attrs["units"] = "m/s^2"
                fp.attrs["sampling_rate"] = text
            data = read_file(path)
            np.testing.assert_allclose(data.fs, fs)
            self.assertEqual(data.names, ["acc1", "acc2", "acc3"])
            self.assertEqual(data.units, ["m/s^2"]*3)
        for text in ("fast", "-5 Hz", "0", "100 rpm", ""):
            with h5py.File(path, "w") as fp:
                fp.create_dataset("acc", data=self.y.T)
                fp.attrs["sampling_rate"] = text
            with self.assertRaisesRegex(ReadError, "sampling rate"):
                read_file(path)

    def test_no_rate(self):
        path = self.find_path("a.h5")
        with h5py.File(path, "w") as fp:
            fp.create_dataset("y", data=self.y)
        with self.assertRaisesRegex(ReadError, "sampling rate"):
            read_file(path)
        self.assertEqual(read_file(path, fs=10.).fs, 10.)

    def test_no_numbers(self):
        path = self.find_path("a.h5")
        with h5py.File(path, "w") as fp:
            fp.create_dataset("text", data=np.bytes_("hello"))
            fp.create_dataset("cube", data=np.zeros((2, 3, 4)))
        with self.assertRaisesRegex(ReadError, "no arrays"):
            read_file(path)

    def test_not_an_hdf5_file(self):
        path = self.find_path("wrong.h5")
        with open(path, "w") as fp:
            fp.write("not a file of this kind")
        with self.assertRaises(ReadError):
            read_file(path)


class TestSetup(unittest.TestCase):
    def test_formats(self):
        from strid.gui._readers import FORMATS, find_filters
        strid_files.setup(None)
        self.assertEqual(FORMATS[".tdms"], "tdms")
        self.assertEqual(FORMATS[".h5"], "hdf5")
        self.assertIn("*.tdms", find_filters())
        self.assertIn("*.hdf5", find_filters())


if __name__ == "__main__":
    unittest.main()
