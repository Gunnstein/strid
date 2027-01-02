# -*- coding: utf-8 -*-
"""The list of extensions, and how others are installed, without Qt"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import zipfile
from importlib.util import find_spec
from unittest import mock

from strid.gui import _extension_list as ext
from strid.gui._extension_list import ExtensionError
from strid.gui._extensions import GROUP, OFF

PROJECT = """\
[project]
name = "strid-cranes"
version = "1.2"
description = "Loads from cranes"
dependencies = ["strid>=0.8", "numpy", "strid-rails"]

[project.entry-points."strid.gui.extensions"]
cranes = "strid_cranes:setup"
"""


def write_source(folder, text=PROJECT):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True)
    (folder/"pyproject.toml").write_text(text, encoding="utf-8")
    return folder


def add_package(folder, name="strid-cranes", version="1.2",
                code="def setup(window):\n    pass\n", group=GROUP):
    """An installed package, as pip writes it"""
    folder = pathlib.Path(folder)
    module = name.replace("-", "_")
    info = folder/"{0}-{1}.dist-info".format(module, version)
    info.mkdir(parents=True, exist_ok=True)
    (folder/(module + ".py")).write_text(code)
    (info/"METADATA").write_text(
        "Metadata-Version: 2.1\nName: {0}\nVersion: {1}\nSummary: Text\n"
        .format(name, version))
    (info/"entry_points.txt").write_text(
        "[{0}]\ncranes = {1}:setup\n".format(group, module))
    (info/"RECORD").write_text("{0}/RECORD,,\n".format(info.name))


class ExtensionTestCase(unittest.TestCase):
    """With a folder for files, and an empty folder with packages"""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        self.site = self.folder/"site"
        self.site.mkdir()
        sys.path.insert(0, str(self.site))
        self.addCleanup(sys.path.remove, str(self.site))
        # For check_installed, which imports in another process
        patch = mock.patch.dict(os.environ, {"PYTHONPATH": str(self.site)})
        patch.start()
        self.addCleanup(patch.stop)

    def find_row(self, name="strid-cranes", **kwargs):
        row, = [x for x in ext.list_extensions(**{"states": {}, **kwargs})
                if x.name == name]
        return row


class TestSources(ExtensionTestCase):
    def test_read_source(self):
        source = ext.read_source(write_source(self.folder/"a"))
        self.assertEqual(source[:4], (
            "strid-cranes", "1.2", "Loads from cranes",
            ["numpy", "strid-rails"]))
        for number, (text, message) in enumerate((
                (PROJECT.replace(GROUP, "other"), "not an extension"),
                (PROJECT.replace('"strid-cranes"', '"a; rm b"'),
                 "valid name"),
                ("project = 1", "not an extension"),
                ("[project", "can not be read"))):
            with self.assertRaisesRegex(ExtensionError, message):
                ext.read_source(write_source(self.folder/str(number), text))
        with self.assertRaisesRegex(ExtensionError, "no pyproject.toml"):
            ext.read_source(self.folder)

    def test_find_sources(self):
        """In the folder of an unpacked repository, not in all below it"""
        folder = self.folder
        write_source(folder/"r"/"r-main"/"extensions"/"cranes")
        write_source(folder/"r"/"a"/"b"/"c"/"d"/"deep")
        write_source(folder/"r"/".hidden"/"cranes")
        write_source(folder/"r"/"other", "[project]\nname = 'other'\n")
        source, = ext.find_sources(folder/"r"/"r-main")
        self.assertEqual(
            source.folder, folder/"r"/"r-main"/"extensions"/"cranes")
        self.assertEqual(len(ext.find_sources(folder/"r")), 1)

    def test_extensions_of_strid(self):
        """The descriptions are for those which are in the repository"""
        folder = ext.find_standard_folder()
        if folder is None:
            self.skipTest("The source code is not here")
        self.assertEqual(
            {ext.to_title(x.name) for x in ext.find_sources(folder)},
            set(ext.KNOWN))


class TestInstalled(ExtensionTestCase):
    def test_states(self):
        source = ext.read_source(write_source(self.folder/"a"))
        self.assertEqual(self.find_row(sources=[source]).state, ext.MISSING)
        add_package(self.site)
        row = self.find_row(sources=[source])
        self.assertEqual(
            row[:4], ("strid-cranes", "1.2", ext.UNUSED, "Text"))
        self.assertIs(row.source, source)
        self.assertEqual(
            self.find_row(states={"cranes": ""}).state, ext.IN_USE)
        row = self.find_row(states={"cranes": "It is wrong"})
        self.assertEqual((row.state, row.problem),
                         (ext.FAILED, "It is wrong"))
        self.assertEqual(self.find_row(
            states={"cranes": "Old"}, new={"strid-cranes"}).state, ext.NEW)
        # Those of strid are always in the list
        with mock.patch.object(ext, "find_installed", dict):
            rows = ext.list_extensions({})
        self.assertEqual(
            [ext.to_title(x.name) for x in rows], sorted(ext.KNOWN))
        self.assertEqual({x.state for x in rows}, {ext.MISSING})

    def test_constraints(self):
        """Everything is kept as it is, except the extension"""
        add_package(self.site)
        source = ext.read_source(write_source(self.folder/"a"))
        lines = ext.make_constraints(source).splitlines()
        self.assertTrue(any(x.startswith("numpy==") for x in lines))
        self.assertFalse(any("cranes" in x for x in lines))
        with self.assertRaisesRegex(ExtensionError, "not an extension"):
            ext.make_constraints(source._replace(name="NumPy"))

    def test_command(self):
        source = ext.read_source(write_source(self.folder/"my ø (1) & co"))
        with mock.patch.object(ext, "find_spec", lambda name: True):
            self.assertEqual(
                ext.make_command(source, "c d.txt"),
                '%pip install --no-input -c "c d.txt" "{0}"'.format(
                    source.folder))
            self.assertEqual(ext.make_removal("strid-cranes"),
                             "%pip uninstall -y strid-cranes")
        with mock.patch.object(ext, "find_spec", lambda name: None):
            command = ext.make_command(source, "c.txt")
            self.assertTrue(command.startswith("!uv pip install"))
            self.assertIn("--no-sources", command)
            self.assertIn(sys.executable, command)
            # It would be run by the shell, or replaced by IPython
            for name in ("$(x)", "`x`", 'a"b', "{x}", "%x%", "a\nb"):
                with self.assertRaisesRegex(
                        ExtensionError, "can not be used"):
                    ext.make_command(
                        source._replace(folder="/" + name), "c.txt")

    def test_obstacles(self):
        def find_nothing(name):
            raise ext.PackageNotFoundError(name)
        here = os.path.dirname(os.path.abspath(__file__))
        patches = dict(
            distribution=mock.patch.object(
                ext, "distribution", lambda name: None),
            prefix=mock.patch.object(ext.sys, "prefix", "an environment"),
            which=mock.patch.object(ext.shutil, "which", lambda name: None),
            find_spec=mock.patch.object(ext, "find_spec", lambda name: True),
            get_path=mock.patch.object(
                ext.sysconfig, "get_path", lambda name: here))
        for patch in patches.values():
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(ext.find_obstacle(), "")
        for text, patch in (
                ("without Python", mock.patch.object(
                    sys, "frozen", True, create=True)),
                ("source code", mock.patch.object(
                    ext, "distribution", find_nothing)),
                ("can not write", mock.patch.object(
                    ext.sysconfig, "get_path", lambda name: "/not/a/folder")),
                ("ensurepip", mock.patch.object(
                    ext, "find_spec", lambda name: None))):
            with patch:
                self.assertIn(text, ext.find_obstacle())

    def test_check_installed(self):
        add_package(self.site)
        self.assertEqual(ext.check_installed("strid-cranes"), "")
        add_package(self.site, code="import not_a_module\n")
        self.assertIn("not_a_module", ext.check_installed("strid-cranes"))
        add_package(self.site, code="import os; os._exit(3)\n")
        self.assertIn("stops Python", ext.check_installed("strid-cranes"))

    @unittest.skipIf(find_spec("pip") is None, "pip is not installed")
    def test_install_by_pip(self):
        """A real installation, without the network"""
        folder = self.folder
        wheel = folder/"strid_cranes-1.2-py3-none-any.whl"
        add_package(folder/"w")
        info = "strid_cranes-1.2.dist-info/"
        with zipfile.ZipFile(wheel, "w") as file:
            file.writestr(
                info + "WHEEL", "Wheel-Version: 1.0\nGenerator: test\n"
                "Root-Is-Purelib: true\nTag: py3-none-any\n")
            for name in ("strid_cranes.py", info + "METADATA",
                         info + "entry_points.txt", info + "RECORD"):
                file.write(folder/"w"/name, name)
        (folder/"c.txt").write_text(ext.make_constraints(
            ext.Source("strid-cranes", *[None]*4)))
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "-q",
             "-c", str(folder/"c.txt"), "--target", str(folder/"t"),
             str(wheel)], check=True)
        sys.path.insert(0, str(folder/"t"))
        try:
            self.assertEqual(ext.find_stamp("strid_cranes")[0], "1.2")
        finally:
            sys.path.remove(str(folder/"t"))


class TestOff(unittest.TestCase):
    def test_turned_off(self):
        """For strid-gui --no-extensions, when one stops the program"""
        from strid.gui._extensions import is_off, load_extensions
        window = mock.Mock()
        point = mock.Mock()
        point.name = "cranes"
        with mock.patch("strid.gui._extensions.entry_points",
                        return_value=[point]):
            self.assertEqual(load_extensions(window), ["cranes"])
            self.assertEqual(window.extension_states, {"cranes": ""})
            with mock.patch.dict(os.environ, {OFF: "1"}):
                self.assertTrue(is_off())
                self.assertEqual(load_extensions(window), [])
                self.assertEqual(window.extension_states, {})
        self.assertFalse(is_off())
        point.load.return_value.side_effect = KeyError("a")
        with self.assertLogs("strid.gui", "ERROR"):
            self.assertEqual(load_extensions(window, [point]), [])
        self.assertEqual(window.extension_states, {"cranes": "KeyError: 'a'"})


if __name__ == "__main__":
    unittest.main()
