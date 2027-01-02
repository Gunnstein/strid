# -*- coding: utf-8 -*-
"""The window of the user interface, without a screen"""
import numpy as np
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, QTimer, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QFileDialog, QInputDialog, QLabel, QLineEdit, QMenu,
        QMessageBox)
    import qtconsole  # noqa: F401
except ImportError:
    QApplication = None

import strid
from strid.gui import Project, STEPS
from .test_gui_project import make_parts_project, simulate


@unittest.skipIf(QApplication is None, "The packages of strid[gui] are "
                 "not installed")
class WindowTestCase(unittest.TestCase):
    """Test with a main window, which is closed afterwards"""
    @classmethod
    def setUpClass(cls):
        from strid.gui._window import MainWindow
        cls.app = QApplication.instance() or QApplication([])
        cls.window = MainWindow()
        cls.window.show()
        cls.y, cls.fs, cls.f_true = simulate()
        cls.window.shell.user_ns.update(y=cls.y, fs=cls.fs)
        cls.folder = tempfile.TemporaryDirectory()

    def setUp(self):
        # Errors in the functions which Qt calls do not stop a test
        self.errors = []
        hook, sys.excepthook = sys.excepthook, (
            lambda *args: self.errors.append(args[1]))
        self.addCleanup(lambda: setattr(sys, "excepthook", hook))
        self.addCleanup(lambda: self.assertEqual(self.errors, []))

    @classmethod
    def tearDownClass(cls):
        cls.window._confirm = lambda action: True
        cls.window.close()
        cls.app.processEvents()
        cls.folder.cleanup()

    def process(self):
        for _ in range(3):
            self.app.processEvents()

    def run_command(self, command):
        self.window.run_command(command)
        self.process()
        self.assertEqual(self.window.notice.text(), "")

    @property
    def project(self):
        return self.window.project

    def find_point(self, panel, x, y):
        """Position in the canvas of a point of the axes"""
        panel.canvas.draw()
        self.process()
        canvas = panel.canvas
        px, py = panel.plot.axes.transData.transform((x, y))
        ratio = canvas.devicePixelRatioF()
        return QPoint(int(round(px/ratio)),
                      int(round(canvas.height() - py/ratio)))

    def click(self, panel, x, y):
        point = self.find_point(panel, x, y)
        QTest.mouseMove(panel.canvas, point)
        self.process()
        QTest.mouseClick(panel.canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, point)
        self.process()


class TestThinPath(WindowTestCase):
    """Load, detrend, identify, pick, save and open, in this order"""
    def test_1_data(self):
        window = self.window
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_step("frame", "detrend")')
        self.assertEqual(window.data.recording, "frame")
        self.assertEqual(window.data.channels.rowCount(), 5)
        self.assertEqual(window.data.steps.list.count(), 1)
        self.assertIsNotNone(window.tree.find_item("recording", "frame"))
        self.assertIsNotNone(window.tree.find_item("step", "frame", 0))
        self.assertTrue(window.isWindowModified())
        for view in ("PSD", "Singular values", "Spectrogram", "Time series"):
            window.data.view.setCurrentText(view)
            window.data.canvas.draw()
            self.assertIsNotNone(window.data.plot.axes, view)
        self.assertEqual(window.notice.text(), "")

    def test_1_menu_of_channels(self):
        """Every action of the menu, for two selected channels"""
        window, table = self.window, self.window.data.channels
        channels = lambda: self.project.recordings["frame"].channels
        titles = []

        def choose(number):
            class Menu(QMenu):
                def exec(self, position):
                    actions = self.actions()
                    titles.append(actions[number].text())
                    actions[number].trigger()
            table.clearSelection()
            for row, keys in ((1, Qt.KeyboardModifier.NoModifier),
                              (3, Qt.KeyboardModifier.ControlModifier)):
                point = table.visualItemRect(table.item(row, 1)).center()
                QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                                 keys, point)
            with mock.patch("strid.gui._data_panel.QMenu", Menu):
                table.customContextMenuRequested.emit(point)
            self.process()
            self.assertEqual(window.notice.text(), "")

        for number, key, value in (
                (1, "enabled", False), (0, "enabled", True),
                (2, "reference", True), (3, "reference", False),
                (5, "kind", "input"), (4, "kind", "output")):
            before = getattr(channels()[0], key)
            choose(number)
            self.assertEqual([getattr(x, key) for x in channels()],
                             [before, value, before, value, before])
        self.assertEqual(len(set(titles)), 6)

    def test_1_type_in_channel_table(self):
        window = self.window
        table = window.data.channels
        channel = lambda: self.project.recordings["frame"].channels[0]

        def write(column, text):
            item = table.item(0, column)
            table.scrollToItem(item)
            self.process()
            point = table.visualItemRect(item).center()
            for click in (QTest.mouseClick, QTest.mouseDClick):
                click(table.viewport(), Qt.MouseButton.LeftButton,
                      Qt.KeyboardModifier.NoModifier, point)
            self.process()
            editor = QApplication.focusWidget()
            self.assertIsInstance(editor, QLineEdit)
            QTest.keyClick(editor, Qt.Key.Key_A,
                           Qt.KeyboardModifier.ControlModifier)
            QTest.keyClicks(editor, text)
            QTest.keyClick(editor, Qt.Key.Key_Return)
            self.process()

        write(1, "floor 1")
        self.assertEqual(channel().name, "floor 1")
        write(2, "m/s2")
        self.assertEqual(channel().unit, "m/s2")
        write(5, "1,5")  # Decimal comma
        self.assertEqual(channel().position, [1.5, 0., 0.])
        self.assertEqual(window.notice.text(), "")
        write(10, "x")  # Not a number, nothing is changed
        self.assertIsNone(channel().direction)
        self.assertIn("direction of floor 1", window.notice.text())
        window.set_notice("")
        for _ in range(3):
            QTest.keyClick(window, Qt.Key.Key_Z,
                           Qt.KeyboardModifier.ControlModifier)
            self.process()
        self.assertEqual(channel().name, "ch1")
        self.assertEqual(channel().unit, "")
        self.assertIsNone(channel().position)

    def test_2_identify(self):
        window = self.window
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(2, 41, 2), block_rows=20)')
        self.run_command('gui.run("ssi")')
        self.run_command('gui.wait(60)')
        self.process()
        item = self.project.identifications["ssi"]
        self.assertIsNotNone(item.result)
        self.assertEqual(window.stabilization.identification, "ssi")
        self.assertTrue(window.stabilization.is_shown)
        # The same poles as a script without the window
        from strid.gui import Project
        other = Project()
        other.add_recording("frame", self.y, self.fs)
        other.add_step("frame", "detrend")
        other.add_identification("ssi", "frame", orders=range(2, 41, 2),
                                 block_rows=20)
        expected = other.run("ssi")
        np.testing.assert_array_equal(item.result.eigenvalues,
                                      expected.eigenvalues)
        np.testing.assert_array_equal(item.result.eigenvectors,
                                      expected.eigenvectors)

    def test_3_pick_with_mouse(self):
        window, panel = self.window, self.window.stabilization
        item = self.project.identifications["ssi"]
        for i, f in enumerate(self.f_true[:3]):
            mode = item.find_pole(30 + 2*i, f)
            self.click(panel, mode.f, 30 + 2*i)
            self.assertEqual(len(item.picked), i + 1)
            self.assertEqual(item.picked[-1].eigenvalue, mode.eigenvalue)
        self.assertEqual(panel.table.rowCount(), 3)
        self.assertEqual(panel.table.item(0, 0).text(), "Mode 1")
        self.assertAlmostEqual(float(panel.table.item(0, 1).text()),
                               item.picked[0].f, 3)
        self.assertAlmostEqual(float(panel.table.item(0, 2).text()),
                               100*item.picked[0].xi, 2)
        low, high = map(float, panel.table.item(0, 3).text().split("\u2013"))
        self.assertLessEqual(low, high)
        self.assertLess(high - low, 1.)
        self.assertIn("model orders", panel.table.item(0, 3).toolTip())
        self.assertIsNotNone(window.tree.find_item("mode", "ssi", "Mode 3"))
        # A click beside the poles does nothing, one on a picked pole
        # removes it
        self.click(panel, .3, 39)
        self.assertEqual(len(item.picked), 3)
        self.click(panel, item.picked[2].f, 34)
        self.assertEqual([m.name for m in item.picked], ["Mode 1", "Mode 2"])

    def test_4_hover(self):
        panel = self.window.stabilization
        item = self.project.identifications["ssi"]
        mode = item.picked[0]
        for _ in range(3):
            # Again if the real mouse was moved by somebody meanwhile
            QTest.mouseMove(panel.canvas, self.find_point(panel, mode.f, 30))
            self.process()
            text = panel._tip.get_text()
            if panel._tip.get_visible() and "Mode 1" in text:
                break
        self.assertTrue(panel._tip.get_visible())
        self.assertIn("Mode 1", text)
        self.assertIn("{0:.3f}".format(mode.f), text)
        self.assertIn("30", text)

    def test_5_zoom(self):
        panel = self.window.stabilization
        canvas = panel.canvas
        a, b = (self.find_point(panel, x, 37) for x in (2., 6.))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, a)
        QTest.mouseMove(canvas, (a + b)/2)
        QTest.mouseMove(canvas, b)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier, b)
        self.process()
        canvas.draw()
        np.testing.assert_allclose(panel.plot.axes.get_xlim(), (2., 6.),
                                   atol=.05)
        self.assertEqual(len(self.project.identifications["ssi"].picked), 2)
        panel.show_all()
        canvas.draw()
        np.testing.assert_allclose(panel.plot.axes.get_xlim(),
                                   (0., self.fs/2))

    def test_6_tolerances(self):
        panel = self.window.stabilization
        item = self.project.identifications["ssi"]
        # Typed with a decimal comma or a point, on any computer
        box = panel.tolerances["f"]
        for text, value in (("0,25", .0025), ("0.75", .0075)):
            box.setFocus()
            QTest.keyClick(box, Qt.Key.Key_A,
                           Qt.KeyboardModifier.ControlModifier)
            QTest.keyClicks(box, text)
            QTest.keyClick(box, Qt.Key.Key_Return)
            self.process()
            self.assertAlmostEqual(item.tolerances["f"], value)
        for _ in range(2):
            self.window.actions_by_name["undo"].trigger()
            self.process()
        item = self.project.identifications["ssi"]  # Another after undo
        self.assertAlmostEqual(item.tolerances["f"], .01)
        self.assertAlmostEqual(box.value(), 1.)
        panel.tolerances["f"].setValue(.5)
        self.process()
        item = self.project.identifications["ssi"]
        self.assertAlmostEqual(item.tolerances["f"], .005)
        self.assertIn("stability", self.project.undo_label)

    def test_7_undo(self):
        window = self.window
        actions = window.actions_by_name
        self.assertTrue(actions["undo"].isEnabled())
        self.assertFalse(actions["redo"].isEnabled())
        actions["undo"].trigger()
        self.process()
        actions["undo"].trigger()
        self.process()
        item = self.project.identifications["ssi"]
        self.assertAlmostEqual(item.tolerances["f"], .01)
        self.assertEqual(len(item.picked), 3)
        self.assertEqual(window.stabilization.table.rowCount(), 3)
        self.assertIn("Remove Mode 3", actions["redo"].text())
        actions["redo"].trigger()
        self.process()
        self.assertEqual(len(self.project.identifications["ssi"].picked), 2)

    def test_8_save_and_open(self):
        window = self.window
        path = os.path.join(self.folder.name, "a.strid").replace("\\", "/")
        self.run_command("project.save({0!r})".format(path))
        self.assertFalse(window.isWindowModified())
        self.assertEqual(window.windowTitle(), "a.strid[*] - strid")
        old = self.project
        self.run_command("project = Project()")
        self.assertEqual(window.stabilization.table.rowCount(), 0)
        self.assertEqual(window.data.channels.rowCount(), 0)
        window.open_file(path)
        self.process()
        self.assertIsNot(self.project, old)
        self.assertEqual(self.project._dump()[0], old._dump()[0])
        self.assertEqual(window.stabilization.table.rowCount(), 2)
        self.assertFalse(window.isWindowModified())
        # The status bar tells what was opened
        self.assertEqual(
            window.statusBar().currentMessage(),
            "Opened a.strid: {0} recordings, {1} identifications".format(
                len(old.recordings), len(old.identifications)))
        self.assertIsNone(QApplication.overrideCursor())
        # Not for a file which can not be opened
        missing = os.path.join(self.folder.name, "none.strid")
        window.open_file(missing)
        self.process()
        self.assertEqual(window.statusBar().currentMessage(), "")
        self.assertIn("none.strid", window.notice.text())
        self.assertIsNone(QApplication.overrideCursor())
        window.open_file(path)
        self.process()

    def test_9_error_is_shown(self):
        window = self.window
        window.run_command('project.add_step("none", "detrend")')
        self.process()
        self.assertIn("none", window.notice.text())
        self.assertFalse(window.isWindowModified())
        window.run_command("1 + 1")
        self.process()
        window.run_command("1 + 1")
        self.process()
        self.assertEqual(window.notice.text(), "")


class TestSteps(WindowTestCase):
    """The list of preprocessing steps with the mouse and the keyboard"""
    def test_steps(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QTabWidget, QToolButton
        window = self.window
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_step("frame", "detrend")')
        self.run_command('project.add_step("frame", "filter", '
                         'type="lowpass", high=12.)')
        self.run_command('project.add_step("frame", "decimate", factor=2)')
        steps = window.data.steps
        window.data.findChild(QTabWidget).setCurrentIndex(1)
        self.process()
        find = lambda: [(step.kind, step.enabled) for step in
                        self.project.recordings["frame"].steps]

        def click(row, x=None, click=QTest.mouseClick):
            rectangle = steps.list.visualItemRect(steps.list.item(row))
            point = rectangle.center()
            if x is not None:
                point = QPoint(rectangle.left() + x, point.y())
            click(steps.list.viewport(), Qt.MouseButton.LeftButton,
                  Qt.KeyboardModifier.NoModifier, point)
            self.process()

        click(1, 10)  # The tick mark
        self.assertEqual(find()[1], ("filter", False))
        self.assertEqual(steps.list.currentRow(), 1)
        click(2)
        up = [button for button in steps.findChildren(QToolButton)
              if "Move up" in button.toolTip()][0]
        QTest.mouseClick(up, Qt.MouseButton.LeftButton)
        self.process()
        self.assertEqual([kind for kind, _ in find()],
                         ["detrend", "decimate", "filter"])
        self.assertEqual(steps.list.currentRow(), 1)
        QTest.keyClick(steps.list, Qt.Key.Key_Delete)
        self.process()
        self.assertEqual([kind for kind, _ in find()], ["detrend", "filter"])

        # A double click opens the dialog of the step
        def fill():
            dialog = QApplication.activeModalWidget()
            field = dialog.findChildren(QLineEdit)[1]
            self.assertEqual(field.text(), "12")
            QTest.keyClick(field, Qt.Key.Key_A,
                           Qt.KeyboardModifier.ControlModifier)
            QTest.keyClicks(field, "10,5")
            QTest.keyClick(field, Qt.Key.Key_Return)

        QTimer.singleShot(200, fill)
        click(1)
        click(1, click=QTest.mouseDClick)
        self.assertEqual(
            self.project.recordings["frame"].steps[1].parameters["high"],
            10.5)
        self.assertEqual(window.notice.text(), "")


class TestKeyboard(WindowTestCase):
    def test_letters_of_the_menus(self):
        """Each menu and each choice has a letter of its own"""
        import re
        from PySide6.QtGui import QShortcut
        from PySide6.QtWidgets import QMenu
        window = self.window

        def find_letter(text):
            found = re.search(r"&(\w)", text.replace("&&", ""))
            return found.group(1).lower() if found else None
        bar = [x for x in window.menuBar().actions()]
        letters = [find_letter(x.text()) for x in bar]
        self.assertNotIn(None, letters)
        self.assertEqual(len(set(letters)), len(letters), letters)
        # Alt and a letter shows a panel, or is used by the console
        panels = {x.key().toString() for x in window.findChildren(QShortcut)}
        self.assertIn("Alt+D", panels)
        for letter in letters:
            self.assertNotIn("Alt+" + letter.upper(), panels | {"Alt+F"})
        for menu in window.menus.values():
            if menu is window.panels_menu:  # The names of the panels
                continue
            # Not by QAction.menu, which deletes the menu in old PySide6
            menus = [menu] + menu.findChildren(QMenu)
            for part in menus:
                if part.title() == "Open re&cent":  # The names of files
                    continue
                letters = [find_letter(x.text()) for x in part.actions()
                           if not x.isSeparator()]
                self.assertNotIn(None, letters, part.title())
                self.assertEqual(len(set(letters)), len(letters),
                                 (part.title(), letters))

    def test_keys_in_the_tree(self):
        """Enter shows an item, F2 renames it and Delete removes it"""
        window, tree = self.window, self.window.tree
        self.run_command("project = Project()")
        for name in "ab":
            self.run_command("project.add_recording({0!r}, y, fs)".format(
                name))
        self.run_command("project.add_step('b', 'detrend')")
        self.run_command("project.add_identification('ssi', 'a', "
                         "orders=range(4, 13, 2), block_rows=10)")
        self.run_command("project.run('ssi')")
        self.run_command("project.pick('ssi', 12, 2.)")

        def press(key, *data):
            tree.setCurrentItem(tree.find_item(*data))
            QTest.keyClick(tree, key)
            self.process()
            self.assertEqual(window.notice.text(), "")
        window.show_panel("Log")
        press(Qt.Key.Key_Return, "recording", "b")
        self.assertEqual(window.data.recording, "b")
        press(Qt.Key.Key_Return, "identification", "ssi")
        self.assertEqual(window.stabilization.identification, "ssi")
        self.assertTrue(window.stabilization.isVisible())
        with mock.patch.object(QInputDialog, "getText",
                               lambda *args, **options: ("second", True)):
            press(Qt.Key.Key_F2, "recording", "b")
        self.assertEqual(list(self.project.recordings), ["a", "second"])
        press(Qt.Key.Key_F2, "step", "second", 0)  # Has no name
        press(Qt.Key.Key_Delete, "step", "second", 0)
        self.assertEqual(self.project.recordings["second"].steps, [])
        name = self.project.identifications["ssi"].picked[0].name
        press(Qt.Key.Key_Delete, "mode", "ssi", name)
        self.assertEqual(self.project.identifications["ssi"].picked, [])
        press(Qt.Key.Key_Delete, "group", "recordings")  # Nothing to do
        press(Qt.Key.Key_Delete, "identification", "ssi")
        self.assertEqual(list(self.project.identifications), [])
        press(Qt.Key.Key_Delete, "recording", "second")
        self.assertEqual(list(self.project.recordings), ["a"])
        # Each of them is undone
        for _ in range(4):
            self.run_command("project.undo()")
        self.assertEqual(len(self.project.recordings["second"].steps), 1)
        self.assertEqual(len(self.project.identifications["ssi"].picked), 1)

    def test_pick_poles_with_the_keys(self):
        """The arrows move between the poles and Enter picks"""
        window, panel = self.window, self.window.stabilization
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        self.run_command("project.add_identification('ssi', 'a', "
                         "orders=range(4, 13, 2), block_rows=10)")
        self.run_command("project.run('ssi')")
        window.show_panel("Stabilization")
        self.process()
        plot, canvas = panel.plot, panel.canvas
        f, orders = plot.frequencies, np.asarray(plot.orders)
        self.assertEqual(canvas.focusPolicy(), Qt.FocusPolicy.StrongFocus)

        def press(key):
            QTest.keyClick(canvas, key)
            self.process()
            self.assertEqual(window.notice.text(), "")
            return panel._cursor
        keys = Qt.Key
        press(keys.Key_Return)  # No pole yet
        self.assertEqual(self.project.identifications["ssi"].picked, [])
        top = orders == orders.max()
        self.assertEqual(press(keys.Key_Right), (12, f[top].min()))
        self.assertTrue(panel._tip.get_visible())
        self.assertIn("Order 12", panel._tip.get_text())
        self.assertEqual([list(x) for x in panel._mark.get_data()],
                         [[f[top].min()], [12]])
        second = np.sort(f[top])[1]
        self.assertEqual(press(keys.Key_Right), (12, second))
        self.assertEqual(press(keys.Key_Left), (12, f[top].min()))
        self.assertEqual(press(keys.Key_Left), (12, f[top].min()))  # Stays
        self.assertEqual(press(keys.Key_Up), (12, f[top].min()))
        order, value = press(keys.Key_Down)
        self.assertEqual(order, 10)
        lower = f[orders == 10]
        self.assertEqual(value, lower[np.argmin(abs(lower - f[top].min()))])
        press(keys.Key_Return)
        picked = self.project.identifications["ssi"].picked
        self.assertEqual([(x.order, x.mode.f) for x in picked],
                         [(10, value)])
        # The pole of the keyboard is kept in the new figure, with its name
        self.assertEqual(panel._cursor, (10, value))
        self.assertTrue(panel._tip.get_visible())
        self.assertIn(picked[0].name, panel._tip.get_text())
        self.assertTrue(panel._mark.get_visible())
        press(keys.Key_Space)
        self.assertEqual(self.project.identifications["ssi"].picked, [])
        # Only the poles which are shown
        panel.set_limits((value + .01, value + 8.))
        self.process()
        order, other = press(keys.Key_Left)
        self.assertGreater(other, value)
        self.assertEqual(order, 12)

    def test_shortcut_of_a_panel_moves_the_keyboard(self):
        """Alt+S puts the keyboard in the diagram, ready for the arrows"""
        from PySide6.QtGui import QShortcut
        window = self.window
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        shortcuts = {x.key().toString(): x
                     for x in window.findChildren(QShortcut)}
        window.tree.setFocus()
        self.process()
        if not window.tree.hasFocus():
            self.skipTest("The window is not active")
        for key, panel in (("Alt+S", window.stabilization),
                           ("Alt+D", window.data), ("Alt+M", window.modes),
                           ("Alt+C", window.compare),
                           ("Alt+T", window.tracking)):
            shortcuts[key].activated.emit()
            self.process()
            widget = QApplication.focusWidget()
            self.assertTrue(panel.isAncestorOf(widget), key)
            self.assertTrue(widget.isVisible(), key)
        shortcuts["Alt+S"].activated.emit()
        self.process()
        self.assertIs(QApplication.focusWidget(),
                      window.stabilization.canvas)
        shortcuts["Alt+P"].activated.emit()
        self.process()
        self.assertIs(QApplication.focusWidget(), window.tree)

    def test_psd_of_the_picked_modes_follows_the_picks(self):
        """The check of the picked modes is drawn again after each pick"""
        window, panel = self.window, self.window.stabilization
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        self.run_command("project.add_identification('ssi', 'a', "
                         "orders=range(4, 13, 2), block_rows=10)")
        self.run_command("project.run('ssi')")
        window.show_panel("Stabilization")
        panel.background.setCurrentText("Picked modes and PSD")
        self.process()

        def find_shares():
            self.process()
            panel.canvas.draw()
            legend = panel.plot.axes.get_legend()
            return [int(text.get_text().split(", ")[1].split(" %")[0])
                    for text in legend.get_texts()
                    if text.get_text().startswith("PSD of the picked")]
        self.assertEqual(find_shares(), [])
        item = self.project.identifications["ssi"]
        stable = [mode.f for mode, level in zip(*(
            x[item.orders[-1]] for x in item.find_poles())) if level == 3]
        self.run_command("project.pick('ssi', {0}, {1!r})".format(
            item.orders[-1], float(stable[0])))
        first = find_shares()
        self.assertEqual(len(first), 1)
        self.run_command("project.pick('ssi', {0}, {1!r})".format(
            item.orders[-1], float(stable[1])))
        second = find_shares()
        self.assertGreater(second[0], first[0])
        self.assertEqual(window.notice.text(), "")
        self.run_command("project.undo()")
        self.assertEqual(find_shares(), first)
        panel.background.setCurrentText("Singular values")
        self.assertEqual(find_shares(), [])

    def test_tab_through_a_dialog(self):
        """Tab goes through the fields from the top, and then the buttons"""
        from PySide6.QtWidgets import (
            QCheckBox, QComboBox, QLineEdit, QListWidget, QPushButton)
        from strid.gui._dialogs import IdentificationDialog, ImportDialog
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")

        def walk(dialog):
            """Press Tab until the first field has the keyboard again"""
            dialog.show()
            dialog.activateWindow()
            for _ in range(15):
                self.process()
                QTest.qWait(20)
            chain, seen = [], []
            for _ in range(60):
                widget = dialog.focusWidget()
                if seen and widget is seen[0]:
                    break
                seen.append(widget)
                box = widget.parentWidget()
                text = getattr(widget, "currentText", getattr(
                    widget, "text", lambda: ""))()
                chain.append((
                    type(widget).__name__, text,
                    widget.mapTo(dialog, QPoint(0, 0)).y(),
                    box.title() if hasattr(box, "title") else "",
                    getattr(widget, "isReadOnly", lambda: False)()))
                QTest.keyClick(widget, Qt.Key.Key_Tab)
                self.process()
            del widget, box, seen
            dialog.close()
            self.process()
            return chain
        dialog = IdentificationDialog(self.project, "a")
        chain = walk(dialog)
        self.assertEqual(
            [x[0] for x in chain],
            ["QComboBox", "QComboBox"] + ["QLineEdit"]*5 + [
                "QListWidget", "QCheckBox", "QPushButton", "QPushButton"])
        self.assertEqual(chain[0][1], "a")
        self.assertEqual([x[1] for x in chain[-2:]], ["OK", "Cancel"])
        # From the top to the bottom
        tops = [x[2] for x in chain]
        self.assertEqual(tops, sorted(tops))
        # Two boxes beside each other: the left one first
        path = os.path.join(self.folder.name, "keys.csv")
        with open(path, "w") as fp:
            fp.write("t,a,b\n" + "\n".join(
                "{0},{1},{2}".format(i/10, i, 2*i) for i in range(50)))
        dialog = ImportDialog(path, [], True)
        chain = walk(dialog)
        boxes = [x[3] for x in chain[:10]]
        self.assertEqual(len(set(boxes)), 2, boxes)
        self.assertEqual(boxes, sorted(boxes, key=boxes.index))
        self.assertFalse(chain[0][4])
        # Tab also leaves the text of the file, which comes last
        self.assertEqual([x[1] for x in chain[-3:-1]], ["OK", "Cancel"])
        self.assertEqual((chain[-1][0], chain[-1][4]),
                         ("QPlainTextEdit", True))


class TestMerge(WindowTestCase):
    def test_merge(self):
        """Merge three recordings with moved sensors, and look at the modes"""
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialogButtonBox
        from strid.gui._tracking_panel import MergeDialog
        window = self.window
        dialog = MergeDialog(self.project)  # Nothing to choose from
        dialog.accept()
        self.assertEqual(dialog.command, "")
        self.assertIn("two or more", dialog.message.text())
        window.shell.user_ns["project"] = make_parts_project()
        window.refresh()
        self.process()
        texts = []

        def answer():
            dialog = window.findChild(MergeDialog)
            button = dialog.buttons.button(
                QDialogButtonBox.StandardButton.Ok)
            texts.append(dialog.summary.text())
            dialog.list.item(1).setCheckState(Qt.CheckState.Unchecked)
            texts.append(dialog.summary.text())
            dialog.name_field.setText("part 1 ssi")
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            texts.append(dialog.message.text())
            dialog.list.item(1).setCheckState(Qt.CheckState.Checked)
            dialog.name_field.setText("All storeys")
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            if dialog.isVisible():
                texts.append(dialog.message.text())
                dialog.reject()
        QTimer.singleShot(0, answer)
        window.actions_by_name["merge"].trigger()
        self.process()
        self.assertEqual(len(texts), 3)
        self.assertIn("s4, s8, of 8 different", texts[0])
        self.assertIn("s4, s8, of 6 different", texts[1])
        self.assertIn("another reference", texts[2])
        self.assertEqual(window.notice.text(), "")
        self.assertEqual(self.project.references["All storeys"].parts,
                         ["part 1 ssi", "part 2 ssi", "part 3 ssi"])
        panel = window.modes
        self.assertTrue(panel.is_shown)
        self.assertEqual(panel.identification, "All storeys")
        self.assertEqual(panel.table.rowCount(), 8)
        self.assertEqual(len(panel.view.scene.points), 8)
        panel.normalization.setCurrentIndex(3)  # The first channel is 1
        self.process()
        self.assertEqual(panel.table.item(0, 1).text(), "1.0000")
        self.assertNotIn("Merge them again", panel.summary.text())
        self.assertNotIn("may not be", panel.summary.text())
        self.run_command('project.unpick("part 1 ssi", "Mode 3")')
        self.assertIn("Merge them again", panel.summary.text())
        self.run_command('project.undo()')
        self.assertNotIn("Merge them again", panel.summary.text())
        # A wrong mode in one of the parts
        self.run_command('project.identifications["part 2 ssi"].find_mode('
                         '"Mode 1").mode.eigenvalue *= 1.1')
        dialog = MergeDialog(self.project)
        self.assertIn("Warning: Mode 1 may not be", dialog.summary.text())
        # A long message has room for its lines, below the fields
        dialog.show()
        dialog.name_field.setText("")
        dialog.show_message("The message is long, and needs room. "*6)
        for _ in range(10):
            self.process()
            QTest.qWait(20)
        self.assertGreater(dialog.message.height(),
                           1.5*dialog.fontMetrics().height())
        self.assertGreaterEqual(
            dialog.message.mapTo(dialog, QPoint(0, 0)).y(),
            dialog.name_field.mapTo(dialog, QPoint(0, 0)).y()
            + dialog.name_field.height())
        dialog.close()
        self.run_command("project.merge_modes('All storeys')")
        self.assertIn("Mode 1 may not be", panel.summary.text())
        for _ in range(4):
            self.run_command('project.undo()')
        self.assertEqual(len(self.project.references), 0)
        self.assertEqual(panel.identification, "part 1 ssi")
        self.assertEqual(panel.table.rowCount(), 4)


class TestTree(WindowTestCase):
    """Everything in the menus of the project tree"""
    def open_menu(self, *data):
        """Right click on an item, returns the actions by title"""
        tree, actions = self.window.tree, {}

        class Menu(QMenu):
            def exec(self, position):
                # Old versions of PySide6 delete a menu found by QAction.menu
                for menu in [self] + self.findChildren(QMenu):
                    actions.update((x.text(), x) for x in menu.actions())
        item = tree.find_item(*data)
        tree.scrollToItem(item)
        with mock.patch("strid.gui._tree.QMenu", Menu):
            tree.customContextMenuRequested.emit(
                tree.visualItemRect(item).center())
        return actions

    def choose(self, title, *data, text=None):
        with mock.patch.object(QInputDialog, "getText",
                               lambda *args, **options: (text, True)):
            self.open_menu(*data)[title].trigger()
        self.process()
        self.assertEqual(self.window.notice.text(), "")

    def click_item(self, *data):
        tree = self.window.tree
        item = tree.find_item(*data)
        tree.scrollToItem(item)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton,
                         pos=tree.visualItemRect(item).center())
        self.process()

    def test_menus(self):
        window = self.window
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        self.run_command("project.add_recording('b', y, fs)")
        self.run_command("project.add_identification('ssi', 'a', "
                         "orders=range(4, 13, 2), block_rows=10)")
        self.assertEqual(self.open_menu("group", "recordings"), {})
        # Recordings and preprocessing steps
        steps = [description.title for description in STEPS.values()
                 if not description.parameters]
        for title in steps:
            self.choose(title, "recording", "a")
        recording = self.project.recordings["a"]
        self.assertEqual(len(recording.steps), len(steps))
        self.choose("Switch off", "step", "a", 0)
        self.assertFalse(recording.steps[0].enabled)
        self.choose("Switch on", "step", "a", 0)
        self.assertTrue(recording.steps[0].enabled)
        for _ in steps:
            self.choose("Remove", "step", "a", 0)
        self.assertEqual(recording.steps, [])
        self.choose("Rename...", "recording", "a", text=" first ")
        self.assertEqual(list(self.project.recordings), ["first", "b"])
        with mock.patch.object(window, "open_identification_dialog") as form:
            self.choose("New identification...", "recording", "b")
            form.assert_called_with(recording="b")
            self.choose("Change...", "identification", "ssi")
            form.assert_called_with("ssi", change=True)
        # Identifications and modes
        self.choose("Run", "identification", "ssi")
        self.run_command("gui.wait()")
        for f in self.f_true[:2]:
            self.run_command("project.pick('ssi', 12, {0})".format(float(f)))
        self.choose("Copy to all recordings", "identification", "ssi")
        self.run_command("project.run('ssi, b')")
        self.choose("Pick the same modes in the others",
                    "identification", "ssi")
        other = self.project.identifications["ssi, b"]
        self.assertEqual(len(other.picked), 2)
        self.choose("Remove", "mode", "ssi, b", "Mode 1")
        self.assertEqual([x.name for x in other.picked], ["Mode 2"])
        self.choose("Remove all picked modes", "identification", "ssi, b")
        self.assertEqual(other.picked, [])
        self.choose("Rename...", "identification", "ssi, b", text="second")
        self.choose("Remove", "identification", "second")
        self.assertEqual(list(self.project.identifications), ["ssi"])
        self.click_item("recording", "b")
        self.assertEqual(window.data.recording, "b")
        self.click_item("identification", "ssi")
        self.assertTrue(window.stabilization.is_shown)
        self.click_item("mode", "ssi", "Mode 2")
        self.assertEqual(window.modes.mode, "Mode 2")
        self.choose("Remove", "recording", "b")
        self.assertEqual(list(self.project.recordings), ["first"])
        self.assertIsNone(window.tree.find_item("group", "references"))

    def test_references(self):
        """Merged modes in the tree"""
        window, tree = self.window, self.window.tree
        window.shell.user_ns["project"] = make_parts_project()
        self.run_command("project.merge_modes()")
        key = "reference", "Merged modes"
        self.assertEqual(tree.find_item(*key).text(0),
                         "Merged modes  (3 modes)")
        self.click_item(*key)
        self.assertTrue(window.modes.is_shown)
        self.assertEqual(window.modes.identification, "Merged modes")
        self.click_item("reference mode", "Merged modes", "Mode 3")
        self.assertEqual(window.modes.mode, "Mode 3")
        self.run_command("project.unpick('part 1 ssi', 'Mode 3')")
        self.assertIn("(outdated)", tree.find_item(*key).text(0))
        self.choose("Merge again", *key)
        self.assertIn("(2 modes)", tree.find_item(*key).text(0))
        self.choose("Rename...", *key, text="All")
        self.assertEqual(list(self.project.references), ["All"])
        self.assertEqual(self.project.references["All"].name, "All")
        self.run_command("gui.show('part 1')")
        self.run_command("gui.show('All')")
        self.assertEqual(window.modes.identification, "All")
        window.run_command("project.rename_reference('All', 'part 1 ssi')")
        self.process()
        self.assertIn("another reference", window.notice.text())
        self.choose("Remove", "reference", "All")
        self.assertEqual(len(self.project.references), 0)
        self.assertIsNone(tree.find_item("group", "references"))

    def test_no_project(self):
        """The variable of the console is not a project for a while"""
        window = self.window
        window.shell.user_ns["project"] = project = Project()
        self.run_command("project.add_recording('a', y, fs)")
        for command in ("backup = project; project = 3", "del project", "1"):
            window.run_command(command)
            self.process()
            self.assertIn("is not a Project", window.notice.text())
            self.assertEqual(window.tree.topLevelItemCount(), 0)
        self.run_command("project = backup")
        self.assertIs(self.project, project)
        self.assertIsNotNone(window.tree.find_item("recording", "a"))


class TestFiles(WindowTestCase):
    """The menus which ask for a file, and what they write"""
    def answer(self, path, chosen=""):
        """The user types this path in the next dialog"""
        return mock.patch.multiple(
            QFileDialog, getSaveFileName=lambda *args: (path, chosen),
            getOpenFileName=lambda *args: (path, chosen),
            getOpenFileNames=lambda *args: ([path] if path else [], chosen))

    def trigger(self, name, path, chosen=""):
        with self.answer(path, chosen):
            self.window.actions_by_name[name].trigger()
        self.process()
        self.assertEqual(self.window.notice.text(), "")

    def test_files(self):
        window = self.window
        folder = self.folder.name
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        self.run_command("project.add_identification('ssi', 'a', "
                         "orders=range(4, 13, 2), block_rows=10)")
        self.run_command("project.run('ssi')")
        self.run_command("project.pick('ssi', 12, {0})".format(
            float(self.f_true[0])))
        window.show_item("ssi")
        # The names have a dot, and no extension
        path = os.path.join(folder, "test 1.5 Hz")
        self.trigger("save_as", path)
        self.assertEqual(self.project.path, path + ".strid")
        self.assertTrue(os.path.exists(path + ".strid"))
        self.trigger("save_picked", path, "Modes as CSV (*.csv)")
        self.assertEqual(len(strid.load_modes(path + ".csv")[0]), 1)
        self.trigger("save_picked", path, "Modes as JSON (*.json)")
        self.assertEqual(len(strid.load_modes(path + ".json")[0]), 1)
        self.trigger("script", path, "Python script (*.py)")
        self.assertTrue(os.path.exists(path + ".py"))
        with mock.patch("strid.gui._window.QDesktopServices") as services:
            self.trigger("report", path, "Report as HTML (*.html)")
            services.openUrl.assert_called_once()
        with open(path + ".html", encoding="utf-8") as fp:
            self.assertIn("<html", fp.read())
        # Nothing happens when a dialog is cancelled
        before = sorted(os.listdir(folder))
        for name in ("save_as", "save_picked", "script", "report", "open",
                     "import"):
            self.trigger(name, "")
        self.assertEqual(sorted(os.listdir(folder)), before)
        # A file is only replaced when the user agrees
        project = self.project
        for button, count in ((QMessageBox.StandardButton.No, 1),
                              (QMessageBox.StandardButton.Yes, 0)):
            self.run_command("project.unpick_all('ssi')" if count else "1")
            with mock.patch.object(QMessageBox, "question",
                                   lambda *args, button=button: button):
                self.trigger("save_as", path)
            self.assertEqual(len(Project.open(
                path + ".strid").identifications["ssi"].picked), count)
        # Open the project, and run the script
        self.trigger("new", "")
        self.assertEqual(len(self.project.recordings), 0)
        self.trigger("open", path + ".strid")
        self.assertIsNot(self.project, project)
        self.assertEqual(list(self.project.recordings), ["a"])
        name = os.path.join(folder, "with {fs} $fs.py")
        with open(name, "w", encoding="utf-8") as fp:
            fp.write("from_script = fs\n")
        self.trigger("open", name)
        self.assertEqual(window.shell.user_ns["from_script"], self.fs)
        # Files which can not be read
        with self.answer(os.path.join(folder, "missing.strid")):
            window.actions_by_name["open"].trigger()
        self.process()
        self.assertIn("missing.strid", window.notice.text())
        self.assertIsNotNone(self.project)

    def test_background_work_which_fails(self):
        window = self.window
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y[:, :60], fs)")
        self.run_command("project.add_identification('long', 'a', "
                         "orders=range(4, 13, 2), block_rows=40)")
        window.run_command("gui.run(); gui.wait()")
        self.process()
        self.assertIn("long failed", window.notice.text())
        self.assertEqual(window.jobs.running, [])
        self.assertEqual(len(window.jobs._rows), 1)
        _, text, bar, button = next(iter(window.jobs._rows.values()))
        self.assertIn("failed", text.text())
        self.assertFalse(bar.isVisible())
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.process()
        self.assertEqual(len(window.jobs._rows), 0)
        # Cancel with the button
        self.run_command("project.add_recording('b', y, fs)")
        self.run_command("project.add_identification('slow', 'b', "
                         "'ssi-data', orders=range(2, 100), block_rows=40)")
        window.start_identification("slow")
        _, _, _, button = next(iter(window.jobs._rows.values()))
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.run_command("gui.wait()")
        self.assertIsNone(self.project.identifications["slow"].result)
        self.assertEqual(len(window.jobs._rows), 0)
        # An identification which is removed while it runs
        window.start_identification("slow")
        self.run_command("project.remove_identification('slow')")
        self.run_command("gui.cancel(); gui.wait()")
        self.assertEqual(list(self.project.identifications), ["long"])

    def test_example(self):
        window = self.window
        self.run_command("project = Project()")
        self.assertIn("Example data", window.data.figure.texts[0].get_text())
        window.show_panel("Log")
        window.actions_by_name["example"].trigger()
        self.process()
        self.assertEqual(list(self.project.recordings), ["Example frame"])
        self.assertEqual(window.data.recording, "Example frame")
        self.assertEqual(window.notice.text(), "")
        self.assertIn("Added recording Example frame",
                      window.log_panel.toPlainText())
        self.assertTrue(window.data.isVisible())
        window.actions_by_name["example_load"].trigger()
        self.process()
        self.assertEqual(self.project.recordings["Example frame 2"]
                         .data.shape[0], 10)
        self.assertEqual(window.notice.text(), "")
        window.actions_by_name["undo"].trigger()
        self.process()
        # The identified modes are shown when there are some, until
        # something else is chosen
        self.assertEqual(window.modes.identification, "Exact modes")
        self.run_command("project.add_identification('ssi', 'Example frame',"
                         " orders=range(10, 21, 2), block_rows=20)")
        self.run_command("project.run('ssi')")
        self.run_command("project.pick('ssi', 20, 1.43)")
        self.assertEqual(window.modes.identification, "ssi")
        window.modes.identifications.setCurrentText("Exact modes")
        window.modes.identifications.textActivated.emit("Exact modes")
        self.run_command("project.pick('ssi', 20, 4.18)")
        self.assertEqual(window.modes.identification, "Exact modes")
        for _ in range(5):
            window.actions_by_name["undo"].trigger()
            self.process()
        self.assertEqual(list(self.project.recordings), [])
        self.assertIsNone(self.project.spatial_model)
        self.assertEqual(list(self.project.references), [])

    def test_guide(self):
        window = self.window
        opened = []
        window.set_notice("")
        with mock.patch("strid.gui._window.QDesktopServices.openUrl",
                        lambda url: opened.append(url) or True):
            window.actions_by_name["guide"].trigger()
            self.assertTrue(opened[0].isLocalFile())
            with open(opened[0].toLocalFile(), encoding="utf-8") as fp:
                self.assertIn("Guide to the user interface", fp.read())
            self.assertFalse(
                window.actions_by_name["guide"].shortcut().isEmpty())
            # From the web if the files are not found
            with mock.patch("strid.gui._window.build_guide",
                            side_effect=FileNotFoundError("No guide")):
                window.show_guide()
            self.assertIn("github.com", opened[1].toString())
            self.assertEqual(window.notice.text(), "")
        with mock.patch("strid.gui._window.QDesktopServices.openUrl",
                        return_value=False):
            window.show_guide()
        self.assertIn("could not be opened", window.notice.text())
        window.set_notice("")

    def test_too_little_memory(self):
        window = self.window
        window.run_command("raise MemoryError()")
        self.process()
        self.assertIn("not have enough memory", window.notice.text())
        self.run_command("project = Project()")
        self.run_command("project.add_recording('a', y, fs)")
        self.run_command("project.add_identification('ssi', 'a')")
        with mock.patch("strid.gui._identify.make_estimator",
                        side_effect=MemoryError):
            window.run_command("gui.run(); gui.wait()")
            self.process()
        self.assertIn("decimate", window.notice.text())
        for job in window.jobs._rows.copy():
            window.jobs._remove(job)

    def test_many_jobs(self):
        """A few at the same time, and one summary of those which fail"""
        from strid.gui._jobs import MAX_RUNNING
        window = self.window
        self.run_command("project = Project()")
        for i in range(8):
            self.run_command("project.add_recording('r{0}', y[:, :{1}], fs)"
                             .format(i, 60 if i in (2, 5) else 3000))
            self.run_command("project.add_identification('i{0}', 'r{0}', "
                             "orders=range(4, 13, 2), block_rows=40)"
                             .format(i))
        window.show_panel("Tracking")
        most = []

        def watch(job):
            most.append(sum(x.status == "running"
                            for x in window.jobs.running))

        window.jobs.finished.connect(watch)
        self.addCleanup(window.jobs.finished.disconnect, watch)
        window.run_command("gui.run()")
        self.assertEqual(len(window.jobs.running), 8)
        self.assertEqual(len(window.jobs._rows), MAX_RUNNING)
        self.assertEqual(window.jobs._rest.text(),
                         "{0} waiting".format(8 - MAX_RUNNING))
        window.run_command("gui.wait()")
        self.process()
        self.assertLessEqual(max(most), MAX_RUNNING)
        self.assertEqual(window.notice.text(),
                         "2 of 8 identifications failed: i2, i5")
        self.assertTrue(window.tracking.is_shown)
        for i in range(8):
            result = self.project.identifications["i{0}".format(i)].result
            self.assertEqual(result is None, i in (2, 5))
        # The results can be undone, and are not a part of the next command
        self.run_command("project.pick('i0', 12, {0})".format(
            float(self.f_true[0])))
        self.assertIn("Pick", self.project.undo_label)
        self.run_command("project.undo()")
        self.assertIn("Run identification", self.project.undo_label)
        # Cancel all, also those which wait
        for job in window.jobs._rows.copy():
            window.jobs._remove(job)
        window.run_command("gui.run('i0'); gui.run('i1'); gui.run('i3'); "
                           "gui.run('i4'); gui.run('i6')")
        window.jobs._cancel_rest.click()
        window.run_command("gui.wait()")
        self.process()
        self.assertEqual(window.jobs.running, [])
        self.assertEqual(len(window.jobs._rows), 0)
        self.assertTrue(window.jobs._rest.isHidden())

    def test_typed_text_is_kept(self):
        """Commands of the menus do not remove what the user is typing"""
        console = self.window.console
        console.input_buffer = "a = 1 +"
        self.run_command("b = 2")
        self.assertEqual(console.input_buffer, "a = 1 +")
        self.assertFalse(console.suggest_command("x", "3"))
        console.input_buffer = ""
        self.assertTrue(console.suggest_command("x", "3"))
        self.assertEqual(console.input_buffer, "x = 3")
        self.assertTrue(console.suggest_command("x", "4"))
        self.assertEqual(console.input_buffer, "x = 4")
        console.input_buffer = ""


class TestEverydayUse(WindowTestCase):
    """What the user does with the mouse in the figures, tables and dialogs"""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.window.resize(1300, 850)
        cls.window.shell.user_ns["project"] = project = Project()
        project.add_recording("frame", cls.y, cls.fs)
        project.add_identification("ssi", "frame", orders=range(4, 21, 2),
                                   block_rows=20)
        project.run("ssi")
        for f in cls.f_true[:3]:
            project.pick("ssi", 20, float(f))
        cls.window.refresh()

    def wheel(self, widget, point, steps):
        event = QWheelEvent(
            QPointF(point), QPointF(widget.mapToGlobal(point)), QPoint(),
            QPoint(0, 120*steps), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase,
            False)
        QApplication.sendEvent(widget, event)
        self.process()

    def drag(self, widget, start, stop, button=None):
        button = button or Qt.MouseButton.LeftButton
        QTest.mousePress(widget, button, pos=start)
        for part in (.5, 1.):
            point = start + (stop - start)*part
            QApplication.sendEvent(widget, QMouseEvent(
                QEvent.Type.MouseMove, QPointF(point),
                QPointF(widget.mapToGlobal(point)), Qt.MouseButton.NoButton,
                button, Qt.KeyboardModifier.NoModifier))
        QTest.mouseRelease(widget, button, pos=stop)
        self.process()

    def test_zoom_and_move_a_figure(self):
        window = self.window
        window.show_item("ssi")
        self.process()
        panel = window.stabilization
        axes = lambda: panel.plot.axes
        home = axes().get_xlim()
        self.wheel(panel.canvas, self.find_point(panel, 5., 10), 2)
        low, high = axes().get_xlim()
        self.assertAlmostEqual((high - low)/(home[1] - home[0]), .64, 2)
        # The frequency under the mouse stays there
        self.assertAlmostEqual((5. - low)/(high - low),
                               (5. - home[0])/(home[1] - home[0]), 2)
        self.drag(panel.canvas, self.find_point(panel, 5., 10),
                  self.find_point(panel, 6., 10), Qt.MouseButton.RightButton)
        self.assertAlmostEqual(axes().get_xlim()[0], low - 1., 1)
        self.assertAlmostEqual(axes().get_xlim()[1], high - 1., 1)
        self.wheel(panel.canvas, self.find_point(panel, 5., 10), -30)
        np.testing.assert_allclose(axes().get_xlim(), home)
        self.assertEqual(len(self.project.identifications["ssi"].picked), 3)

    def test_turn_and_zoom_the_view(self):
        window = self.window
        window.show_mode("ssi", "Mode 1")
        self.run_command("project.set_channels('frame', "
                         "position=(0., 0., 0.), direction=(1, 0, 0))")
        for i in range(5):
            self.run_command("project.set_channel('frame', {0}, position="
                             "(0., 0., {1}))".format(i, 3.*i))
        view = window.modes.view
        self.assertIsNotNone(view.scene)
        middle = QPoint(view.width()//2, view.height()//2)
        point = middle + QPoint(40, -30)
        before = view._to_screen(view.scene.points)[0]
        self.wheel(view, point, 1)
        after = view._to_screen(view.scene.points)[0]
        np.testing.assert_allclose(  # From the position of the mouse
            after - [point.x(), point.y()],
            1.2*(before - [point.x(), point.y()]), atol=1.)
        azimuth, pan = view.azimuth, view.pan.copy()
        self.drag(view, middle, point)
        self.assertNotEqual(view.azimuth, azimuth)
        np.testing.assert_allclose(view.pan, pan)
        self.drag(view, middle, point, Qt.MouseButton.RightButton)
        np.testing.assert_allclose(view.pan, pan + [40, -30])
        QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=middle)
        self.assertEqual(view.zoom, 1.)
        np.testing.assert_allclose(view.pan, 0.)
        # The same with the keyboard
        keys, shift = Qt.Key, Qt.KeyboardModifier.ShiftModifier
        azimuth, elevation = view.azimuth, view.elevation
        QTest.keyClick(view, keys.Key_Right)
        QTest.keyClick(view, keys.Key_Up)
        self.assertEqual(view.azimuth, azimuth - 5.)
        self.assertEqual(view.elevation, elevation - 5.)
        for _ in range(40):
            QTest.keyClick(view, keys.Key_Down)
        self.assertEqual(view.elevation, 90.)
        QTest.keyClick(view, keys.Key_Left, shift)
        QTest.keyClick(view, keys.Key_Down, shift)
        np.testing.assert_allclose(view.pan, [-20., 20.])
        self.assertEqual(view.azimuth, azimuth - 5.)
        QTest.keyClick(view, keys.Key_Plus)
        self.assertAlmostEqual(view.zoom, 1.2)
        np.testing.assert_allclose(view.pan, [-24., 24.])
        QTest.keyClick(view, keys.Key_Minus)
        self.assertAlmostEqual(view.zoom, 1.)
        QTest.keyClick(view, keys.Key_Home)
        np.testing.assert_allclose(view.pan, 0.)
        self.assertFalse(view.is_playing)
        QTest.keyClick(view, keys.Key_Space)
        self.assertTrue(view.is_playing)
        QTest.keyClick(view, keys.Key_Space)
        self.assertFalse(view.is_playing)
        # A frame shows that the keys go to the view, not in its pictures
        corner = QPoint(1, 1)
        plain = view.grab().toImage().pixelColor(corner)
        window.tree.setFocus()  # The focus was in the view after the drag
        self.process()
        view.setFocus(Qt.FocusReason.TabFocusReason)
        self.process()
        if view.hasFocus():  # Not without a window which is active
            self.assertNotEqual(view.grab().toImage().pixelColor(corner),
                                plain)
            self.assertEqual(view._grab().toImage().pixelColor(corner),
                             plain)
            window.tree.setFocus()
            view.setFocus(Qt.FocusReason.MouseFocusReason)
            self.process()
            self.assertEqual(view.grab().toImage().pixelColor(corner),
                             plain)

    def test_rename_and_remove_in_table(self):
        window = self.window
        window.show_item("ssi")
        self.process()
        table = window.stabilization.table
        table.item(1, 0).setText("Torsion")
        self.process()
        item = self.project.identifications["ssi"]
        self.assertEqual([x.name for x in item.picked],
                         ["Mode 1", "Torsion", "Mode 3"])
        table.item(1, 0).setText("  ")  # Not a name
        self.process()
        self.assertEqual(table.item(1, 0).text(), "Torsion")
        table.item(1, 0).setText("Mode 1")  # In use
        self.process()
        self.assertIn("another mode", window.notice.text())
        self.assertEqual(table.item(1, 0).text(), "Torsion")
        point = table.visualItemRect(table.item(1, 2)).center()
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                         pos=point)
        self.process()
        self.assertEqual(window.modes.mode, "Torsion")
        for row, keys in ((1, Qt.KeyboardModifier.NoModifier),
                          (2, Qt.KeyboardModifier.ControlModifier)):
            point = table.visualItemRect(table.item(row, 2)).center()
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                             keys, point)
        table.remove_selected()
        self.process()
        self.assertEqual([x.name for x in self.project.identifications[
            "ssi"].picked], ["Mode 1"])
        # The modes which are removed together come back together
        self.run_command("project.undo()")
        self.assertEqual([x.name for x in self.project.identifications[
            "ssi"].picked], ["Mode 1", "Torsion", "Mode 3"])
        self.run_command("project.undo()")
        self.assertEqual([x.name for x in self.project.identifications[
            "ssi"].picked], ["Mode 1", "Mode 2", "Mode 3"])

    def test_refused_change_of_channel(self):
        """The table shows the channels as they are"""
        window, table = self.window, self.window.data.channels
        table.item(0, 1).setText("ch2")  # In use
        self.process()
        self.assertIn("another channel", window.notice.text())
        self.assertEqual(table.item(0, 1).text(), "ch1")
        for column, text in ((1, " "), (5, "wide")):
            before = table.item(0, column).text()
            table.item(0, column).setText(text)
            self.process()
            self.assertEqual(table.item(0, column).text(), before)
        self.assertEqual(self.project.recordings["frame"].names,
                         ["ch1", "ch2", "ch3", "ch4", "ch5"])

    def test_save_buttons(self):
        """Each figure and table is saved, or there is a message"""
        window, folder = self.window, self.folder.name
        self.run_command("project.set_channel('frame', 0, position=(0, 0, 3)"
                         ", direction=(1, 0, 0))")
        window.show_mode("ssi", "Mode 1")
        saves = {
            "table.xlsx": window.stabilization.save_table,
            "values.csv": window.stabilization.save_values,
            "figure.svg": window.stabilization.save_figure,
            "data.csv": window.data.save_values,
            "shape.csv": window.modes.save_table,
            "view.png": window.modes.save_animation,
            "view.gif": window.modes.save_animation}
        for name, save in saves.items():
            path = os.path.join(folder, name)
            wrong = os.path.join(folder, "no folder", name)
            with mock.patch.object(QMessageBox, "warning") as warning:
                with mock.patch.object(QFileDialog, "getSaveFileName",
                                       lambda *args: (path, "")):
                    save()
                self.assertGreater(os.path.getsize(path), 50, name)
                warning.assert_not_called()
                with mock.patch.object(QFileDialog, "getSaveFileName",
                                       lambda *args: (wrong, "")):
                    save()
                self.assertEqual(warning.call_count, 1, name)
        # The menu saves the figure of the panel in front
        window.show_panel("Data")
        self.process()
        with mock.patch.object(window.data, "save_figure") as save:
            window.actions_by_name["save_figure"].trigger()
            save.assert_called_once()
        window.show_panel("Log")
        self.process()
        window.actions_by_name["save_figure"].trigger()
        self.assertIn("Show the panel", window.notice.text())
        window.stabilization.copy_figure()
        self.assertFalse(QApplication.clipboard().pixmap().isNull())

    def test_sensors_of_spatial_model(self):
        from strid.gui._modes_panel import SensorDialog
        from .test_gui_project import make_spatial_model
        window = self.window
        window.shell.user_ns["bridge"] = make_spatial_model()
        with mock.patch.object(QInputDialog, "getItem",
                               lambda *args: (args[3][0], True)):
            window.actions_by_name["use_model"].trigger()
        self.process()
        self.assertEqual(window.notice.text(), "")
        self.assertIsNotNone(self.project.spatial_model)
        window.show_mode("ssi", "Mode 1")
        channels = ["ch1", "ch2", "ch3", "ch4", "ch5"]
        dialog = SensorDialog(self.project, channels)
        self.assertEqual([x.currentText() for x in dialog._boxes], channels)
        dialog.accept()
        self.assertEqual(dialog.command, "project.set_sensor_channels()")
        dialog = SensorDialog(self.project, channels)
        dialog._boxes[0].setCurrentText("ch2")
        dialog._boxes[1].setCurrentText("ch1")
        dialog.accept()
        self.run_command(dialog.command)
        order = ["ch2", "ch1", "ch3", "ch4", "ch5"]
        self.assertEqual(self.project.sensor_channels, order)
        dialog = SensorDialog(self.project, channels)
        self.assertEqual([x.currentText() for x in dialog._boxes], order)
        self.run_command("project.remove_spatial_model()")
        self.assertIsNone(self.project.spatial_model)

    def test_close_with_changes(self):
        window = self.window
        path = os.path.join(self.folder.name, "closed.strid")
        old = self.project.path
        self.project.path = path
        buttons = QMessageBox.StandardButton
        self.assertTrue(self.project.is_changed)
        with mock.patch.object(QMessageBox, "question",
                               lambda *args: buttons.Cancel):
            self.assertFalse(window.close())
        self.assertTrue(window.isVisible())
        # The window stays open when the project can not be saved
        self.project.path = os.path.join(path, "no folder", "a.strid")
        with mock.patch.object(QMessageBox, "question",
                               lambda *args: buttons.Save), \
                mock.patch.object(QMessageBox, "warning") as warning:
            self.assertFalse(window.close())
            warning.assert_called_once()
            self.project.path = path
            self.assertTrue(window._confirm("Close"))
        self.assertEqual(list(Project.open(path).recordings), ["frame"])
        self.assertFalse(self.project.is_changed)
        self.project.path = old


class TestBrokenStep(WindowTestCase):
    def test_broken_step(self):
        """A step which can not be used is refused, or can be corrected"""
        from strid.gui._data_panel import StepDialog
        window = self.window
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_step("frame", "decimate", factor=2)')
        recording = self.project.recordings["frame"]
        dialog = StepDialog(recording, "filter")
        dialog.show()
        dialog.accept()  # Without a cut-off frequency
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.command, "")
        self.assertEqual(dialog.message.text(), "A lowpass filter needs the "
                         "upper cut-off frequency")
        dialog.reject()
        # From the console it is added, and shown as a problem
        window.run_command('project.add_step("frame", "filter")')
        self.process()
        self.assertIn("Step 2 (Lowpass ? Hz", window.notice.text())
        window.set_notice("")
        window.open_decay_dialog()  # A message instead of a dialog
        self.assertIn("cut-off", window.notice.text())
        dialog = StepDialog(recording, "detrend")  # Another step
        dialog.accept()
        self.assertIn("add_step", dialog.command)
        dialog = StepDialog(recording, "filter", recording.steps[1], 1)
        field = dialog.findChildren(QLineEdit)[1]
        field.setText("50")  # Above half of the sampling rate
        dialog.accept()
        self.assertEqual(dialog.command, "")
        field.setText("5")
        dialog.accept()
        self.run_command(dialog.command)
        self.assertEqual(recording.process()[1], self.fs/2)

    def test_channels_without_spikes(self):
        """The outputs are suggested when there is an input"""
        from strid.gui._data_panel import StepDialog
        self.run_command('project.add_recording("hammer", y, fs)')
        recording = self.project.recordings["hammer"]
        for text in ("", "channels=[1, 2, 3, 4]"):
            dialog = StepDialog(recording, "remove_spikes")
            dialog.accept()
            self.assertIn("remove_spikes", dialog.command)
            self.assertEqual("channels" in dialog.command, bool(text))
            self.assertIn(text, dialog.command)
            self.run_command('project.set_channel("hammer", 0, '
                             'kind="input")')
        self.run_command(dialog.command)
        self.assertEqual(recording.steps[0].parameters["channels"],
                         [1, 2, 3, 4])


class TestModeShapes(WindowTestCase):
    def test_mode_shapes(self):
        from .test_gui_project import make_spatial_model
        window, panel = self.window, self.window.modes
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(20, 31, 2))')
        self.run_command('project.run("ssi")')
        for f in self.f_true[:2]:
            self.run_command('project.pick("ssi", order=30, f={0})'.format(f))
        window.show_mode("ssi", "Mode 2")
        self.process()
        self.assertTrue(panel.is_shown)
        self.assertEqual(panel.modes.currentText(), "Mode 2")
        self.assertEqual(panel.table.rowCount(), 5)
        self.assertIn("Mode 2", panel.summary.text())
        self.assertIsNone(panel.view.scene)
        shape = self.project.find_shape("ssi", "Mode 2")[0]
        self.assertAlmostEqual(float(panel.table.item(0, 1).text()),
                               abs(shape[0]), 4)
        # The scale
        panel.normalization.setCurrentIndex(
            panel.normalization.findData("unit"))
        self.process()
        self.assertEqual(self.project.normalization["method"], "unit")
        shape = self.project.find_shape("ssi", "Mode 2")[0]
        self.assertAlmostEqual(np.linalg.norm(shape), 1.)
        self.assertAlmostEqual(float(panel.table.item(0, 1).text()),
                               abs(shape[0]), 4)
        panel.normalization.setCurrentIndex(
            panel.normalization.findData("dof"))
        panel.channel.setCurrentText("ch3")
        self.process()
        self.assertEqual(self.project.normalization,
                         {"method": "dof", "channel": "ch3"})
        self.assertEqual(panel.table.item(2, 1).text(), "1.0000")
        # The sensors alone, from the positions of the channels
        self.run_command(
            'project.set_channel("frame", "ch1", position=[0, 0, 3], '
            'direction=[1, 0, 0])')
        self.assertEqual(len(panel.view.scene.points), 1)
        # The spatial model, from a file
        path = os.path.join(self.folder.name, "model.json")
        make_spatial_model().save(path)
        panel.load_spatial_model(path)
        self.process()
        self.assertIsNotNone(self.project.spatial_model)
        self.assertEqual(len(panel.view.scene.points), 12)
        self.assertIsNotNone(panel.view.scene.deformation)
        self.assertEqual([s[2] for s in panel.view.scene.sensors],
                         ["ch1", "ch2", "ch3", "ch4", "ch5"])
        # The mouse in the complexity plot, and the sensor in the 3D view
        panel.canvas.draw()
        self.process()
        canvas, ratio = panel.canvas, panel.canvas.devicePixelRatioF()
        shape = self.project.find_shape("ssi", "Mode 2")[0]
        polar, bars = panel.figure.axes[:2]
        for axes, position, row in (
                (bars, (3, 0.), 3),
                (polar, (np.angle(shape[1]), abs(shape[1])), 1)):
            px, py = axes.transData.transform(position)
            point = QPoint(int(round(px/ratio)),
                           int(round(canvas.height() - py/ratio)))
            QTest.mouseMove(canvas, point)
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier, point)
            self.process()
            self.assertEqual(panel.table.currentRow(), row)
            self.assertEqual(panel.view.marked, "ch{0}".format(row + 1))
        self.assertEqual(
            panel.describe_component(1),
            "ch2: amplitude {0:.4f}, phase {1:.1f}°".format(
                abs(shape[1]), np.degrees(np.angle(shape[1]))))
        panel.view.grab()
        # Turn it with the mouse, and animate
        view = panel.view
        azimuth = view.azimuth
        QTest.mousePress(view, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, QPoint(100, 100))
        QTest.mouseMove(view, QPoint(140, 100))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier, QPoint(140, 100))
        self.assertAlmostEqual(view.azimuth, azimuth - 20.)
        panel.toggle_animation()
        self.assertTrue(view.is_playing)
        phase = view.phase
        QTest.qWait(150)
        self.assertNotEqual(view.phase, phase)
        panel.toggle_animation()
        self.assertFalse(view.is_playing)
        path = os.path.join(self.folder.name, "mode.gif")
        view.save_animation(path, 8)
        from PIL import Image
        with Image.open(path) as image:
            self.assertEqual(image.n_frames, 8)
            # In the pixels of the screen, which may be scaled
            size = view.grab().size()
            self.assertEqual(image.size, (size.width(), size.height()))
        # A pickle is only opened after a warning
        import pickle
        path = os.path.join(self.folder.name, "model.pkl")
        with open(path, "wb") as file:
            pickle.dump(make_spatial_model(3), file)
        answers = [QMessageBox.StandardButton.Cancel,
                   QMessageBox.StandardButton.Open]
        warning = QMessageBox.warning
        QMessageBox.warning = lambda *args: (
            self.assertIn("can run any code", args[2]), answers.pop(0))[1]
        try:
            panel.load_spatial_model(path)
            self.process()
            self.assertEqual(len(self.project.spatial_model.sensors), 5)
            panel.load_spatial_model(path)
            self.process()
            self.assertEqual(len(self.project.spatial_model.sensors), 3)
        finally:
            QMessageBox.warning = warning
        # The model does not fit the channels until they are chosen
        self.assertIn("3 sensors", window.notice.text())
        self.window.run_command(
            'project.set_sensor_channels(["ch1", "ch3", "ch5"])')
        self.process()
        self.assertIsNotNone(panel.view.scene.deformation)
        window.set_notice("")


class TestComparison(WindowTestCase):
    def test_comparison(self):
        import strid
        from strid.gui._compare_panel import ReferenceChannelDialog
        from .test_gui_project import make_spatial_model
        window, panel = self.window, self.window.compare
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(20, 31, 2))')
        self.run_command('project.run("ssi")')
        for f in self.f_true[:3]:
            self.run_command('project.pick("ssi", order=30, f={0})'.format(f))
        window.show_panel("Comparison")
        self.process()
        self.assertIsNone(panel.comparison)
        # Modes of a model, with other names of the channels
        frame = strid.utils.ShearFrame(5, 1e3, 1e6)
        modes = [strid.Mode(2j*np.pi*f, frame.get_mode_shape(i+1))
                 for i, f in enumerate(self.f_true)]
        path = os.path.join(self.folder.name, "model.csv")
        strid.save_modes(path, modes, ["ch1", "ch2", "ch3", "x4", "x5"])
        panel.load_reference(path)
        self.process()
        self.assertEqual(panel.reference, "model")
        self.assertEqual(panel.comparison.mac.shape, (3, 5))
        self.assertEqual(len(panel.comparison.channels), 3)
        self.assertEqual(panel.table.rowCount(), 3)
        dialog = ReferenceChannelDialog(
            self.project.references["model"],
            ["ch{0}".format(i) for i in range(1, 6)])
        self.assertEqual(dialog._rows[3][1].currentText(), "(not compared)")
        dialog._rows[3][1].setCurrentText("ch4")
        dialog._rows[4][1].setCurrentText("ch5")
        dialog._rows[4][2].setCurrentIndex(1)
        dialog.accept()
        self.assertEqual(dialog.command, "\n".join([
            "project.set_reference_channel('model', 'x4', target='ch4')",
            "project.set_reference_channel('model', 'x5', sign=-1, "
            "target='ch5')"]))
        self.run_command(dialog.command)
        # Modes which are loaded are shown, also when others were
        second = os.path.join(self.folder.name, "updated.csv")
        strid.save_modes(second, modes, ["ch1", "ch2", "ch3", "x4", "x5"])
        panel.load_reference(second)
        self.process()
        self.assertEqual(panel.reference, "updated")
        self.assertEqual(panel.references.currentText(), "updated")
        panel.references.setCurrentText("model")
        self.process()
        self.assertEqual(panel.reference, "model")
        self.run_command("project.remove_reference('updated')")
        self.assertEqual(len(panel.comparison.channels), 5)
        self.assertLess(panel.comparison.mac[0, 0], .9)
        self.run_command(
            "project.set_reference_channel('model', 'x5', sign=1)")
        comparison = panel.comparison
        self.assertEqual(comparison.pairs, [(0, 0), (1, 1), (2, 2)])
        self.assertGreater(comparison.mac[2, 2], .95)
        self.assertEqual(panel.table.item(1, 2).text(), "Mode 2")
        self.assertAlmostEqual(float(panel.table.item(1, 8).text()),
                               comparison.mac[1, 1], 3)
        self.assertEqual(panel.table.item(1, 6).text(), "")
        # The pair of modes on the spatial model
        self.assertIsNone(panel.view.scene)
        window.shell.user_ns["model"] = make_spatial_model()
        self.run_command("project.set_spatial_model(model)")
        panel.table.selectRow(1)
        self.process()
        scene = panel.view.scene
        self.assertIsNotNone(scene.overlay)
        np.testing.assert_allclose(
            scene.overlay, scene.deformation,
            atol=.25*np.abs(scene.deformation).max())
        self.assertEqual(panel.view.labels,
                         ("ssi: Mode 2", "model: Mode 2"))
        # A click on a cell of the MAC matrix selects the pair of its mode
        panel.canvas.draw()
        self.process()
        canvas = panel.canvas
        px, py = panel.figure.axes[0].transData.transform((4, 2))
        ratio = canvas.devicePixelRatioF()
        point = QPoint(int(round(px/ratio)),
                       int(round(canvas.height() - py/ratio)))
        QTest.mouseMove(canvas, point)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, point)
        self.process()
        self.assertEqual(panel.table.currentRow(), 2)
        self.assertEqual(panel.view.labels,
                         ("ssi: Mode 3", "model: Mode 3"))
        self.assertEqual(
            panel.describe_cell((2, 4)), "Mode 3 and Mode 5: MAC {0:.3f}"
            .format(panel.comparison.mac[2, 4]))
        panel.remove_reference()
        self.process()
        self.assertIsNone(panel.comparison)
        self.assertEqual(self.project.references, {})


class TestTracking(WindowTestCase):
    def test_tracking(self):
        window, panel = self.window, self.window.tracking
        half = self.y.shape[1]//2
        self.run_command('project.add_recording("first", y[:, :{0}], fs)'
                         .format(half))
        self.run_command('project.add_recording("second", y[:, {0}:], fs)'
                         .format(half))
        self.run_command('project.add_identification("ssi", "first", '
                         'orders=range(20, 31, 2))')
        self.run_command('project.run("ssi")')
        for f in self.f_true[:3]:
            self.run_command('project.pick("ssi", order=30, f={0})'.format(f))
        window.show_panel("Tracking")
        self.process()
        self.assertTrue(panel.copy_button.isEnabled())
        self.assertFalse(panel.pick_button.isEnabled())
        self.assertEqual(panel.table.rowCount(), 3)
        self.assertIsNone(panel.plot.axes)  # Only one identification

        def press(button):
            # With the mouse, in the middle of the button
            self.assertTrue(button.isVisible())
            QTest.mouseClick(button, Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier,
                             button.rect().center())
            self.process()

        press(panel.copy_button)
        self.assertEqual(list(self.project.identifications),
                         ["ssi", "ssi, second"])
        self.assertEqual(self.project.undo_label,
                         "Copy identification ssi to 1 recordings")
        self.run_command('gui.run(); gui.wait()')
        window.show_panel("Tracking")  # The run showed the diagram
        self.process()
        self.assertTrue(panel.pick_button.isEnabled())
        press(panel.pick_button)
        picked = self.project.identifications["ssi, second"].picked
        self.assertEqual([x.name for x in picked],
                         ["Mode 1", "Mode 2", "Mode 3"])
        window.show_panel("Tracking")  # The run showed the diagram
        self.process()
        panel.canvas.draw()
        self.assertEqual(panel.tracking.f.shape, (3, 2))
        self.assertEqual(len(panel.plot.curves), 3)
        self.assertEqual(panel.table.item(0, 1).text(), "2")
        np.testing.assert_allclose(panel.tracking.f[:, 1], self.f_true[:3],
                                   rtol=.03)
        # The tip at a point, and the other quantities
        x, y = panel.plot.axes.transData.transform(
            (1, panel.tracking.f[1, 1]))
        text, _ = panel.plot.describe(1.02, panel.tracking.f[1, 1])
        self.assertTrue(text.startswith("Mode 2, ssi, second\nf = "))
        # A click on the point selects the mode in the table
        self.click(panel, 1, panel.tracking.f[1, 1])
        self.assertEqual(panel.table.currentRow(), 1)
        for quantity in ("Change of frequency", "Damping ratio", "MAC"):
            panel.quantity.setCurrentText(quantity)
            self.process()
            panel.canvas.draw()
            self.assertEqual(len(panel.plot.curves), 3)
        headers, rows = panel.find_values()
        self.assertEqual(headers[:2], ["Mode", "Identification"])
        self.assertEqual(len(rows), 6)
        path = os.path.join(self.folder.name, "tracking.csv")
        panel.save_table(path)
        with open(path, encoding="utf-8") as fp:
            self.assertEqual(len(fp.read().splitlines()), 4)
        path = os.path.join(self.folder.name, "tracking.xlsx")
        panel.save_table(path)
        import openpyxl
        book = openpyxl.load_workbook(path)
        self.assertEqual(book.active.max_row, 4)
        book.close()
        # The menu does the same for the identification which is shown
        self.run_command('project.unpick_all("ssi, second")')
        self.assertEqual(
            len(self.project.identifications["ssi, second"].picked), 0)
        window.stabilization.update_content(self.project, "ssi")
        window.actions_by_name["pick_same"].trigger()
        self.process()
        self.assertEqual(
            len(self.project.identifications["ssi, second"].picked), 3)
        self.run_command("project.undo()")
        self.assertEqual(
            len(self.project.identifications["ssi, second"].picked), 0)


class TestOutput(WindowTestCase):
    """Report, script, settings and recovery"""
    def setUp(self):
        super().setUp()
        self.window.shell.user_ns["project"] = Project()
        self.window.refresh()
        self.window.set_notice("")

    def test_report_and_script(self):
        window = self.window
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_step("frame", "detrend")')
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(20, 31, 2))')
        self.run_command('project.run("ssi")')
        for f in self.f_true[:3]:
            self.run_command('project.pick("ssi", order=30, f={0})'.format(f))
        for name in ("report.html", "report.pdf"):
            path = os.path.join(self.folder.name, name)
            window.save_report(path)
            self.assertEqual(window.notice.text(), "")
            self.assertGreater(os.path.getsize(path), 20000)
        with open(os.path.join(self.folder.name, "report.html"),
                  encoding="utf-8") as fp:
            text = fp.read()
        import strid
        for part in ("<h3>ssi</h3>", "Detrend (linear)", "Mode 3",
                     "strid " + strid.__version__, "Covariance driven SSI",
                     "{0:.4f}".format(
                         self.project.identifications["ssi"].picked[1].f)):
            self.assertIn(part, text)
        self.assertEqual(text.count("<img "), 3)
        with open(path, "rb") as fp:
            self.assertEqual(fp.read(5), b"%PDF-")
        # The numbers of the figures
        import csv
        for panel, title, name, header in (
                (window.stabilization, "Stabilization", "poles.csv",
                 "Model order"),
                (window.data, "Data", "data.csv", "Time [s]")):
            window.show_panel(title)
            self.process()
            panel.canvas.draw()
            path = os.path.join(self.folder.name, name)
            panel.save_values(path)
            with open(path, newline="", encoding="utf-8") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(rows[0][0], header)
            self.assertGreater(len(rows), 50)
        self.assertEqual(len(rows[0]), 6)
        window.data.view.setCurrentText("PSD")
        self.process()
        window.data.canvas.draw()
        headers, rows = window.data.find_values()
        self.assertEqual(headers[0], "Frequency [Hz]")
        self.assertEqual(headers[-5:], ["ch1", "ch2", "ch3", "ch4", "ch5"])
        window.data.view.setCurrentText("Time series")
        path = os.path.join(self.folder.name, "session.py")
        window.save_script(path)
        self.assertEqual(window.notice.text(), "")
        with open(path, encoding="utf-8") as fp:
            self.assertIn("CovarianceDrivenStochasticSID", fp.read())
        self.assertTrue(os.path.exists(path[:-3] + "_data.npz"))

    def test_busy(self):
        """Slow work is done in a thread, with a bar, and errors are raised"""
        import threading
        import time
        from PySide6.QtWidgets import QProgressDialog
        from strid.gui._busy import run_busy
        from PySide6.QtCore import QTimer
        window = self.window
        seen, threads = [], []

        def look():  # In the thread of the window
            seen.append([x.labelText() for x in window.findChildren(
                QProgressDialog) if x.isVisible()])

        def work(duration):
            threads.append(threading.current_thread())
            time.sleep(duration)
            return 3
        self.assertEqual(run_busy(window, "T", "Works", lambda: work(0)), 3)
        self.assertIsNot(threads[0], threading.main_thread())
        # Not shown for short work, shown for long work
        QTimer.singleShot(150, look)
        run_busy(window, "T", "Works", lambda: work(.3), delay=5000)
        QTimer.singleShot(1200, look)
        run_busy(window, "T", "Works", lambda: work(1.5), delay=100)
        self.assertEqual(seen, [[], ["Works"]])
        # At once: before the work starts
        QTimer.singleShot(100, look)
        run_busy(window, "T", "At once", lambda: work(.5), delay=0)
        self.assertEqual(seen[2], ["At once"])
        self.process()
        look()
        self.assertEqual(seen[3], [])
        with self.assertRaisesRegex(ZeroDivisionError, "division"):
            run_busy(window, "T", "Works", lambda: 1/0)

    def test_preview_of_an_import(self):
        """The file is read once for the preview, and not again by OK"""
        from strid.gui import _readers
        from strid.gui._dialogs import ImportDialog
        path = os.path.join(self.folder.name, "table.csv")
        t = np.arange(200)/50.
        np.savetxt(path, np.column_stack([t, self.y[:2, :200].T]),
                   delimiter=",", header="t,a,b", comments="")
        with mock.patch.object(_readers, "read_file",
                               wraps=_readers.read_file) as read:
            dialog = ImportDialog(path, [], True, self.window)
            self.addCleanup(dialog.deleteLater)
            # Without the rate, with a rate to look for the time, and then
            # with the time
            self.assertEqual(read.call_count, 3)
            self.assertEqual(dialog.time_column.text(), "1")
            self.assertIn("2 channels, 200 samples at 50 Hz",
                          dialog.summary.text())
            dialog.accept()
            self.assertEqual(read.call_count, 3)
            self.assertIn("time_column=0", dialog.command)
            # An option which is changed is read, and only once
            dialog.scale.setText("2")
            dialog.update_preview()
            self.assertEqual(read.call_count, 4)
            dialog.accept()
            self.assertEqual(read.call_count, 4)
            self.assertIn("scale=2", dialog.command)
        self.assertIsNone(QApplication.overrideCursor())

    def test_progress_of_an_import(self):
        """A window tells what is read and checked, and it can be stopped"""
        from PySide6.QtWidgets import QProgressDialog
        from strid.gui import _readers
        from strid.gui._dialogs import ImportDialog
        window = self.window
        self.run_command("project = Project()")
        path = os.path.join(self.folder.name, "long.npy")
        np.save(path, self.y[:3])
        shown, stop = [], []

        def accept(dialog):
            dialog.fs.setText("30")
            dialog.accept()
            return dialog.result()

        def set_value(dialog, value):
            set_old(dialog, value)
            shown.append((value, dialog.labelText(), dialog.isVisible()))
            if stop and dialog.labelText().startswith(stop[0]):
                dialog.cancel()
        set_old = QProgressDialog.setValue
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ImportDialog, "exec", accept).start()
        mock.patch.object(QProgressDialog, "setValue", set_value).start()
        mock.patch.object(_readers, "LARGE_FILE", 0).start()
        window.import_data(path)
        self.process()
        self.assertEqual([x[:2] for x in shown[1:]], [
            (0, "Reading long.npy"),
            (50, "Checking long for missing values, clipping and spikes")])
        self.assertTrue(shown[-1][2])  # At once for a large file
        self.assertEqual(
            window.statusBar().currentMessage(),
            "Imported long: 3 channels, {0} samples at 30 Hz".format(
                self.y.shape[1]))
        self.assertIsNone(QApplication.overrideCursor())
        self.assertEqual(window.notice.text(), "")
        # Not at once for a small file
        del shown[:]
        mock.patch.object(_readers, "LARGE_FILE", 1e12).start()
        window.import_data(path)
        self.process()
        self.assertEqual([x[2] for x in shown], [False]*3)
        self.assertEqual(list(self.project.recordings), ["long", "long-2"])
        # Cancel while it checks: the recording is there
        stop.append("Checking")
        window.import_data(path)
        self.process()
        self.assertEqual(len(self.project.recordings), 3)
        self.assertEqual(window.notice.text(), "")
        # Cancel before it reads: nothing is added
        stop[0] = "Reading"
        window.statusBar().clearMessage()
        window.import_data(path)
        self.process()
        self.assertEqual(len(self.project.recordings), 3)
        self.assertIn("cancelled", window.notice.text())
        self.assertEqual(window.statusBar().currentMessage(), "")
        self.assertIsNone(QApplication.overrideCursor())

    def test_import_many_files(self):
        """Choose many files, and use the settings of one for the others"""
        from PySide6.QtCore import QMimeData, QUrl
        from PySide6.QtGui import QDropEvent
        from strid.gui._dialogs import ImportDialog
        window = self.window
        self.run_command("project = Project()")
        paths = []
        for i in (1, 2, 10):
            paths.append(os.path.join(
                self.folder.name, "day {0}.csv".format(i)))
            np.savetxt(paths[-1], self.y[:3, i*100:i*100 + 900].T,
                       delimiter=",")
        shown = []

        def accept(dialog):
            shown.append(dialog)
            dialog.fs.setText("30")
            dialog.accept()
            return dialog.result()

        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ImportDialog, "exec", accept).start()
        mock.patch.object(
            QFileDialog, "getOpenFileNames",
            lambda *args: ([paths[2], paths[0], paths[1]], "")).start()
        window.import_data()
        self.process()
        self.assertEqual(list(self.project.recordings),
                         ["day 1", "day 2", "day 10"])
        self.assertIn("All the 3 chosen files", "".join(
            x.text() for x in shown[0].findChildren(QLabel)))
        self.assertEqual(self.project.undo_label, "Add 3 recordings")
        np.testing.assert_allclose(
            self.project.recordings["day 10"].data, self.y[:3, 1000:1900])

        # The settings of the recording which is shown
        window.show_item("day 2")
        self.run_command("project.add_step('day 2', 'detrend')")
        self.run_command("project.set_channel('day 2', 0, name='top')")
        window.actions_by_name["copy_steps"].trigger()
        window.actions_by_name["copy_channels"].trigger()
        self.process()
        for recording in self.project.recordings.values():
            self.assertEqual(recording.names, ["top", "ch2", "ch3"])
            self.assertEqual([x.kind for x in recording.steps], ["detrend"])

        # Files which are dropped on the window, and one which is wrong
        with open(paths[1], "w") as file:
            file.write("no numbers here")
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(x) for x in paths])
        window.dropEvent(QDropEvent(
            QPointF(9., 9.), Qt.DropAction.CopyAction, data,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        self.process()
        self.assertEqual(len(shown), 2)
        self.assertIn("1 of the 3 files can not be read",
                      window.notice.text())
        self.assertEqual(len(self.project.recordings), 3)
        # Files of different types can not be read in the same way
        messages = []
        mock.patch.object(QMessageBox, "warning",
                          lambda *args: messages.append(args[2])).start()
        window.import_data([paths[0], os.path.join(
            self.folder.name, "a.npy")])
        self.assertEqual(messages, ["Choose files of the same type"])

    def test_report_of_many_recordings(self):
        """Choose what to describe, see the progress, and cancel"""
        from PySide6.QtWidgets import QProgressDialog
        window = self.window
        self.run_command("project = Project()")
        for name in ("a", "b", "c", "d", "e", "f"):
            self.run_command(
                "project.add_recording({0!r}, y[:, :2000], fs)".format(name))
        self.run_command('project.add_identification("ssi", "c", '
                         "orders=range(2, 21, 2), block_rows=12)")
        self.run_command('project.run("ssi")')
        path = os.path.join(self.folder.name, "many.html")
        opened = []
        window._ask_path = lambda *args: path
        self.addCleanup(lambda: delattr(window, "_ask_path"))
        self.addCleanup(mock.patch.stopall)
        mock.patch("strid.gui._window.QDesktopServices.openUrl",
                   opened.append).start()

        def click(text):
            """Press a button in the question, when it is shown"""
            def press():
                box = self.app.activeModalWidget()
                button, = [x for x in box.buttons()
                           if x.text().replace("&", "") == text]
                button.click()
            QTimer.singleShot(0, press)

        click("Cancel")
        window.save_report()
        self.assertFalse(os.path.exists(path))
        click("Only c")
        window.save_report()
        self.process()
        self.assertEqual(len(opened), 1)
        with open(path, encoding="utf-8") as file:
            text = file.read()
        self.assertIn("<h3>c</h3>", text)
        self.assertNotIn("<h3>a</h3>", text)
        self.assertEqual(text.count("<img "), 3)
        os.remove(path)

        # Cancel after a while
        texts = []
        set_value = QProgressDialog.setValue

        def cancel(dialog, value):
            set_value(dialog, value)
            texts.append(dialog.labelText())
            if value > 30:
                dialog.cancel()

        with mock.patch.object(QProgressDialog, "setValue", cancel):
            click("All recordings")
            window.save_report()
        self.process()
        self.assertEqual(window.notice.text(), "Save report was cancelled")
        self.assertEqual(texts[-1], "Writing d")
        self.assertFalse(os.path.exists(path))
        self.assertEqual(len(opened), 1)
        self.assertIsNone(window.project._on_progress)
        # A file which can not be written is not opened
        path = os.path.join(self.folder.name, "missing", "many.html")
        click("Only c")
        window.save_report()
        self.process()
        self.assertEqual(len(opened), 1)
        self.assertIn("missing", window.notice.text())

    def test_pages_of_pdf(self):
        """A heading is never the last line of a page"""
        from strid.gui._pdf import make_document
        for count in range(20, 50):
            text = ("<html><head><style></style></head><body>"
                    + "<p>Text</p>"*count + "<h2>First</h2><h3>Second</h3>"
                    + "<p>Below</p></body></html>")
            document = make_document(text, 600, 800)
            layout = document.documentLayout()
            pages = {}
            block = document.begin()
            while block.isValid():
                y = (layout.blockBoundingRect(block).top()
                     + block.layout().lineAt(0).y())
                pages[block.text()] = int((y + 2.)//800)
                block = block.next()
            self.assertEqual(pages["First"], pages["Below"])
            self.assertEqual(pages["Second"], pages["Below"])

    def test_width_of_pdf(self):
        """The table of a comparison is not wider than the page"""
        import strid
        from strid.gui._pdf import make_document
        from strid.gui._report import make_report
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(20, 31, 2))')
        self.run_command('project.run("ssi")')
        for f in self.f_true[:3]:
            self.run_command('project.pick("ssi", order=30, f={0})'.format(f))
        item = self.project.identifications["ssi"]
        path = os.path.join(self.folder.name, "model.json")
        strid.save_modes(
            path, [picked.mode for picked in item.picked],
            ["ch1", "ch2", "ch3", "ch4", "ch5"],
            ["Vertical bending of the main girder, number {0}".format(i)
             for i in range(3)])
        self.project.load_reference(path)
        text = make_report(self.project)
        self.assertIn("Compared at all 5 channels", text)
        self.assertEqual(text.count("<thead>"), text.count("<table>"))
        self.assertNotIn("Position", text)  # A column which is empty
        document = make_document(text, 657, 958)
        # The names are wrapped, whatever font there is: they need no more
        # room than their longest word
        short = make_document(text.replace(
            "Vertical bending of the main girder, number", "Vertical"),
            657, 958)
        self.assertLessEqual(document.size().width(), short.size().width())
        self.assertGreater(document.pageCount(), 1)

    def test_suggest(self):
        from strid.gui._stabilization import SuggestDialog
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_identification("ssi", "frame", '
                         'orders=range(2, 41, 2))')
        self.run_command('project.run("ssi")')
        item = self.project.identifications["ssi"]
        dialog = SuggestDialog(item)
        self.assertEqual(dialog.table.rowCount(), 5)
        dialog.accept()
        self.assertEqual(
            dialog.command, "project.pick_suggested('ssi', min_share=0.33, "
            "max_xi=0.1, tol_f=0.01, min_mac=0.9)")
        # Without two of them
        for row in (1, 3):
            dialog.table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
        dialog.accept()
        self.assertEqual(dialog.command.count("project.pick("), 3)
        self.run_command(dialog.command)
        np.testing.assert_allclose(
            [x.f for x in self.project.identifications["ssi"].picked],
            self.f_true[[0, 2, 4]], rtol=.02)
        dialog = SuggestDialog(self.project.identifications["ssi"])
        self.assertEqual(dialog.table.rowCount(), 2)
        dialog._fields["min_share"].setValue(99.)
        self.assertLess(dialog.table.rowCount(), 2)

    def test_decay(self):
        from strid.gui._decay_dialog import DecayDialog
        from .test_gui_project import simulate_decay
        y, fs, f_true = simulate_decay()
        self.window.shell.user_ns.update(decay=y)
        self.run_command('project.add_recording("release", decay, {0})'
                         .format(fs))
        dialog = DecayDialog(self.project, "release", "ch3", (20.5, 60.))
        dialog.show()
        self.process()
        self.assertIsNotNone(dialog.decay)
        self.assertEqual(dialog.decay.t[0], 20.5)
        self.assertIsNotNone(dialog.panel.plot.axes)
        # A band around the first mode
        dialog._fields["low"].setText("{0:.3f}".format(.5*f_true[0]))
        dialog._fields["low"].editingFinished.emit()
        self.assertIsNone(dialog.decay)
        self.assertIn("both", dialog.message.text())
        dialog._fields["high"].setText("{0:.3f}".format(1.5*f_true[0]))
        dialog._fields["high"].editingFinished.emit()
        self.process()
        self.assertEqual(dialog.message.text(), "")
        self.assertAlmostEqual(dialog.decay.f, f_true[0], delta=.01)
        self.assertAlmostEqual(dialog.decay.xi, .02, delta=.001)
        headers, rows = dialog.panel.find_values()
        self.assertEqual(headers[0], "Time [s]")
        dialog.accept()
        self.assertTrue(dialog.command.startswith(
            "project.find_decay('release', 'ch3', start=20.5, stop=60., "
            "band=("))
        self.run_command("found = " + dialog.command)
        found = self.window.shell.user_ns["found"]
        self.assertEqual(found.xi, dialog.decay.xi)
        # Enter in a field does not close the dialog
        from PySide6.QtTest import QTest
        dialog.command = ""
        dialog.show()
        self.process()
        dialog._fields["stop"].setFocus()
        QTest.keyClick(dialog._fields["stop"], Qt.Key.Key_Return)
        self.process()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.command, "")
        # A part which is too short
        dialog._fields["stop"].setText("20.6")
        dialog.update_decay()
        self.assertIsNone(dialog.decay)
        self.assertNotEqual(dialog.message.text(), "")
        # There is no command without a result
        dialog.command = ""
        dialog.accept()
        self.assertEqual(dialog.command, "")
        dialog.close()
        self.window.data.update_content(self.project, "release")
        self.assertTrue(self.window.actions_by_name["decay"].isEnabled())

    def test_extensions(self):
        from PySide6.QtWidgets import QDockWidget, QLabel
        from strid.gui._extensions import load_extensions
        window, called = self.window, []

        class Point(object):
            def __init__(self, name, function):
                self.name, self.function = name, function

            def load(self):
                return self.function

        def setup(window):
            window.add_panel("Extra", QLabel("An extra panel"), "Alt+B")
            window.added = window.add_action(
                "Tools", "Count the recordings", lambda: called.append(
                    len(window.project.recordings)), "A tip")
            window.add_action("Data", "Another entry", lambda: None)

        def fail(window):
            raise RuntimeError("it does not work")

        with self.assertLogs("strid.gui", "INFO") as log:
            loaded = load_extensions(window, [
                Point("b_fails", fail), Point("a_works", setup)])
        self.assertEqual(loaded, ["a_works"])
        self.assertIn("The extension b_fails failed", "\n".join(log.output))
        self.assertIn("b_fails failed: it does not work",
                      window.notice.text())
        dock = window.findChild(QDockWidget, "Extra")
        self.assertIn(dock.toggleViewAction(), window.panels_menu.actions())
        titles = [action.text().replace("&", "")
                  for action in window.menuBar().actions()]
        self.assertEqual(titles[-2:], ["Tools", "Help"])
        window.added.trigger()
        self.assertEqual(called, [0])
        self.assertIn("Another entry", [
            action.text() for action in window.menus["Data"].actions()])
        with self.assertRaises(ValueError):
            window.add_panel("Extra", QLabel())
        # The installed ones are asked for, here as if there were none
        with mock.patch("strid.gui._extensions.entry_points",
                        return_value=[]) as find:
            self.assertEqual(load_extensions(window), [])
        find.assert_called_once_with(group="strid.gui.extensions")
        dock.setParent(None)
        dock.deleteLater()

    def test_settings(self):
        from strid.gui._settings_dialog import SettingsDialog
        window = self.window
        old = {key: dict(value)
               for key, value in window.config.settings.items()}
        self.addCleanup(lambda: (window.config.settings.update(old),
                                 window._apply_settings()))
        dialog = SettingsDialog(window.config)
        dialog._forms["spectra"].field("nperseg").setCurrentText("512")
        dialog._forms["stability"].field("frequency").setText("2")
        dialog._forms["recovery"].field("interval").setText("5")
        dialog.accept()
        self.assertIn("at least 10 s", dialog.message.text())
        self.assertEqual(window.config.settings["spectra"]["nperseg"], 2048)
        dialog._forms["recovery"].field("interval").setText("30")
        dialog.accept()
        self.assertEqual(dialog.result(), 1)
        self.assertEqual(window.config.settings["spectra"]["nperseg"], 512)
        window._apply_settings()
        self.assertEqual(window.data.nperseg, 512)
        self.assertEqual(window._recovery_timer.interval(), 30000)
        # The limits of the stability are used by a new identification
        from strid.gui._dialogs import IdentificationDialog
        self.run_command('project.add_recording("frame", y, fs)')
        dialog = IdentificationDialog(
            self.project, "frame", None, {"stability": {
                "f": 2., "xi": 5., "mac": 2.}})
        dialog.accept()
        self.assertIn("project.set_tolerances(", dialog.command)
        self.assertIn("f=0.02)", dialog.command)

    def test_recovery(self):
        from strid.gui._recovery import Recovery
        window = self.window
        folder = os.path.join(self.folder.name, "recovery")
        self.run_command("project = Project()")
        first = Recovery(folder)
        self.assertFalse(first.save(self.project))  # Nothing to save
        self.run_command('project.add_recording("frame", y, fs)')
        self.run_command('project.add_step("frame", "detrend")')
        self.assertTrue(first.save(self.project))
        self.assertFalse(first.save(self.project))  # The same again
        self.assertTrue(os.path.exists(first.path))
        # Another window does not take the file while the first one runs
        second = Recovery(folder)
        self.assertEqual(second.find_lost(), [])
        # The first window stops without warning
        first._lock.unlock()
        (path, info), = second.find_lost()
        self.assertEqual(path, first.path)
        self.assertIsNone(info["path"])
        self.run_command("project = Project()")
        old, window.recovery = window.recovery, second
        self.addCleanup(lambda: setattr(window, "recovery", old))
        window.recover(path, os.path.join(self.folder.name, "bridge.strid"))
        project = self.project
        self.assertEqual(list(project.recordings), ["frame"])
        self.assertEqual(len(project.recordings["frame"].steps), 1)
        self.assertTrue(project.is_changed)
        self.assertTrue(project.path.endswith("bridge.strid"))
        self.assertFalse(os.path.exists(path))
        self.assertEqual(second.find_lost(), [])
        # There is a new copy already, if the program stops again
        self.assertTrue(os.path.exists(second.path))
        self.assertEqual(list(Project.open(second.path).recordings),
                         ["frame"])
        # In the background, and the part of a file which was not finished
        self.run_command('project.add_step("frame", "detrend")')
        self.assertTrue(second.save(self.project, wait=False))
        second._thread.join()
        self.assertEqual(
            len(Project.open(second.path).recordings["frame"].steps), 2)
        for name, is_lost in ((first.path, True), (second.path, False)):
            part = name + ".123.tmp"
            with open(part, "w") as file:
                file.write("x")
            self.assertEqual(Recovery(folder).find_lost(), [])
            self.assertEqual(os.path.exists(part), not is_lost)
        # A copy which is being written when the project is saved
        self.run_command('project.add_step("frame", "detrend")')
        self.assertTrue(second.save(self.project, wait=False))
        # Saved projects leave no file
        self.run_command("project.save()")
        self.assertFalse(second.save(self.project))
        self.assertFalse(os.path.exists(second.path))
        second.close()


# Runs in a process of its own, instead of the event loop of the program
_SESSION = """
import os, signal, sys, time
from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen

def wait(is_ready, what):
    stop = time.time() + 60
    while not is_ready():
        if time.time() > stop:
            print("TIMEOUT", what, flush=True)
            os._exit(1)
        QApplication.processEvents()
        time.sleep(.01)

def ask(parent, title, text, *args):
    print("ASKED", title, flush=True)
    buttons = QMessageBox.StandardButton
    return buttons.Open if title == "Recover project" else buttons.Discard

def play():
    window = next(x for x in QApplication.topLevelWidgets()
                  if type(x).__name__ == "MainWindow")
    kind, path = sys.argv[1:3]
    if kind == "crash":
        window.run_command("import numpy as np")
        window.run_command("project.add_recording('a', np.random.default_rng("
                           "0).normal(size=(2, 500)), 10.)")
        window.run_command("project.save({0!r})".format(path))
        window.run_command("project.add_step('a', 'detrend')")
        wait(lambda: window.project.is_changed
             and window.project.recordings["a"].steps, "the commands")
        window.save_recovery()
        print("STOPPED", flush=True)
        os.kill(os.getpid(), signal.SIGTERM)  # At once, as in a crash
        time.sleep(60)
    if kind == "recover":
        wait(lambda: window.project.recordings
             and window.project.recordings["a"].steps, "the recovery")
        print("PATH", window.project.path == os.path.abspath(path))
        print("SPLASH", [x.isVisible() for x in QApplication.topLevelWidgets()
                         if isinstance(x, QSplashScreen)])
        print("COPY", os.path.exists(window.recovery.path))
    else:
        wait(lambda: window.notice.text(), "the message")
        print("NOTICE", window.notice.text())
    print("CLOSED", window.close(), flush=True)
    return 0

QMessageBox.question = ask
QApplication.exec = staticmethod(play)
from strid.gui import main
code = main(sys.argv[2:])
print("CODE", code, flush=True)
"""


class TestExtensionDialog(WindowTestCase):
    """File > Extensions, where an extension is installed from a folder"""
    def setUp(self):
        super().setUp()
        from PySide6.QtWidgets import QMessageBox
        from strid.gui import _extension_list as ext
        from .test_gui_extensions import ExtensionTestCase
        self.ext = ext
        # A folder for files, and an empty folder with packages
        ExtensionTestCase.setUp(self)
        self.asked, self.answers = [], [QMessageBox.StandardButton.Yes]

        def question(parent, title, text, buttons, default):
            self.asked.append((text, default))
            return self.answers[-1]
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(QMessageBox, "question", question).start()
        mock.patch.object(ext, "find_standard_folder", lambda: None).start()
        mock.patch.object(ext, "find_obstacle", lambda: "").start()
        self.window.new_extensions.clear()
        self.window.actions_by_name["extensions"].trigger()
        self.process()
        from strid.gui._extension_dialog import ExtensionDialog
        self.dialog = self.window.findChildren(ExtensionDialog)[-1]
        self.addCleanup(self.dialog.close)

    def choose(self, folder):
        mock.patch.object(QFileDialog, "getExistingDirectory",
                          lambda *args: str(folder)).start()

    def wait_for(self, is_ready):
        stop = time.time() + 30
        while not is_ready() and time.time() < stop:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(is_ready())

    def find_titles(self):
        tree = self.dialog.tree
        return [tree.topLevelItem(i).text(0)
                for i in range(tree.topLevelItemCount())]

    def select(self, name):
        self.dialog.tree.setCurrentItem(self.dialog.tree.topLevelItem(
            self.find_titles().index(name)))

    def test_install(self):
        """One extension in a folder is installed by the console"""
        from PySide6.QtWidgets import QMessageBox
        from .test_gui_extensions import write_source
        dialog, ext, commands = self.dialog, self.ext, []

        def make_command(source, path):
            with open(path) as file:
                commands.append(file.read())
            return ("from strid.tests.test_gui_extensions import "
                    "add_package; add_package({0!r})".format(str(self.site)))
        mock.patch.object(ext, "make_command", make_command).start()
        self.assertFalse(dialog.restart_button.isVisible())
        self.choose(write_source(self.folder/"a"))
        dialog.folder_button.click()
        text, default = self.asked[0]
        self.assertIn("strid-cranes 1.2", text)
        self.assertIn("numpy, strid-rails", text)
        self.assertIn("Only install it if you trust", text)
        self.assertEqual(default, QMessageBox.StandardButton.Cancel)
        self.wait_for(lambda: self.window.new_extensions)
        self.assertEqual(dialog.row.state, ext.NEW)
        self.assertIn("numpy==", commands[0])
        self.assertIn("after a restart", dialog.text.text())
        self.assertTrue(dialog.restart_button.isVisible())
        self.assertEqual(dialog.install_button.text(), "&Install again...")
        # The restart closes the window, unless the user keeps it
        with mock.patch.object(self.window, "close") as close:
            dialog.restart_button.click()
        close.assert_called_once_with()
        self.assertFalse(self.window.restart_requested)

    def test_not_installed(self):
        """The command does not tell that it failed"""
        from PySide6.QtWidgets import QMessageBox
        from .test_gui_extensions import write_source
        dialog = self.dialog
        mock.patch.object(
            self.ext, "make_command", lambda *args: "print('No')").start()
        self.choose(write_source(self.folder/"a"))
        self.answers.append(QMessageBox.StandardButton.Cancel)
        dialog.folder_button.click()
        self.assertTrue(self.asked)
        self.assertIsNone(dialog._running)
        self.answers.pop()
        dialog.install_button.click()
        self.wait_for(lambda: "was not installed" in dialog.text.text())
        self.assertFalse(self.window.new_extensions)
        self.assertTrue(dialog.install_button.isEnabled())

    def test_broken(self):
        """It is installed, but can not be imported"""
        from .test_gui_extensions import add_package, write_source
        dialog, stamps = self.dialog, [None, ("1.2", 1)]
        mock.patch.object(
            self.ext, "make_command", lambda *args: "print('Yes')").start()
        mock.patch.object(
            self.ext, "find_stamp", lambda name: stamps.pop(0)).start()
        add_package(self.site, code="import not_a_module\n")
        self.choose(write_source(self.folder/"a"))
        dialog.folder_button.click()
        self.wait_for(lambda: "can not be used" in dialog.text.text())
        self.assertIn("uninstall", dialog.text.text())

    def test_browse(self):
        """Install asks for the folder when it is not known"""
        from .test_gui_extensions import PROJECT, write_source
        dialog, ext, folder = self.dialog, self.ext, self.folder
        mock.patch.object(ext, "find_installed", dict).start()
        mock.patch.object(ext, "find_obstacle", lambda: "Not here").start()
        dialog.update_list()
        self.assertEqual(self.find_titles(), sorted(ext.KNOWN))
        self.assertFalse(dialog.install_button.isEnabled())
        self.select("files")
        self.choose("")
        dialog.install_button.click()
        (folder/"empty").mkdir()
        self.choose(folder/"empty")
        dialog.install_button.click()
        self.assertIn("no extension of strid", dialog.text.text())
        # Another extension than the one which is selected
        self.select("files")
        self.choose(write_source(folder/"r"/"cranes"))
        dialog.install_button.click()
        self.assertIn("files is not in", dialog.text.text())
        self.assertEqual(dialog.row.name, "strid-files")
        self.assertIn("cranes", self.find_titles())
        # It is installed when it is found
        write_source(folder/"r"/"files", PROJECT.replace("cranes", "files"))
        self.choose(folder/"r")
        dialog.install_button.click()
        self.assertEqual(dialog.text.text(), "Not here.")
        self.assertFalse(self.asked)
        # The user chooses when there are several
        dialog.folder_button.click()
        self.assertIn("Version 1.2 is in", dialog.text.text())

    def test_keys(self):
        """The buttons have letters and tips, and Escape closes"""
        from PySide6.QtWidgets import QPushButton
        dialog = self.dialog
        buttons = dialog.findChildren(QPushButton)
        letters = [x.text()[x.text().index("&") + 1].lower()
                   for x in buttons]
        self.assertEqual(sorted(letters), ["c", "f", "i", "r"])
        for button in buttons[:3]:
            self.assertTrue(button.toolTip())
        if sys.platform != "darwin":  # macOS has no letters for buttons
            self.assertEqual(
                sorted(x.shortcut().toString() for x in buttons),
                ["Alt+C", "Alt+F", "Alt+I", "Alt+R"])
        with mock.patch.object(dialog, "reject") as reject:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.process()
        reject.assert_called_once_with()

    def test_started_without_extensions(self):
        from strid.gui._extensions import OFF
        with mock.patch.dict(os.environ, {OFF: "1"}):
            dialog = self.window.open_extensions()
            self.addCleanup(dialog.close)
            self.assertIn("--no-extensions", dialog.text.text())
            # Also with a row selected, as when macOS opens the window
            dialog.tree.setCurrentItem(dialog.tree.topLevelItem(0))
            self.assertIsNotNone(dialog.row)
            self.assertIn("--no-extensions", dialog.text.text())


@unittest.skipIf(QApplication is None, "The packages of strid[gui] are "
                 "not installed")
class TestStart(unittest.TestCase):
    """The whole program, with a folder for settings of its own"""
    def test_crash_and_start_again(self):
        with tempfile.TemporaryDirectory() as folder:
            script = os.path.join(folder, "session.py")
            with open(script, "w") as fp:
                fp.write(_SESSION)
            path = os.path.join(folder, "bridge.strid")
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            settings = dict(os.environ, HOME=folder, APPDATA=folder,
                            XDG_CONFIG_HOME=folder,
                            QT_QPA_PLATFORM="offscreen",
                            PYTHONIOENCODING="utf-8")
            settings["PYTHONPATH"] = os.pathsep.join(
                [root] + [x for x in [os.environ.get("PYTHONPATH")] if x])

            def start(kind, path):
                return subprocess.run(
                    [sys.executable, "-W", "ignore", script, kind, path],
                    env=settings, capture_output=True, text=True,
                    encoding="utf-8", timeout=150)
            first = start("crash", path)
            self.assertIn("STOPPED", first.stdout, first.stderr)
            self.assertNotEqual(first.returncode, 0)
            second = start("recover", path)
            lines = second.stdout.splitlines()
            message = second.stdout + second.stderr
            self.assertIn("ASKED Recover project", lines, message)
            for line in ("PATH True", "COPY True", "CLOSED True", "CODE 0",
                         "SPLASH [False]"):
                self.assertIn(line, lines, message)
            self.assertEqual(second.returncode, 0, message)
            # Nothing is left to recover, and the file does not exist
            third = start("missing", os.path.join(folder, "none.strid"))
            message = third.stdout + third.stderr
            self.assertNotIn("ASKED", third.stdout, message)
            self.assertIn("NOTICE", third.stdout, message)
            self.assertIn("CODE 0", third.stdout, message)


class TestDialogs(WindowTestCase):
    def test_parse_number(self):
        from strid.gui._forms import parse_number
        self.assertEqual(parse_number(" 1,5 "), 1.5)
        self.assertEqual(parse_number("1e3", int), 1000)
        self.assertIsNone(parse_number("", optional=True))
        for text in ("nan", "inf", "1e400", "1.000,5", "1 000", "-"):
            for kind in (float, int):
                with self.assertRaises(ValueError) as raised:
                    parse_number(text, kind, name="The order")
                self.assertIn("The order must be a", str(raised.exception))
                self.assertIn(repr(text), str(raised.exception))

    def test_import_dialog(self):
        from strid.gui._dialogs import ImportDialog
        path = os.path.join(self.folder.name, "data.csv")
        t = np.arange(self.y.shape[1])/self.fs
        with open(path, "w") as file:
            file.write("t;a;b;c;d;e\n")
            for i in range(500):
                file.write(";".join(repr(float(x)) for x in (
                    t[i], *self.y[:, i])) + "\n")
        dialog = ImportDialog(path, ["data"])
        self.assertEqual(dialog.name.text(), "data-2")
        # The column with the time is found
        self.assertEqual(dialog.message.text(), "")
        self.assertEqual(dialog.time_column.text(), "1")
        self.assertIn("5 channels, 500 samples at 30 Hz",
                      dialog.summary.text())
        self.assertEqual(dialog.table.columnCount(), 5)
        dialog.scale.setText("x")
        dialog.accept()
        self.assertIn("scale", dialog.message.text())
        self.assertEqual(dialog.command, "")
        dialog.scale.setText("2")
        dialog.accept()
        self.assertIn("time_column=0", dialog.command)
        self.assertIn("scale=2.", dialog.command)
        self.run_command(dialog.command)
        recording = self.project.recordings["data-2"]
        np.testing.assert_allclose(recording.data, 2*self.y[:, :500])
        self.assertEqual(recording.names, list("abcde"))

    def test_dialog_on_a_small_screen(self):
        """The buttons are on the screen, and the fields can be scrolled"""
        from strid.gui._dialogs import IdentificationDialog
        from strid.gui._forms import FormDialog

        def settle(dialog):
            for _ in range(200):
                QTest.qWait(10)
                if dialog._fits == 0:
                    return
            self.fail("The height of the dialog does not settle")
        project = Project()
        project.add_recording("frame", self.y, self.fs)
        for room, is_scrolled in ((2000, False), (420, True)):
            with mock.patch.object(FormDialog, "_find_room",
                                   lambda self: room):
                dialog = IdentificationDialog(project, "frame", None, {})
                dialog.show()
                settle(dialog)
                height = dialog.height()
                dialog.method.setCurrentIndex(
                    dialog.method.findData("plscf-psd"))
                settle(dialog)
                bar = dialog.scroll.verticalScrollBar()
                self.assertEqual(bar.maximum() > 0, is_scrolled)
                self.assertLessEqual(dialog.height(), room)
                self.assertLessEqual(dialog.buttons.geometry().bottom(),
                                     dialog.height())
                if is_scrolled:
                    # The wheel does not change the method by accident
                    box = dialog.method
                    point = box.rect().center()
                    event = QWheelEvent(
                        QPointF(point), QPointF(box.mapToGlobal(point)),
                        QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
                    QApplication.sendEvent(box, event)
                    self.assertEqual(box.currentData(), "plscf-psd")
                    self.assertGreater(bar.value(), 0)
                else:
                    self.assertGreater(dialog.height(), height)
                    dialog.method.setCurrentIndex(0)
                    settle(dialog)
                    self.assertEqual(dialog.height(), height)
                    # A height which the user has chosen is kept
                    dialog.resize(dialog.width(), height + 200)
                    QTest.qWait(50)
                    chosen = dialog.height()  # macOS keeps it on the screen
                    dialog.show_message("Something is wrong")
                    settle(dialog)
                    self.assertEqual(dialog.height(), max(
                        chosen, dialog.minimumSizeHint().height()))
                dialog.reject()

    def test_import_of_a_format_from_an_extension(self):
        """An extension adds a file format, and the import reads it"""
        from strid.gui import _readers
        from strid.gui._dialogs import ImportDialog
        from strid.gui._extensions import load_extensions
        formats, extra = dict(_readers.FORMATS), dict(_readers._EXTRA)

        def restore():
            _readers.FORMATS.clear()
            _readers.FORMATS.update(formats)
            _readers._EXTRA.clear()
            _readers._EXTRA.update(extra)
        self.addCleanup(restore)
        path = os.path.join(self.folder.name, "deck.lg1")
        np.savetxt(path, self.y[:2, :600].T)

        def find_variables(path):
            y = np.loadtxt(path)
            return {"span.north [g]": y[:, 0], "span.south [g]": y[:, 1],
                    "fs": 40.}

        def setup(window):
            strid.gui.add_file_format("logger", [".lg1"], find_variables)
        point = mock.Mock()
        point.name = "logger"
        point.load.return_value = setup
        self.assertEqual(load_extensions(self.window, [point]), ["logger"])
        self.run_command("project = Project()")
        shown, filters = [], []

        def accept(dialog):
            shown.append(dialog)
            dialog.accept()
            return dialog.result()

        def choose(parent, title, folder, filter):
            filters.append(filter)
            return [path], ""
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ImportDialog, "exec", accept).start()
        mock.patch.object(QFileDialog, "getOpenFileNames", choose).start()
        self.window.import_data()
        self.process()
        self.assertIn("*.lg1", filters[0])
        dialog = shown[0]
        self.assertEqual(dialog.format, "logger")
        texts = [dialog.variable.itemText(i)
                 for i in range(dialog.variable.count())]
        self.assertEqual(len(texts), 3)
        self.assertRegex(texts[1], "span.north .g. +600")
        self.assertTrue(dialog.variable.isVisibleTo(dialog))
        self.assertFalse(dialog.delimiter.isVisibleTo(dialog))
        recording = self.project.recordings["deck"]
        np.testing.assert_allclose(recording.data, self.y[:2, :600])
        self.assertEqual(recording.fs, 40.)
        self.assertEqual([(channel.name, channel.unit)
                          for channel in recording.channels],
                         [("north", "g"), ("south", "g")])

    def test_import_of_arrays_and_sheets(self):
        """The dialog for files with several arrays, and with sheets"""
        import scipy.io
        from strid.gui import _readers
        from strid.gui._dialogs import ImportDialog
        folder = self.folder.name
        path = os.path.join(folder, "arrays.mat")
        scipy.io.savemat(path, {"first": self.y[:2, :500].T,
                                "second": self.y[:, :900].T})
        dialog = ImportDialog(path)
        texts = [dialog.variable.itemText(i)
                 for i in range(dialog.variable.count())]
        self.assertEqual(texts[0], "Detect")
        self.assertRegex(texts[1], "first +500.2")
        dialog.fs.setText("30")
        # The pointer shows that the program is busy while the file is read
        read, shapes = _readers.read_file, []

        def watch(*args, **options):
            shapes.append(QApplication.overrideCursor().shape())
            return read(*args, **options)
        with mock.patch.object(_readers, "read_file", watch):
            dialog.update_preview()
        self.assertEqual(shapes, [Qt.CursorShape.WaitCursor])
        self.assertIsNone(QApplication.overrideCursor())
        for index, count in ((0, 5), (1, 2), (2, 5)):
            dialog.variable.setCurrentIndex(index)
            data = dialog.update_preview()
            self.assertEqual(len(data.data), count)
        dialog.accept()
        self.run_command(dialog.command)
        np.testing.assert_allclose(
            self.project.recordings["arrays"].data, self.y[:, :900])

        # The dialog stays when the file can not be read
        path = os.path.join(folder, "nothing.csv")
        with open(path, "w") as fp:
            fp.write("only text\n")
        dialog = ImportDialog(path)
        dialog.accept()
        self.assertEqual(dialog.command, "")
        self.assertNotEqual(dialog.message.text(), "")
        dialog = ImportDialog(os.path.join(folder, "missing.csv"))
        dialog.accept()
        self.assertIn("missing.csv", dialog.message.text())

        try:
            import openpyxl
        except ImportError:
            return
        path = os.path.join(folder, "sheets.xlsx")
        book = openpyxl.Workbook()
        book.active.title = "Notes"
        book.active.append(["Measured by me"])
        sheet = book.create_sheet("Data")
        sheet.append(["time", "a1", "a2"])
        for i in range(50):
            sheet.append([i/30, float(self.y[0, i]), float(self.y[1, i])])
        book.save(path)
        dialog = ImportDialog(path)
        self.assertEqual([dialog.sheet.itemText(i) for i in range(2)],
                         ["Notes", "Data"])
        dialog.accept()  # The first sheet has no numbers
        self.assertEqual(dialog.command, "")
        dialog.sheet.setCurrentText("Data")
        dialog.accept()
        self.run_command(dialog.command)
        recording = self.project.recordings["sheets"]
        self.assertEqual(recording.names, ["a1", "a2"])
        self.assertAlmostEqual(recording.fs, 30.)

    def test_identification_dialog(self):
        from strid.gui._dialogs import IdentificationDialog
        self.run_command('project.add_recording("frame", y, fs)')
        dialog = IdentificationDialog(self.project, "frame")
        self.assertEqual(dialog.name.text(), "ssi-cov")
        dialog.last.setText("400")
        dialog.accept()
        self.assertIn("block rows", dialog.message.text())
        dialog.last.setText("20")
        dialog.references.item(0).setCheckState(Qt.CheckState.Checked)
        dialog.method.setCurrentIndex(dialog.method.findData("ssi-data"))
        self.assertEqual(dialog.name.text(), "ssi-data")
        dialog.accept()
        self.assertEqual(dialog.message.text(), "")
        self.assertEqual(
            dialog.command.split("\n")[0],
            "project.add_identification('ssi-data', 'frame', "
            "method='ssi-data', orders=range(2, 21, 2), "
            "references=['ch1'])")
        self.run_command(dialog.command)
        self.run_command("gui.wait(60)")
        item = self.project.identifications["ssi-data"]
        self.assertEqual(item.result.orders.max(), 20)
        # Change it
        dialog = IdentificationDialog(self.project, identification=item)
        self.assertEqual(dialog.last.text(), "20")
        self.assertEqual(dialog.references.item(0).checkState(),
                         Qt.CheckState.Checked)
        dialog.name.setText("other")
        dialog.run.setChecked(False)
        dialog.accept()
        self.run_command(dialog.command)
        self.assertEqual(list(self.project.identifications), ["other"])

    def test_unsaved_changes(self):
        window = self.window
        self.run_command('project.add_recording("unsaved", y, fs)')
        answers = [QMessageBox.StandardButton.Cancel,
                   QMessageBox.StandardButton.Discard]
        question = QMessageBox.question
        QMessageBox.question = lambda *args: answers.pop(0)
        try:
            window.new_project()
            self.process()
            self.assertIn("unsaved", self.project.recordings)
            window.new_project()
            self.process()
            self.assertEqual(len(self.project.recordings), 0)
            self.assertEqual(answers, [])
        finally:
            QMessageBox.question = question


@unittest.skipIf(QApplication is None, "The packages of strid[gui] are "
                 "not installed")
class TestColors(unittest.TestCase):
    def test_dark_theme(self):
        """The texts can be read on a dark and on a light background"""
        from PySide6.QtGui import QColor, QPalette
        from strid.gui import _colors
        app = QApplication.instance() or QApplication([])
        before = app.palette()
        try:
            for dark, text, window in ((False, "#000000", "#efefef"),
                                       (True, "#ffffff", "#1e1e1e")):
                palette = QPalette(before)
                palette.setColor(QPalette.ColorRole.WindowText, QColor(text))
                palette.setColor(QPalette.ColorRole.Window, QColor(window))
                app.setPalette(palette)
                self.assertEqual(_colors.is_dark(), dark)
                for kind in ("hint", "inactive", "warning", "error"):
                    color = QColor(_colors.get_color(kind))
                    difference = color.lightness() - QColor(
                        window).lightness()
                    self.assertGreater(abs(difference), 90)
        finally:
            app.setPalette(before)


if __name__ == "__main__":
    unittest.main()
