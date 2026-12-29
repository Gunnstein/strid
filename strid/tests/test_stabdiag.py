# -*- coding: utf-8 -*-
import unittest
from unittest import mock
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from .. import *


class TestStabilizationDiagram(unittest.TestCase):
    def setUp(self):
        v = np.array([1., 2., 3.])
        # The first mode is stable, the frequency of the second changes
        self.modes = {
            order: [Mode(-1. + 60.j, v), Mode(-1. + (120.+20*order)*1.j, v)]
            for order in range(4)}
        self.plot()

    def plot(self):
        def figure(**kwargs):
            fig = Figure(**kwargs)
            FigureCanvasAgg(fig)
            return fig

        # Avoid dependency on an interactive backend
        with mock.patch("matplotlib.pyplot.figure", figure):
            self.stabdiag = StabilizationDiagram()
        self.stabdiag.plot(self.modes)
        self.stabdiag.figure.canvas.draw()

    def click(self, mode):
        order, = [o for o, ms in self.modes.items()
                  if any(m is mode for m in ms)]
        x, y = self.stabdiag.axes_plot.transData.transform((mode.f, order))
        MouseEvent("button_press_event", self.stabdiag.figure.canvas,
                   x, y, button=1)._process()

    def click_table(self, row, column=1, dblclick=False):
        self.stabdiag.figure.canvas.draw()
        table, = self.stabdiag.axes_table.tables
        bbox = table[row, column].get_window_extent()
        MouseEvent("button_press_event", self.stabdiag.figure.canvas,
                   (bbox.x0+bbox.x1)/2, (bbox.y0+bbox.y1)/2,
                   button=1, dblclick=dblclick)._process()

    def test_new_figure_for_repeated_name(self):
        backend = plt.get_backend()
        plt.switch_backend("agg")
        try:
            first = StabilizationDiagram("Name")
            second = StabilizationDiagram("Name")
            assert first.figure is not second.figure
            assert len(first.figure.axes) == len(second.figure.axes) == 3
            assert second.figure.get_label() == "Name"
        finally:
            plt.close("all")
            plt.switch_backend(backend)

    def test_find_stable_modes(self):
        stable = self.stabdiag.find_stable_modes(self.modes)
        assert stable[0] == []
        for order in (1, 2, 3):
            assert stable[order] == [self.modes[order][0]]

    def test_pick_and_remove(self):
        first, second = self.modes[2]
        self.click(second)
        self.click(first)
        assert self.stabdiag.picked_modes == [first, second]
        self.click(first)
        assert self.stabdiag.picked_modes == [second]
        self.click(second)
        assert self.stabdiag.picked_modes == []

    def highlighted(self):
        return [ln.mode for ln in self.stabdiag.axes_plot.lines
                if hasattr(ln, "mode")]

    def test_highlight_picked(self):
        first, second = self.modes[2]
        limits = self.stabdiag.axes_plot.axis()
        self.click(first)
        self.click(second)
        assert self.highlighted() == [first, second]
        line = self.stabdiag.axes_plot.lines[-1]
        assert line.get_markersize() == 2*self.stabdiag.markersize
        assert line.get_mec() == self.stabdiag.picked_edgecolor
        self.click(first)
        assert self.highlighted() == [second]
        assert self.stabdiag.axes_plot.axis() == limits

    def test_one_artist_for_each_color(self):
        # One artist for each pole is slow when there are many poles
        n_lines = len(self.stabdiag.axes_plot.lines)
        assert n_lines == 4  # Two groups of poles, and two in the legend

    def test_pick_closest_pole(self):
        # A stable and an unstable pole, both within reach of the click
        v = np.array([1., 2., 3.])
        stable = [Mode(-1. + 60.j, v) for _ in range(2)]
        close = Mode(-2. + 60.45j, v)
        self.modes = {10: [stable[0]], 11: [stable[1], close]}
        self.plot()
        self.stabdiag.axes_plot.set_xlim(5., 25.)
        self.stabdiag.figure.canvas.draw()
        self.click(close)
        assert self.stabdiag.picked_modes == [close]
        self.click(stable[1])
        assert self.stabdiag.picked_modes == [stable[1], close]

    def test_remove_from_table(self):
        first, second = self.modes[2]
        # The table is sorted by frequency, not by the order of the clicks
        self.click(second)
        self.click(first)
        self.click_table(0)
        assert self.stabdiag.picked_modes == [first, second]
        self.click_table(2)
        assert self.stabdiag.picked_modes == [first]
        assert self.highlighted() == [first]
        self.click(second)
        assert self.stabdiag.picked_modes == [first, second]
        self.click_table(1, column=4)
        self.click_table(1, column=0)
        assert self.stabdiag.picked_modes == []

    def column(self, i):
        table, = self.stabdiag.axes_table.tables
        n_rows = 1 + max(row for row, _ in table.get_celld())
        return [table[row, i].get_text().get_text() for row in range(n_rows)]

    def test_sort_table(self):
        first, second = self.modes[2]
        self.click(second)
        self.click(first)
        # Sorted by frequency, the first column is the order of the clicks
        assert self.column(0) == ["#", "2", "1"]
        assert self.column(1)[0] == "f [Hz]↑"
        self.click_table(0, column=1)
        assert self.column(0) == ["#", "2", "1"]
        self.click_table(0, column=1, dblclick=True)
        assert self.column(0) == ["#", "1", "2"]
        assert self.column(1)[0] == "f [Hz]↓"
        self.click_table(0, column=0, dblclick=True)
        assert self.column(0) == ["#↑", "1", "2"]
        self.click_table(0, column=0, dblclick=True)
        assert self.column(0) == ["#↓", "2", "1"]
        assert self.stabdiag.picked_modes == [first, second]
        # The row in the sorted table is removed
        self.click_table(1)
        assert self.stabdiag.picked_modes == [second]
        assert self.column(0) == ["#↓", "1"]

    def test_max_mac(self):
        shapes = [[1., 0., 0.], [0., 1., 0.], [0., 1., 1.]]
        self.modes = {1: [Mode(-1. + 60.j*(i+1), np.array(v))
                          for i, v in enumerate(shapes)]}
        self.plot()
        self.click(self.modes[1][0])
        assert self.column(4)[1:] == ["-"]
        self.click(self.modes[1][1])
        self.click(self.modes[1][2])
        assert self.column(4)[1:] == ["0.0", "50.0", "50.0"]

    def test_layout_unchanged_by_picking(self):
        axes = self.stabdiag.axes_plot
        before = axes.get_position().bounds
        self.click(self.modes[2][0])
        self.stabdiag.figure.canvas.draw()
        np.testing.assert_allclose(axes.get_position().bounds, before)

    def test_table_beside_plot(self):
        self.click(self.modes[2][0])
        self.stabdiag.figure.canvas.draw()
        table, = self.stabdiag.axes_table.tables
        bbox = table.get_window_extent()
        assert bbox.x0 > self.stabdiag.axes_plot.get_window_extent().x1
        assert bbox.x1 <= self.stabdiag.figure.bbox.x1


if __name__ == "__main__":
    unittest.main()
