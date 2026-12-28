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
        axes = self.stabdiag.axes_plot
        line, = [ln for ln in axes.lines if getattr(ln, "mode", None) is mode]
        x, y = axes.transData.transform(
            (line.get_xdata()[0], line.get_ydata()[0]))
        MouseEvent("button_press_event", self.stabdiag.figure.canvas,
                   x, y, button=1)._process()

    def click_table(self, row, column=1):
        self.stabdiag.figure.canvas.draw()
        table, = self.stabdiag.axes_table.tables
        bbox = table[row, column].get_window_extent()
        MouseEvent("button_press_event", self.stabdiag.figure.canvas,
                   (bbox.x0+bbox.x1)/2, (bbox.y0+bbox.y1)/2,
                   button=1)._process()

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

    def test_remove_from_table(self):
        first, second = self.modes[2]
        line, = [ln for ln in self.stabdiag.axes_plot.lines
                 if getattr(ln, "mode", None) is second]
        size, color = line.get_markersize(), line.get_mec()
        # The table is sorted by frequency, not by the order of the clicks
        self.click(second)
        self.click(first)
        self.click_table(0)
        assert self.stabdiag.picked_modes == [first, second]
        self.click_table(2)
        assert self.stabdiag.picked_modes == [first]
        assert line.get_markersize() == size
        assert line.get_mec() == color
        self.click(second)
        assert self.stabdiag.picked_modes == [first, second]
        self.click_table(1, column=4)
        self.click_table(1, column=0)
        assert self.stabdiag.picked_modes == []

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
