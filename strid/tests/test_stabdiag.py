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
        canvas = self.stabdiag.figure.canvas
        canvas.draw()
        # A click draws the whole figure again, which takes most of the time
        # of the tests. The layout does not change, so the tests draw the
        # figure themselves where they need the positions of the table.
        self.num_draws = 0

        def draw_idle():
            self.num_draws += 1
        canvas.draw_idle = draw_idle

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

    def test_tolerances(self):
        # The frequency of the second mode changes by 20/140 from order 1
        # to 2, which is 14 %, and by 20/120 from order 0 to 1
        self.stabdiag.tolerances = {"f": .15, "xi": .15, "mac": .02}
        stable = self.stabdiag.find_stable_modes(self.modes)
        assert stable[2] == self.modes[2]
        assert stable[1] == [self.modes[1][0]]
        assert StabilizationDiagram.tolerances == {
            "f": .01, "xi": .05, "mac": .02}

    def test_find_stability_levels(self):
        v, w = np.array([1., 2., 3.]), np.array([1., -2., 3.])
        modes = {
            2: [Mode(-1. + 60.j, v)],
            4: [Mode(-1. + 60.j, v),       # The same pole
                Mode(-1. + 60.j, w),       # Another mode shape
                Mode(-2. + 60.j, v),       # Another damping
                Mode(-1. + 90.j, v)]}      # Another frequency
        levels = find_stability_levels(modes)
        assert levels[2].tolist() == [0]
        assert levels[4].tolist() == [3, 2, 1, 0]
        stable = find_stable_modes(modes)
        assert stable == {2: [], 4: [modes[4][0]]}
        # With wide tolerances for the damping and the mode shape
        levels = find_stability_levels(modes, tol_xi=1.5, tol_mac=1.)
        assert levels[4].tolist() == [3, 3, 3, 0]

    def test_find_mode_clusters(self):
        rng = np.random.default_rng(0)
        shapes = [np.array([1., 2., 3.]), np.array([1., -2., 1.]),
                  np.array([3., 0., -1.])]
        modes = {}
        for order in range(2, 22, 2):
            # Two physical modes with almost the same frequency, and a
            # third one from order 12
            poles = [Mode(-.2 + 2j*np.pi*5.00*(1 + 1e-4*order), shapes[0]),
                     Mode(-.2 + 2j*np.pi*5.02*(1 + 1e-4*order), shapes[1])]
            if order >= 12:
                poles.append(Mode(-.4 + 2j*np.pi*9., shapes[2] + .01*order))
            # Poles from noise, and poles which are not physical
            poles += [Mode(-rng.uniform(.1, 5.) + 2j*np.pi*rng.uniform(
                          1., 20.), rng.normal(size=3)) for _ in range(3)]
            poles += [Mode(.2 + 2j*np.pi*5., shapes[0]),
                      Mode(-.2 - 2j*np.pi*5., shapes[0])]
            modes[order] = poles
        clusters = find_mode_clusters(modes)
        assert len(clusters) == 3
        assert [len(cluster) for cluster in clusters] == [9, 9, 4]
        for cluster, f, shape in zip(clusters, (5., 5.02, 9.), shapes):
            orders = [order for order, _ in cluster]
            assert orders == sorted(orders)
            order, mode = find_cluster_mode(cluster)
            assert (order, mode) in cluster
            assert abs(mode.f - f) < .02
            assert modal_assurance_criterion(mode.v, shape) > .99
        # The third mode is in four of ten orders
        assert len(find_mode_clusters(modes, min_share=.5)) == 2
        # Without the mode shapes, the close modes are one cluster
        assert [len(cluster) for cluster in find_mode_clusters(
            modes, min_mac=0.)] == [18, 4]
        assert len(find_mode_clusters(modes, max_xi=.0068)) == 2
        # Only the third mode has exactly the same frequency in all orders
        assert len(find_mode_clusters(modes, stable_f=1e-9)) == 1
        assert find_mode_clusters({2: [], 4: []}) == []
        with self.assertRaises(TypeError):
            find_mode_clusters(modes, tol_xi=.1)
        # The pole of the highest order, when the shapes are the same
        assert find_cluster_mode(clusters[0])[0] == 20

    def test_find_similar_modes(self):
        a, b = np.array([1., 2., 3.]), np.array([1., -2., 1.])

        def make(f, v, xi=.01):
            return Mode(2*np.pi*f*(-xi + 1j*np.sqrt(1 - xi**2)), v)
        modes = {
            6: [make(5.02, b), make(5.01, 2*a), make(5.03, a + .5*b)],
            2: [make(5.2, a), make(4.98, a + .01*b, .02)],
            4: [make(5., b), make(5., np.ones(2))], 8: []}
        found = find_similar_modes(modes, make(5., a))
        assert [order for order, _ in found] == [2, 6]
        assert [x for _, x in found] == [modes[2][1], modes[6][1]]
        assert len(find_similar_modes(modes, make(5., a), min_mac=0.)) == 3
        assert find_similar_modes(modes, make(5., a), tol_f=.001) == []
        assert find_similar_modes({}, make(5., a)) == []

    def test_filter_modes(self):
        v = np.array([1., 2.])
        modes = {2: [Mode(-1. + 60.j, v), Mode(-1. - 60.j, v),
                     Mode(1. + 60.j, v)]}
        assert filter_modes(modes) == {2: modes[2][:1]}
        assert self.stabdiag.filter_modes(modes) == {2: modes[2][:1]}

    def test_pick_and_remove(self):
        first, second = self.modes[2]
        self.click(second)
        assert self.num_draws == 1  # The figure is drawn again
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

    def scroll(self, axes, step):
        x, y = axes.bbox.x0 + 20., axes.bbox.y1 - 40.
        MouseEvent("scroll_event", self.stabdiag.figure.canvas,
                   x, y, step=step)._process()

    def test_scroll_table(self):
        v = np.array([1., 2., 3.])
        modes = [Mode(-1. + 20.j*(i+1), v) for i in range(30)]
        self.modes = {1: modes}
        self.plot()
        axes = self.stabdiag.axes_table
        for mode in modes:
            self.click(mode)
        # The table is scrolled to the last mode, and is inside of the axes
        n_rows = len(self.column(0)) - 1
        assert self.column(0)[-1] == "30"
        table, = axes.tables
        self.stabdiag.figure.canvas.draw()
        assert n_rows < 30
        assert table.get_window_extent().y0 >= axes.bbox.y0
        self.scroll(axes, 1)
        assert self.column(0)[-1] == "27"
        # The row which is clicked is removed, not the one before scrolling
        self.click_table(n_rows)
        assert self.stabdiag.picked_modes == modes[:26] + modes[27:]
        for _ in range(12):
            self.scroll(axes, 1)
        assert self.column(0)[1] == "1"
        for _ in range(12):
            self.scroll(axes, -1)
        assert self.column(0)[-1] == "29"
        assert len(self.stabdiag.picked_modes) == 29

    def test_capture_scroll_in_table(self):
        modes = [Mode(-1. + 20.j*(i+1), np.ones(3)) for i in range(30)]
        self.modes = {1: modes}
        self.plot()
        canvas = self.stabdiag.figure.canvas
        canvas.capture_scroll = False  # Attribute of the ipympl canvas

        def move_to(axes):
            x, y = axes.bbox.x0 + 50., axes.bbox.y0 + 50.
            MouseEvent("motion_notify_event", canvas, x, y)._process()
            return canvas.capture_scroll

        self.click(modes[0])
        assert not move_to(self.stabdiag.axes_table)
        assert not move_to(self.stabdiag.axes_plot)
        for mode in modes[1:]:
            self.click(mode)
        assert not move_to(self.stabdiag.axes_plot)
        assert move_to(self.stabdiag.axes_table)
        assert not move_to(self.stabdiag.axes_plot)

    def test_scroll_does_not_pick(self):
        mode = self.modes[2][0]
        x, y = self.stabdiag.axes_plot.transData.transform((mode.f, 2))
        MouseEvent("scroll_event", self.stabdiag.figure.canvas,
                   x, y, step=1)._process()
        assert self.stabdiag.picked_modes == []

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
