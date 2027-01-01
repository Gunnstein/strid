# -*- coding: utf-8 -*-
"""Simulated measurements to try the program with

This module does not depend on Qt.
"""
import numpy as np
import strid

__all__ = ["make_example", "make_example_model"]


def make_example(storeys=5, duration=600., fs=30., seed=1):
    """Noisy accelerations of a shear frame under random loading

    The frame has 2 % damping in the first and last mode, as in example.py
    of strid, and the noise is 10 % of the response.

    Arguments
    ---------
    storeys : int
        Number of storeys, each with one sensor
    duration : float
        Length of the recording (s)
    fs : float
        Sampling rate (Hz)
    seed : int
        Seed of the random load and noise

    Returns
    -------
    y : 2darray
        Acceleration of each floor, from the lowest
    u : 2darray
        The load on each floor, without noise
    modes : list[strid.Mode]
        The exact modes of the frame
    """
    rng = np.random.default_rng(seed)
    frame = strid.utils.ShearFrame(storeys, 1e3, 1e6)
    numbers = range(1, storeys + 1)
    w = np.array([frame.get_natural_frequency(i) for i in numbers])
    frame.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
    xi = np.array([frame.get_rayleigh_damping_ratio(i) for i in numbers])
    t = np.arange(0., duration, 1/fs)
    u = rng.normal(size=(storeys, t.size))
    acc, _, _ = frame.simulate(t, u)
    y = acc + .1*acc.std()*rng.normal(size=acc.shape)
    modes = [strid.Mode(-xi[i]*w[i] + 1j*w[i]*np.sqrt(1 - xi[i]**2),
                        frame.get_mode_shape(i + 1)) for i in range(storeys)]
    return y, u, modes


def make_example_model(storeys=5):
    """Spatial model of the frame: two columns, sensors on the left one

    The sensors measure along the x axis at each floor, from the lowest.
    """
    spatial = strid.spatial
    left = [spatial.Node([0., 0., 3.*i]) for i in range(storeys + 1)]
    right = [spatial.Node([4., 0., 3.*i]) for i in range(storeys + 1)]
    elements = [spatial.LineElement(a, b)
                for nodes in (left, right) for a, b in zip(nodes, nodes[1:])]
    elements += [spatial.LineElement(a, b)
                 for a, b in zip(left[1:], right[1:])]
    # The frame moves along x, and a floor moves as one piece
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
