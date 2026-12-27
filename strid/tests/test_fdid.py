# -*- coding: utf-8 -*-
import unittest
import numpy as np

from .._fdid import *
from ..utils import (
    Mode, ShearFrame, find_frf_matrix, modal_assurance_criterion)

class TestPolyReferenceLSCF(unittest.TestCase):
    def setUp(self):
        np.random.seed(1)
        self.y = np.random.normal(size=(6, 20))
        self.fs = 1.
        self.ix_ref = [0, 3]


class ShearFrameModes:
    """Shear frame with known modal properties and input at two dofs."""
    fs = 25.
    inputs = [0, 3]

    def setUp(self):
        self.sf = ShearFrame(4, 1e3, 1e6)
        modes = range(1, self.sf.n+1)
        self.w = np.array([self.sf.get_natural_frequency(r) for r in modes])
        self.sf.set_rayleigh_damping_matrix(self.w[[0, -1]], [.02, .02])
        self.xi = np.array(
            [self.sf.get_rayleigh_damping_ratio(r) for r in modes])
        self.v = [self.sf.get_mode_shape(r) for r in modes]

    def get_exact_frf(self, nf=513):
        """Receptance H=Y/U with the time convention exp(+i*omega*t)"""
        sf = self.sf
        w = 2*np.pi*np.linspace(0., self.fs/2, nf)
        H = np.array([np.linalg.inv(sf.K + 1j*wi*sf.C - wi**2*sf.M)
                      for wi in w])
        return np.moveaxis(H[:, :, self.inputs], 0, 2)

    def find_modes(self, order, H, **kwargs):
        N, D = PolyReferenceLSCF(H, self.fs, **kwargs).perform(order)
        with np.errstate(all="ignore"):  # The RMFD has poles at z=0
            modes = Mode.find_modes_from_rmfd(N, D, self.fs)
            return [m for m in modes if np.isfinite(m.w) and m.wd > 0.]

    def split_modes(self, modes):
        """Return the modes closest to the true modes, and the others"""
        physical = [min(modes, key=lambda m: abs(m.w-w)) for w in self.w]
        return physical, [m for m in modes if m not in physical]

    def assert_modes(self, modes, sgn_xi=1., rtol_w=1e-3, rtol_xi=1e-3):
        np.testing.assert_allclose([m.w for m in modes], self.w, rtol=rtol_w)
        np.testing.assert_allclose(
            [m.xi for m in modes], sgn_xi*self.xi, rtol=rtol_xi)
        for mode, v in zip(modes, self.v):
            self.assertGreater(modal_assurance_criterion(mode.v, v), .99)


class TestPolyReferenceLSCFExactFRF(ShearFrameModes, unittest.TestCase):
    def test_default_settings(self):
        modes, _ = self.split_modes(self.find_modes(8, self.get_exact_frf()))
        self.assert_modes(modes)

    def test_sgn_exp_basis_determines_sign_of_damping(self):
        H = self.get_exact_frf()
        for constrain_N0 in [True, False]:
            for sgn in [1, -1]:
                with self.subTest(sgn=sgn, constrain_N0=constrain_N0):
                    modes, _ = self.split_modes(self.find_modes(
                        8, H, sgn_exp_basis=sgn, constrain_N0=constrain_N0))
                    self.assert_modes(modes, sgn_xi=sgn)

    def test_default_settings_yield_unstable_spurious_poles(self):
        # Clear stabilization diagrams require that the spurious poles
        # caused by noise can be told from the physical by the damping.
        H = self.get_exact_frf()
        rng = np.random.default_rng(1)
        noise = rng.normal(size=H.shape) + 1j*rng.normal(size=H.shape)
        H = H + .02*np.sqrt(np.mean(np.abs(H)**2))*noise
        physical, spurious = self.split_modes(self.find_modes(20, H))
        self.assertTrue(all(m.xi > 0. for m in physical))
        self.assertGreater(len(spurious), 0)
        self.assertTrue(all(m.xi < 0. for m in spurious))


class TestFRFToModes(ShearFrameModes, unittest.TestCase):
    def test_default_settings(self):
        rng = np.random.default_rng(1)
        t = np.arange(2**17) / self.fs
        F = np.zeros((self.sf.n, t.size))
        F[self.inputs] = 1e3*rng.normal(size=(len(self.inputs), t.size))
        acc, _, _ = self.sf.simulate(t, F)
        acc += .01*acc.std()*rng.normal(size=acc.shape)
        H = find_frf_matrix(
            F[self.inputs], acc, fs=self.fs, nperseg=2**12)
        modes, _ = self.split_modes(self.find_modes(20, H))
        self.assert_modes(modes, rtol_w=2e-3, rtol_xi=.1)


if __name__ == "__main__":
    unittest.main()
