# -*- coding: utf-8 -*-
import gc
import itertools
import unittest
import weakref
import numpy as np
import scipy.linalg

from .._fdid import *
from ..utils import (
    Mode, ShearFrame, find_frf_matrix, find_positive_psd_matrix,
    modal_assurance_criterion)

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
        return self.perform(PolyReferenceLSCF(H, self.fs, **kwargs), order)

    def perform(self, plscf, order):
        N, D = plscf.perform(order)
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


def reference_plscf(H, fs, order, max_order, sgn_exp_basis=1.,
                    constrain_N0=True):
    """Direct implementation of pLSCF from the regression matrices X and Y

    Slow, but follows the equations in [Cauberghe2004] line by line.
    """
    No, Ni, Nf = H.shape
    Omega = np.exp(sgn_exp_basis*1j*np.pi*np.linspace(0., 1., Nf))

    def get_matrices(n, o):
        X = np.array([Omega**i for i in range(n+1)]).T
        Y = np.array([-np.kron(x, h) for x, h in zip(X, H[o].T)])
        return [(A.conj().T @ B).real for A, B in [(X, X), (X, Y), (Y, Y)]]

    M = 0.
    for o in range(No):
        R, S, T = get_matrices(max(order, max_order), o)
        M = M + T - S.T @ np.linalg.solve(R, S)
    m = order*Ni
    I = np.eye(Ni)
    if constrain_N0:
        A, B = M[Ni:m+Ni, Ni:m+Ni], M[Ni:m+Ni, :Ni]
        alpha = np.vstack([I, -np.linalg.solve(A, B)])
    else:
        A, B = M[:m, :m], M[:m, m:m+Ni]
        alpha = np.vstack([-np.linalg.solve(A, B), I])
    N = np.zeros((order+1, No, Ni))
    for o in range(No):
        R, S, _ = get_matrices(order, o)
        N[:, o] = -np.linalg.solve(R, S @ alpha)
    return N, alpha.reshape(order+1, Ni, Ni)


class TestPolyReferenceLSCFMatrices(ShearFrameModes, unittest.TestCase):
    """N and D from the efficient assembly, and reuse of the matrices"""
    max_order = 12

    def get_frf(self, Ni=2):
        self.inputs = list(range(Ni))
        H = self.get_exact_frf(nf=129)
        rng = np.random.default_rng(1)
        noise = rng.normal(size=H.shape) + 1j*rng.normal(size=H.shape)
        return H + .02*np.sqrt(np.mean(np.abs(H)**2))*noise

    def assert_equal_results(self, actual, desired):
        for a, d in zip(actual, desired, strict=True):
            self.assertEqual(a.shape, d.shape)
            self.assertLess(np.linalg.norm(a-d), 1e-6*np.linalg.norm(d))

    def test_equal_to_reference(self):
        for Ni, sgn, constrain_N0 in itertools.product(
                [1, 3], [1, -1], [True, False]):
            H = self.get_frf(Ni)
            kwargs = dict(sgn_exp_basis=sgn, constrain_N0=constrain_N0)
            plscf = PolyReferenceLSCF(H, self.fs, **kwargs)
            # The last order is higher than `max_order`
            for order in [1, 5, self.max_order, self.max_order+2]:
                with self.subTest(Ni=Ni, order=order, **kwargs):
                    N, D = plscf.perform(order, max_order=self.max_order)
                    self.assertEqual(N.shape, (order+1, 4, Ni))
                    self.assertEqual(D.shape, (order+1, Ni, Ni))
                    self.assert_equal_results((N, D), reference_plscf(
                        H, self.fs, order, self.max_order, **kwargs))

    def test_only_denominator(self):
        H = self.get_frf()
        D = PolyReferenceLSCF(H, self.fs).perform(
            5, max_order=self.max_order, return_numerator=False)
        _, D_ref = reference_plscf(H, self.fs, 5, self.max_order)
        self.assert_equal_results([D], [D_ref])

    def test_reused_instance_is_equal_to_new_instance(self):
        H = self.get_frf()
        calls = {  # (order, max_order)
            "increasing order": [(2, 12), (6, 12), (12, 12)],
            "decreasing order": [(12, 12), (6, 12), (2, 12)],
            "increasing max_order": [(6, 8), (6, 12), (6, 16)],
            "decreasing max_order": [(6, 16), (6, 12), (6, 8)],
            "order above max_order": [(6, 8), (10, 8), (6, 8)],
        }
        for name, args in calls.items():
            plscf = PolyReferenceLSCF(H, self.fs)
            for order, max_order in args:
                with self.subTest(name, order=order, max_order=max_order):
                    new = PolyReferenceLSCF(H, self.fs)
                    self.assert_equal_results(
                        plscf.perform(order, max_order=max_order),
                        new.perform(order, max_order=max_order))

    def test_instance_is_released(self):
        plscf = PolyReferenceLSCF(self.get_frf(), self.fs)
        plscf.perform(5, max_order=self.max_order)
        ref = weakref.ref(plscf)
        del plscf
        gc.collect()
        self.assertIsNone(ref())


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


class TestPositivePSDToModes(ShearFrameModes, unittest.TestCase):
    """Output only identification, white noise load at the top dof only.

    The load must not be proportional to the mass matrix, otherwise both
    axes of the PSD matrix yield the mode shapes.
    """
    def get_exact_positive_psd(self, nlags=2048):
        """Positive lag PSD of displacements, same axes as in strid"""
        A, B, C, _ = self.sf.get_state_space_matrices()
        B, C = B[:, [-1]], C[-self.sf.n:]
        X = scipy.linalg.solve_continuous_lyapunov(A, -B@B.T)
        Ad = scipy.linalg.expm(A/self.fs)
        R = []
        for _ in range(nlags):
            R.append((C@X@C.T).T)  # R[lag][i, j] = E[y_i(t) y_j(t+lag)]
            X = Ad@X
        return np.moveaxis(np.fft.rfft(R, n=2*nlags, axis=0), 0, 2)

    def test_exact_psd(self):
        S = self.get_exact_positive_psd()
        plscf = PolyReferenceLSCF.from_psd(S, self.fs)
        modes, _ = self.split_modes(self.perform(plscf, 2))
        self.assert_modes(modes)

    def test_exact_psd_single_reference(self):
        S = self.get_exact_positive_psd()[[-1]]
        plscf = PolyReferenceLSCF.from_psd(S, self.fs)
        self.assertEqual((plscf.No, plscf.Ni), (self.sf.n, 1))
        modes, _ = self.split_modes(self.perform(plscf, 8))
        self.assert_modes(modes)

    def test_from_psd_passes_settings(self):
        S = self.get_exact_positive_psd(nlags=16)
        plscf = PolyReferenceLSCF.from_psd(
            S, self.fs, sgn_exp_basis=-1, constrain_N0=False)
        self.assertEqual(plscf.sgn_exp_basis, -1)
        self.assertFalse(plscf.constrain_N0)

    def test_simulated_response(self):
        rng = np.random.default_rng(1)
        t = np.arange(2**17) / self.fs
        F = np.zeros((self.sf.n, t.size))
        F[-1] = 1e3*rng.normal(size=t.size)
        acc, _, _ = self.sf.simulate(t, F)
        S = find_positive_psd_matrix(acc, acc, nfft=2**12)
        plscf = PolyReferenceLSCF.from_psd(S, self.fs)
        modes, _ = self.split_modes(
            [m for m in self.perform(plscf, 12) if 0. < m.xi < .1])
        self.assert_modes(modes, rtol_w=5e-3, rtol_xi=.25)


if __name__ == "__main__":
    unittest.main()
