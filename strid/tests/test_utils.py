# -*- coding: utf-8 -*-
import numpy as np
import scipy.signal
import unittest

from ..utils import ShearFrame
from .. import *


class TestShearFrame(unittest.TestCase):
    def setUp(self):
        self.n = 5
        self.m = 1e3
        self.k = 1e6
        self.shear_frame = ShearFrame(self.n, self.m, self.k)

    def get_natural_frequencies(self):
        k, m, n = self.k, self.m, self.n
        freqs = np.array([
            2 * np.sqrt(k / m) * np.sin(np.pi / 2 * (2*r-1) / (2*n+1))
            for r in range(1, self.n+1)])
        return freqs

    def get_mode_shapes(self):
        Q = []
        for r in range(1, self.n+1):
            q = np.array([np.sin(i*np.pi*(2*r-1)/(2*self.n+1))
                      for i in range(1, self.n+1)])
            q /= np.linalg.norm(q, 2)
            Q.append(q)
        Q = np.array(Q).T
        return Q

    def test_sf_k(self):
        assert self.k == self.shear_frame.k

    def test_sf_m(self):
        assert self.m == self.shear_frame.m

    def test_sf_n(self):
        assert self.n == self.shear_frame.n

    def test_eigvals(self):
        fn_true = self.get_natural_frequencies()
        M, K = self.shear_frame.M, self.shear_frame.K
        l, Q = np.linalg.eig(np.linalg.solve(M, K))
        fn = np.sqrt(l)
        fn.sort()
        np.testing.assert_almost_equal(fn_true, fn)

    def test_eigvecs(self):
        M, K = self.shear_frame.M, self.shear_frame.K
        l, Q = np.linalg.eig(np.linalg.solve(M, K))
        n = np.argsort(l)
        Q = Q[:, n]
        Q_true = self.get_mode_shapes()
        np.testing.assert_almost_equal(np.abs(Q), np.abs(Q_true))


class TestUtils(unittest.TestCase):
    def test_find_rayleigh_damping_coeffs(self):
        ws = np.array([8., 22.])
        xis = np.array([.1, .24])
        a, b = find_rayleigh_damping_coeffs(ws, xis)
        xis_approx = .5*(a/ws + b*ws)
        np.testing.assert_almost_equal(xis, xis_approx)

    def test_w2f(self):
        assert w2f(np.pi) == .5

    def test_f2w(self):
       assert f2w(-1) == -2*np.pi

    def test_modal_scale_factor(self):
        u = np.array([1., -0.2])
        v = np.pi*u
        assert modal_scale_factor(u, v) == np.pi

    def test_modal_phase_collinearity(self):
        u1 = np.ones(10)*np.exp(1j*np.pi/4)
        u0 = u1*np.exp(1j*np.linspace(0, 2*np.pi, u1.size))
        for v, u in [(1., u1), (0.01, u0)]:
            self.assertAlmostEqual(modal_phase_collinearity(u), v, places=2)
            self.assertTrue(np.isrealobj(modal_phase_collinearity(u)))

    def test_mean_phase(self):
        mp = np.pi/4
        u1 = np.ones(10)*np.exp(1j*mp)
        self.assertAlmostEqual(mean_phase(u1), mp)

    def test_mean_phase_deviation(self):
        n = 10
        phases = np.array([1.]*5 + [-1.]*5)*np.pi/8
        u = np.ones(n) * np.exp(1.j*phases)
        self.assertAlmostEqual(mean_phase_deviation(u), np.pi/8)

    def test_norm2(self):
        assert norm2([1., 2., 1.]) == np.sqrt(6)

    def test_get_frequency_vector(self):
        n = 10
        fs = 8
        f = get_frequency_vector(fs, n)

        assert f[-1] == fs/2
        assert f[0] == 0.
        assert f.size == n

    def test_modal_assurance_criterion(self):
        u = np.array([7., 0., 0.])
        v = np.array([0., 1.+3j, 0.])


        assert modal_assurance_criterion(u, u) == 1.
        assert modal_assurance_criterion(u, -u) == 1.

        assert modal_assurance_criterion(v, v) == 1.
        assert modal_assurance_criterion(v, -v) == 1.

        assert modal_assurance_criterion(u, v) == 0.


        self.assertAlmostEqual(
            modal_assurance_criterion(u, u+v),
            (7*7)**2 / (7**2*norm2(u+v)**2))


class TestFindPSDMatrix(unittest.TestCase):
    def test_convention(self):
        # P[i, j] = E[conj(X_i) Y_j], i.e. the convention of scipy
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 1024))
        y = rng.normal(size=(3, 1024))
        P = find_psd_matrix(x, y, nperseg=1024, window="boxcar",
                            detrend=False, scaling="spectrum")
        X = np.fft.rfft(x) / 1024
        Y = np.fft.rfft(y) / 1024
        expected = np.einsum("ik,jk->ijk", X.conj(), Y)
        expected[:, :, 1:-1] *= 2  # One-sided spectrum
        np.testing.assert_allclose(P, expected, atol=1e-12)


class TestFindPSDMatrixElements(unittest.TestCase):
    def test_same_as_one_call_for_each_element(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2, 2000))
        y = rng.normal(size=(3, 2000))
        kwargs = dict(fs=10., nperseg=256, window="hamming")
        P = find_psd_matrix(x, y, **kwargs)
        expected = np.array([[scipy.signal.csd(xi, yj, **kwargs)[1]
                              for yj in y] for xi in x])
        self.assertEqual(P.shape, (2, 3, 129))
        np.testing.assert_allclose(P, expected, rtol=1e-12, atol=1e-15)


class TestFindPositivePSDMatrix(unittest.TestCase):
    def setUp(self):
        # Second channel is the first delayed by 2 samples
        rng = np.random.default_rng(1)
        x = rng.normal(size=20000)
        self.y = np.array([x, np.roll(x, 2)])
        self.nfft = 128
        self.R = np.fft.irfft(find_psd_matrix(
            self.y, self.y, nperseg=self.nfft//2, nfft=self.nfft,
            noverlap=0, window="boxcar"))

    def get_correlation(self, **kwargs):
        P = find_positive_psd_matrix(self.y, self.y, nfft=self.nfft, **kwargs)
        self.assertEqual(P.shape, (2, 2, self.nfft//2+1))
        return np.fft.irfft(P)

    def test_rectangular_window(self):
        R = self.get_correlation()
        n = self.nfft//2
        np.testing.assert_allclose(R[:, :, :n], self.R[:, :, :n], atol=1e-12)
        np.testing.assert_allclose(R[:, :, n:], 0., atol=1e-12)

    def test_exponential_window(self):
        R = self.get_correlation(window="exponential")
        win = .01**(np.arange(self.nfft) / self.nfft)
        np.testing.assert_allclose(R, self.R*win, atol=1e-12)

    def test_second_axis_is_response(self):
        # R[i, j] = E[y_i(t) y_j(t+lag)]
        R = self.get_correlation()
        self.assertEqual(np.argmax(np.abs(R[0, 1])), 2)
        self.assertGreater(np.abs(R[0, 1]).max(), 10*np.abs(R[1, 0]).max())

    def test_raises(self):
        with self.assertRaises(ValueError):
            find_positive_psd_matrix(self.y, self.y, window="hann")


class TestFindFRFMatrix(unittest.TestCase):
    def test_pure_delay(self):
        delay = 2
        rng = np.random.default_rng(1)
        u = rng.normal(size=(1, 20000))
        y = np.roll(u, delay, axis=1)
        f = np.linspace(0., .5, 129)
        expected = np.exp(-2j*np.pi*f*delay)
        for estimator in ["H1", "H2"]:
            with self.subTest(estimator=estimator):
                H = find_frf_matrix(
                    u, y, estimator=estimator, fs=1., nperseg=256)[0, 0]
                np.testing.assert_allclose(
                    np.angle(H / expected), 0., atol=.05)
                np.testing.assert_allclose(np.abs(H), 1., atol=.05)

    def test_mimo_correlated_inputs(self):
        rng = np.random.default_rng(1)
        e = rng.normal(size=(2, 200000))
        u = np.array([[1., 0.], [.6, .8]]) @ e

        # Non-symmetric system, first axis is output and second is input
        filters = [[([1., .5], [1., -.5]), ([0., .4], [1.])],
                   [([0., 0., .3], [1., .3]), ([1., -.3], [1., .4])]]
        y = np.array([
            sum(scipy.signal.lfilter(b, a, uj)
                for (b, a), uj in zip(row, u)) for row in filters])

        nperseg = 512
        w = np.linspace(0., np.pi, nperseg//2+1)
        expected = np.array([[scipy.signal.freqz(b, a, worN=w)[1]
                              for b, a in row] for row in filters])
        for estimator in ["H1", "H2"]:
            with self.subTest(estimator=estimator):
                H = find_frf_matrix(
                    u, y, estimator=estimator, fs=1., nperseg=nperseg)
                self.assertEqual(H.shape, expected.shape)
                # Constant detrending affects the lowest frequency lines
                H, G = H[:, :, 2:], expected[:, :, 2:]
                np.testing.assert_allclose(np.abs(H), np.abs(G), atol=.05)
                np.testing.assert_allclose(np.angle(H / G), 0., atol=.15)

    def test_raises(self):
        u, y = np.ones((1, 512)), np.ones((2, 512))
        with self.assertRaises(ValueError):
            find_frf_matrix(u, y, estimator="H2")
        with self.assertRaises(ValueError):
            find_frf_matrix(u, y, estimator="H3")


if __name__ == "__main__":
    unittest.main()
