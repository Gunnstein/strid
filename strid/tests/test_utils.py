# -*- coding: utf-8 -*-
import os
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
        self.assertEqual(modal_phase_collinearity([.3-.2j]), 1.)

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


class TestCorrelationMatrix(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        self.x = rng.normal(size=(2, 4000))
        self.y = rng.normal(size=(3, 4000)) + 5.

    def test_shape(self):
        R = find_correlation_matrix(self.x, self.y, 32)
        self.assertEqual(R.shape, (2, 3, 32))
        self.assertTrue(np.isrealobj(R))

    def test_equal_to_sum_of_products_in_one_segment(self):
        x, y = self.x[:, :64], self.y[:, :64]
        R = find_correlation_matrix(x, y, 32)
        x0 = x - x.mean(axis=1, keepdims=True)
        y0 = y - y.mean(axis=1, keepdims=True)
        for k in (0, 1, 7, 31):
            expected = x0[:, :64-k] @ y0[:, k:].T / (64 - k)
            np.testing.assert_allclose(R[:, :, k], expected, atol=1e-12)

    def test_unbiased_at_long_lags(self):
        x = np.random.RandomState(4).normal(size=200150)
        R = find_correlation_matrix(x[150:], x[:-150], 200)[0, 0]
        # y is x delayed by 150 samples, and the variance of x is 1
        np.testing.assert_allclose(R[150], 1., atol=.03)
        np.testing.assert_allclose(np.delete(R, 150), 0., atol=.03)

    def test_segment_not_longer_than_the_signals(self):
        R = find_correlation_matrix(self.x[:, :40], self.y[:, :40], 64)
        self.assertEqual(R.shape, (2, 3, 40))

    def test_wrong_maxlag(self):
        with self.assertRaises(ValueError):
            find_correlation_matrix(self.x, self.y, 0)


class TestModalCorrelationMatrix(unittest.TestCase):
    def setUp(self):
        self.fs = 20.
        rng = np.random.RandomState(2)
        self.modes = [
            Mode(2*np.pi*f*(-xi + 1j*np.sqrt(1 - xi**2)),
                 rng.normal(size=3) + .1j*rng.normal(size=3))
            for f, xi in ((1., .02), (2.5, .01), (2.6, .03))]
        g = rng.normal(size=(3, 2)) + 1j*rng.normal(size=(3, 2))
        k = np.arange(256)
        self.R = sum(
            2*np.real(g[r][:, None, None]*m.eigenvector[None, :, None]
                      * np.exp(m.eigenvalue/self.fs*k)[None, None, :])
            for r, m in enumerate(self.modes))
        self.parts = [
            2*np.real(g[r][:, None, None]*m.eigenvector[None, :, None]
                      * np.exp(m.eigenvalue/self.fs*k)[None, None, :])
            for r, m in enumerate(self.modes)]

    def test_exact_with_all_modes(self):
        found = find_modal_correlation_matrix(self.modes, self.R, self.fs)
        self.assertEqual(found.shape, self.R.shape)
        np.testing.assert_allclose(found, self.R, atol=1e-9)

    def test_noise_at_lag_zero_is_left_out(self):
        R = self.R.copy()
        R[:, :, 0] += 100.
        found = find_modal_correlation_matrix(self.modes, R, self.fs)
        np.testing.assert_allclose(found, self.R, atol=1e-8)

    def test_one_mode_explains_its_part(self):
        found = find_modal_correlation_matrix(
            self.modes[:1], self.R, self.fs)
        error = np.linalg.norm(found - self.parts[0])
        self.assertLess(error, .05*np.linalg.norm(self.parts[0]))
        self.assertGreater(np.linalg.norm(found - self.R),
                           .5*np.linalg.norm(self.R))

    def test_no_modes(self):
        found = find_modal_correlation_matrix([], self.R, self.fs)
        self.assertEqual(found.shape, self.R.shape)
        self.assertFalse(found.any())

    def test_simulated_shear_frame(self):
        sf = ShearFrame(4, 1e3, 1e6)
        w = np.array([sf.get_natural_frequency(r) for r in range(1, 5)])
        sf.set_rayleigh_damping_matrix(w[[0, -1]], [.02, .02])
        modes = [
            Mode(wr*(-sf.get_rayleigh_damping_ratio(r)
                     + 1j*np.sqrt(1 - sf.get_rayleigh_damping_ratio(r)**2)),
                 sf.get_mode_shape(r))
            for r, wr in zip(range(1, 5), w)]
        fs = 25.
        t = np.arange(0., 2000., 1/fs)
        y = sf.simulate(t, np.random.RandomState(3).normal(
            size=(4, t.size)))[0]
        R = find_correlation_matrix(y, y, 256)
        found = find_modal_correlation_matrix(modes, R, fs)
        rest = np.linalg.norm((found - R)[:, :, 1:])
        self.assertLess(rest, .2*np.linalg.norm(R[:, :, 1:]))
        # Without the first mode, much is left
        found = find_modal_correlation_matrix(modes[1:], R, fs)
        self.assertGreater(np.linalg.norm((found - R)[:, :, 1:]), 2*rest)


class TestMacMatrix(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.U = rng.normal(size=(4, 6)) + 1j*rng.normal(size=(4, 6))
        self.V = rng.normal(size=(3, 6)) + 1j*rng.normal(size=(3, 6))

    def test_same_as_one_at_a_time(self):
        mac = find_mac_matrix(self.U, self.V)
        self.assertEqual(mac.shape, (4, 3))
        for i, u in enumerate(self.U):
            for j, v in enumerate(self.V):
                self.assertAlmostEqual(
                    mac[i, j], modal_assurance_criterion(u, v))

    def test_with_itself(self):
        mac = find_mac_matrix(self.U)
        np.testing.assert_allclose(np.diag(mac), 1.)
        np.testing.assert_allclose(mac, mac.T)
        np.testing.assert_allclose(
            find_mac_matrix(self.U, 2j*self.U[::-1]), mac[:, ::-1])

    def test_raises(self):
        with self.assertRaises(ValueError):
            find_mac_matrix(self.U, self.V[:, :5])


class TestNormalizeModeShape(unittest.TestCase):
    def setUp(self):
        self.u = np.array([1., -3., 2.]) * np.exp(.7j)

    def test_max(self):
        v = normalize_mode_shape(self.u)
        np.testing.assert_allclose(v, [-1/3, 1., -2/3], atol=1e-12)

    def test_unit(self):
        v = normalize_mode_shape(self.u, "unit")
        self.assertAlmostEqual(np.linalg.norm(v), 1.)
        np.testing.assert_allclose(v*np.linalg.norm(self.u), self.u)

    def test_real(self):
        v = normalize_mode_shape(self.u, "real")
        np.testing.assert_allclose(
            v, np.array([-1., 3., -2.])/np.sqrt(14), atol=1e-12)
        v = normalize_mode_shape(np.array([1., -3., 2.]), "real")
        self.assertTrue(np.isrealobj(v))
        np.testing.assert_allclose(v, np.array([-1., 3., -2.])/np.sqrt(14))

    def test_dof(self):
        v = normalize_mode_shape(self.u, "dof", 2)
        np.testing.assert_allclose(v, [.5, -1.5, 1.], atol=1e-12)
        with self.assertRaises(ValueError):
            normalize_mode_shape(self.u, "dof")
        with self.assertRaises(ValueError):
            normalize_mode_shape([0., 1.], "dof", 0)
        with self.assertRaises(ValueError):
            normalize_mode_shape(self.u, "other")

    def test_mac_is_kept(self):
        for method in ("max", "unit", "real"):
            self.assertAlmostEqual(modal_assurance_criterion(
                self.u, normalize_mode_shape(self.u, method)), 1.)


class TestMergeModes(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.u = rng.normal(size=8) + .2j*rng.normal(size=8)
        self.names = list("abcdefgh")
        # Each part shares two channels with the one before
        self.parts = [[0, 1, 2, 3], [2, 3, 4, 5], [6, 4, 5, 7]]
        self.factors = [1., -3.j, .2 + .1j]

    def merge(self, u, parts=None, factors=None):
        parts = self.parts if parts is None else parts
        return merge_modes(
            [Mode((-.01 + 1j)*(k + 9.), factor*u[part])
             for k, (part, factor) in enumerate(zip(
                 parts, factors or self.factors))],
            [[self.names[i] for i in part] for part in parts])

    def test_exact(self):
        mode, channels = self.merge(self.u)
        self.assertEqual(channels, list("abcdefgh")[:6] + ["g", "h"])
        np.testing.assert_allclose(mode.eigenvector, self.u)
        self.assertAlmostEqual(mode.xi, .01/np.sqrt(1 + .01**2))
        self.assertAlmostEqual(mode.w, 10.*np.sqrt(1 + .01**2))

    def test_real(self):
        mode, _ = self.merge(self.u.real, factors=[2., -1., 5.])
        self.assertTrue(np.isrealobj(mode.eigenvector))
        np.testing.assert_allclose(mode.eigenvector, 2*self.u.real)

    def test_order_and_noise(self):
        rng = np.random.default_rng(1)
        shapes = [f*(self.u[part] + .02*rng.normal(size=4))
                  for part, f in zip(self.parts, self.factors)]
        results = []
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            mode, channels = merge_modes(
                [Mode(-.1 + 9j, shapes[k]) for k in order],
                [[self.names[i] for i in self.parts[k]] for k in order])
            u = mode.v[[channels.index(x) for x in self.names]]
            results.append(u)
            self.assertGreater(modal_assurance_criterion(u, self.u), .998)
            self.assertAlmostEqual(
                modal_assurance_criterion(u, results[0]), 1.)

    def test_one_part(self):
        mode, channels = self.merge(self.u, [[3, 1]])
        self.assertEqual(channels, ["d", "b"])
        np.testing.assert_allclose(mode.eigenvector, self.u[[3, 1]])

    def test_errors(self):
        zero = self.u.copy()
        zero[[4, 5]] = 0.
        for u, parts, text in (
                (self.u, [[0, 1], [1, 2], [3, 4]], "Part 3 shares no"),
                (self.u, [[0, 1], [2, 3], [2, 4]], "shares no"),
                (zero, None, "zero at the channels which part 3"),
                (self.u, [[0, 1], [1, 1]], "must be different")):
            with self.assertRaisesRegex(ValueError, text):
                self.merge(u, parts)
        with self.assertRaisesRegex(ValueError, "one number for each"):
            merge_modes([Mode(-.1 + 9j, self.u)], [["a", "b"]])
        with self.assertRaisesRegex(ValueError, "one list of channels"):
            merge_modes([], [])


class TestSpikes(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(0).normal(size=(4, 5000))
        self.expected = np.zeros(self.y.shape, dtype=bool)

    def test_find_and_remove(self):
        y, expected = self.y.copy(), self.expected
        expected[0, [50, 58, 3000]] = True
        expected[1, 100:102] = True
        expected[2, 0] = expected[2, -1] = True
        y[expected] = [30., -40., 1e6, 50., 60., -35., 45.]
        before = y.copy()
        np.testing.assert_array_equal(find_spikes(y), expected)
        out = remove_spikes(y)
        np.testing.assert_array_equal(y, before)
        np.testing.assert_array_equal(out[~expected], y[~expected])
        self.assertAlmostEqual(out[0, 50], .5*(y[0, 49] + y[0, 51]))
        self.assertAlmostEqual(out[1, 100], (2*y[1, 99] + y[1, 102])/3)
        self.assertEqual(out[2, 0], y[2, 1])
        self.assertEqual(out[2, -1], y[2, -2])

    def test_not_spikes(self):
        """Noise, steps, the start of a decay and rounded values"""
        t = np.arange(5000)/200.
        for x in (self.y, np.round(self.y), 0.*self.y,
                  np.cumsum(self.y, axis=1),
                  (np.where(t < 5., 0., np.exp(-.3*(t-5.))*np.sin(
                      20*(t-5.))) + 1e-5*self.y),
                  np.where(t < 5., 0., 10.) + self.y,
                  np.sin(2*np.pi*31.*t)[None], np.where(
                      t < 5., 0., np.exp(-3*(t-5.))*np.cos(90*t))[None]):
            self.assertFalse(find_spikes(x).any())

    def test_width(self):
        self.y[0, 100:104] = 50.
        np.testing.assert_array_equal(
            np.flatnonzero(find_spikes(self.y, width=4)[0]),
            [100, 101, 102, 103])

    def test_limit(self):
        self.y[0, 100] = 9.
        self.assertFalse(find_spikes(self.y).any())
        self.assertTrue(find_spikes(self.y, limit=4.)[0, 100])

    def test_wrong_values(self):
        missing = self.y.copy()
        missing[0, 0] = np.nan
        for y, values in ((self.y[0], {}), (self.y, dict(limit=0.)),
                          (self.y, dict(limit=np.nan)),
                          (self.y, dict(width=0)), (self.y, dict(width=1.5)),
                          (missing, {}), (self.y[:, :5], {})):
            with self.assertRaises(ValueError):
                find_spikes(y, **values)


class TestFindFreeDecay(unittest.TestCase):
    def setUp(self):
        self.fs = 100.
        self.t = np.arange(0., 30., 1/self.fs)

    def decay(self, f, xi, amplitude=1., phase=.3):
        wn = 2*np.pi*f
        wd = wn*np.sqrt(1-xi**2)
        return amplitude*np.exp(-xi*wn*self.t)*np.cos(wd*self.t + phase)

    def test_one_mode(self):
        for f_true, xi_true in ((2., .01), (.7, .05), (11.3, .002),
                                (5., .1)):
            y = self.decay(f_true, xi_true, 3.)
            f, xi, envelope, fit = find_free_decay(y, self.fs)
            # Few periods are used when the damping is high
            high = xi_true > .05
            self.assertAlmostEqual(f/f_true, 1., delta=1e-3)
            self.assertAlmostEqual(xi/xi_true, 1.,
                                   delta=3e-2 if high else 1e-2)
            self.assertEqual(envelope.shape, y.shape)
            self.assertEqual(fit.shape, y.shape)
            np.testing.assert_allclose(
                fit, 3.*np.exp(-xi_true*2*np.pi*f_true*self.t), rtol=.03,
                atol=.01)

    def test_noise_and_offset(self):
        rng = np.random.default_rng(0)
        y = self.decay(2., .01) + .02*rng.normal(size=self.t.size) + 4.
        f, xi, _, _ = find_free_decay(y, self.fs)
        self.assertAlmostEqual(f, 2., delta=.005)
        self.assertAlmostEqual(xi, .01, delta=.0005)

    def test_band(self):
        """One of two modes is taken out by the band"""
        y = self.decay(2., .01) + .8*self.decay(5., .02)
        f, xi, _, _ = find_free_decay(y, self.fs, band=(1., 3.))
        self.assertAlmostEqual(f, 2., delta=.005)
        self.assertAlmostEqual(xi, .01, delta=.0005)
        f, xi, _, _ = find_free_decay(y, self.fs, band=(4., 6.5))
        self.assertAlmostEqual(f, 5., delta=.01)
        self.assertAlmostEqual(xi, .02, delta=.001)

    def test_shear_frame(self):
        """Free decay of a structure from an initial displacement"""
        frame = ShearFrame(3, 1e3, 1e6)
        w = [frame.get_natural_frequency(i) for i in (1, 2, 3)]
        frame.set_rayleigh_damping_matrix([w[0], w[2]], [.02, .02])
        t = np.arange(0., 20., .01)
        d0 = frame.get_mode_shape(1).real
        y = frame.simulate(t, d0=d0)[0]
        f, xi, _, _ = find_free_decay(y[2], 100.)
        self.assertAlmostEqual(f, w2f(w[0]), delta=.01)
        self.assertAlmostEqual(xi, .02, delta=.0005)

    def test_raises(self):
        with self.assertRaises(ValueError):
            find_free_decay(np.zeros((2, 100)), 10.)
        with self.assertRaises(ValueError):
            find_free_decay(np.zeros(100), 10.)
        with self.assertRaises(ValueError):  # Less than three periods
            find_free_decay(self.decay(2., .01)[:120], self.fs)
        with self.assertRaises(ValueError):
            find_free_decay(self.decay(2., .01), self.fs, band=(3., 1.))
        with self.assertRaises(ValueError):
            find_free_decay(self.decay(2., .01), self.fs, band=(3., 60.))
        with self.assertRaises(ValueError):
            find_free_decay(self.decay(2., .01), self.fs, band=(3.,))
        y = self.decay(2., .01)
        y[100] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            find_free_decay(y, self.fs)


class TestModesFiles(unittest.TestCase):
    def setUp(self):
        import tempfile
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        rng = np.random.default_rng(0)
        self.modes = [
            Mode(complex(-.02*w, w*np.sqrt(1-.02**2)),
                 rng.normal(size=4) + 1j*rng.normal(size=4))
            for w in (9., 26.3, 41.)]
        self.channels = ["a1", "a2", "b, 1", "b2"]
        self.names = ["Bending", "Torsion", "Sway"]

    def check(self, path, modes, channels, names):
        import os
        path = os.path.join(self.folder, path)
        save_modes(path, modes, channels, names)
        loaded, loaded_channels, loaded_names = load_modes(path)
        self.assertEqual(loaded_channels, channels or [
            "ch{0}".format(i+1) for i in range(4)])
        self.assertEqual(loaded_names, names or [
            "Mode {0}".format(i+1) for i in range(len(modes))])
        self.assertEqual(len(loaded), len(modes))
        for a, b in zip(loaded, modes):
            self.assertAlmostEqual(a.f, b.f, 12)
            self.assertAlmostEqual(a.xi, b.xi, 12)
            np.testing.assert_array_equal(a.eigenvector, b.eigenvector)
        return path

    def test_json(self):
        self.check("a.json", self.modes, self.channels, self.names)
        self.check("b.json", self.modes, None, None)

    def test_csv(self):
        self.check("a.csv", self.modes, self.channels, self.names)
        self.check("b.csv", self.modes, None, None)

    def test_real_shapes(self):
        modes = [Mode(m.eigenvalue, m.eigenvector.real) for m in self.modes]
        for name in ("a.json", "a.csv"):
            path = self.check(name, modes, self.channels, self.names)
            self.assertTrue(np.isrealobj(load_modes(path)[0][0].eigenvector))

    def test_csv_from_spreadsheet(self):
        import os
        path = os.path.join(self.folder, "a.csv")
        with open(path, "w") as file:
            file.write("# From a finite element model\n")
            file.write("Name;Frequency;Damping;a1;a2\n")
            file.write("First;1,5;;0,5;1\n")
            file.write("Second;4,25;0,01;-1;0,5+0,1i\n")
        modes, channels, names = load_modes(path)
        self.assertEqual(channels, ["a1", "a2"])
        self.assertEqual(names, ["First", "Second"])
        self.assertAlmostEqual(modes[0].f, 1.5)
        self.assertAlmostEqual(modes[0].xi, 0.)
        self.assertAlmostEqual(modes[1].xi, .01)
        np.testing.assert_allclose(modes[1].eigenvector, [-1., .5+.1j])

    def test_raises(self):
        import os
        path = os.path.join(self.folder, "a.json")
        with open(path, "w") as file:
            file.write('{"modes": []}')
        with self.assertRaises(ValueError):
            load_modes(path)
        with self.assertRaises(ValueError):
            save_modes(path, self.modes, ["a", "b"])
        path = os.path.join(self.folder, "a.csv")
        with open(path, "w") as file:
            file.write("name,frequency,damping,a,b\nFirst,1.,0.,1.\n")
        with self.assertRaises(ValueError):
            load_modes(path)

    def test_files_from_spreadsheets(self):
        path = os.path.join(self.folder, "a.csv")
        for text, encoding in (
                ("name,frequency,damping,\u00f8,b\nM,1.5,0.02,1,-0.5\n",
                 "latin-1"),
                ("name,frequency,damping,\u00f8,b\nM,1.5,0.02,1,-0.5\n",
                 "utf-16"),
                ("name;frequency;damping;\u00f8;b;;\nM;1,5;0,02;1;-0,5;;\n"
                 ";;;;;;\n", "utf-8"),
                ("name,frequency [Hz],damping [%],\u00f8,b\n"
                 "M,1.5,2,1,-0.5\n", "utf-8"),
                ("name,frequency,damping,\u00f8,b\nM,1.5,2 %,1,-0.5\n",
                 "utf-8")):
            with open(path, "w", encoding=encoding) as file:
                file.write(text)
            modes, channels, names = load_modes(path)
            self.assertEqual((channels, names), (["\u00f8", "b"], ["M"]))
            self.assertAlmostEqual(modes[0].f, 1.5)
            self.assertAlmostEqual(modes[0].xi, .02)
            np.testing.assert_array_equal(modes[0].eigenvector, [1, -.5])

    def test_wrong_values_in_files(self):
        """A message with the name of the mode, not a mode of nan"""
        path = os.path.join(self.folder, "a.csv")
        for row, message in (
                ("1.5,2,1,1", "fraction"), ("0,0.02,1,1", "positive"),
                ("nan,0.02,1,1", "positive"), (",0.02,1,1", "missing"),
                ("1.5,0.02,,1", "missing"), ("1.5,0.02,nan,1", "missing"),
                ("x,0.02,1,1", "'x' is not a number")):
            with open(path, "w") as file:
                file.write("name,frequency,damping,a,b\nM7," + row + "\n")
            with self.assertRaisesRegex(ValueError, "^M7: .*" + message):
                load_modes(path)


class TestPSDMatrixOptions(unittest.TestCase):
    def test_same_as_scipy(self):
        """The spectra are found once for each channel, as scipy does it"""
        rng = np.random.default_rng(0)
        y = rng.normal(size=(3, 1001)).cumsum(axis=1) + 5.
        x = rng.normal(size=(2, 1001))
        for kwargs in (
                dict(), dict(fs=20., nperseg=100), dict(nperseg=101),
                dict(nperseg=128, noverlap=0, nfft=256, window="boxcar"),
                dict(nperseg=64, noverlap=50, scaling="spectrum"),
                dict(nperseg=100, nfft=151, detrend=False),
                dict(nperseg=100, detrend="linear"),
                dict(nperseg=100, average="median")):
            for a in (x, y):
                P = find_psd_matrix(a, y, **kwargs)
                expected = np.array([[scipy.signal.csd(i, j, **kwargs)[1]
                                      for j in y] for i in a])
                self.assertEqual(P.shape, expected.shape)
                self.assertLess(np.abs(P - expected).max(),
                                1e-12*np.abs(expected).max())


if __name__ == "__main__":
    unittest.main()
