import unittest

import numpy as np
from numpy.testing import assert_allclose

import gibbs as g
import studies as st


class ResearchTests(unittest.TestCase):
    def test_fft(self):
        for n in (9, 400):
            x = np.arange(n)
            assert_allclose(g.reconstruct(g.fft_and_truncation(x, 0)), x, atol=1e-12)
        assert_allclose(g.truncate(np.ones(6), 2), [0, 0, 1, 1, 0, 0])

    def test_strict_inliers(self):
        self.assertEqual(g.l0_epsilon([0, 0, 0], [0, .5, .25], .5), 2)
        self.assertEqual(g.l0_epsilon([1], [-1], .1, magnitude=True), 1)
        self.assertEqual(g.l0_epsilon([1], [-1], .1), 0)

    def test_correlation(self):
        x = np.arange(10.)
        self.assertAlmostEqual(g.correlationcalc(x, 3 - 2*x), -1)
        self.assertTrue(np.isnan(g.correlationcalc(x, x*0)))

    def test_log_impulse(self):
        # Discrete second derivative of a unit-width Gaussian, radius 4.
        t = np.arange(-4, 5)
        kernel = np.exp(-t*t/2)
        derivative = (t*t - 1)*kernel/kernel.sum()
        x = np.zeros(31)
        y = x.copy()
        y[15] = 1
        self.assertAlmostEqual(g.hfen_calc(y, x, 1), sum(derivative**2))
        self.assertAlmostEqual(g.hfen_calc(y, x, 1, squared=False),
                               np.linalg.norm(derivative))
        self.assertEqual(g.hfen_calc(y, y), 0)

    def test_edges(self):
        x = np.array([0., 0., 1., 1., 0.])
        assert_allclose(g.laplace1d(x), [0, 1, -1, -1, 0])
        a = abs(g.laplace1d(x))
        self.assertAlmostEqual(g.beta_calculation(x, x),
                               sum((a-a.mean())**2)/np.sqrt(sum((a-a.mean())**4)))

    def test_gaussian_reference(self):
        row = next(st.study("gaussian", [60]))
        # Scalar MATLAB-style loop, independently build the truncated spectrum.
        spec = np.zeros(400)
        spec[60:340] = 80*np.sinc((np.arange(60, 340)-200)/5)

        def score(sigma):
            weights = np.exp(-(np.arange(400)-200)**2/(2*sigma**2))
            y = np.roll(np.fft.ifft(np.roll(spec*weights, 200)), 200)
            return sum(abs(abs(y)-st.X) < st.MAG_EPS)

        values = [score(i) for i in range(1, 151)]
        best = np.median(np.flatnonzero(values == np.max(values))+1)
        self.assertEqual(row["sigma"], best)
        self.assertEqual(row["search"], score(best))
        self.assertEqual(row["sigma60"], score(60))

    def test_butterworth(self):
        w = st.butterworth(4, .25)
        assert_allclose(w[[150, 200, 250]], [2**-.5, 1, 2**-.5])

    def test_metrics(self):
        spec = g.truncate(st.S, 60)
        base = g.reconstruct(spec)
        raw = g.metrics_calculation(st.X, base, base)
        self.assertEqual(len(raw), 13)
        self.assertAlmostEqual(raw[10].real, 1)
        normalized = g.metrics_normalization(st.X, spec, raw)
        assert_allclose(normalized[[0, 1, 5, 6, 7, 11]], 0, atol=1e-10)
        assert_allclose(normalized[[2, 3, 4, 8, 12]], 1, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
