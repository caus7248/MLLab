import unittest

import numpy as np

from projects.recurrent_fd import attention_step, fit_gain


class RecurrentTests(unittest.TestCase):
    def test_periodic_stencil_and_mass(self):
        u = np.random.default_rng(42).normal(size=64)
        v = u.copy()
        for _ in range(50):
            v = attention_step(v, .4)
            u = .2*u + .4*(np.roll(u, 1) + np.roll(u, -1))
        np.testing.assert_allclose(v, u, atol=1e-14)
        self.assertAlmostEqual(v.sum(), u.sum())

    def test_nyquist(self):
        for r in (.49, .5, .51):
            u = (-1.)**np.arange(64)
            v = u
            for _ in range(50):
                v = attention_step(v, r)
            np.testing.assert_allclose(v, (1-4*r)**50 * u)

    def test_fitted_gain(self):
        self.assertEqual(fit_gain(64, 0), 0)
        self.assertLess(fit_gain(64, .5), .5)
        self.assertLess(abs(fit_gain(256, .5)-.5), abs(fit_gain(32, .5)-.5))
