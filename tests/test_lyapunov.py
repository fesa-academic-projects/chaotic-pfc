"""tests/test_lyapunov.py: Unit tests for Lyapunov exponent computation."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chaotic_pfc.dynamics.lyapunov import (
    _fixed_point,
    _pole_filter_coeffs,
    fixed_point_stability,
    lyapunov_henon2d,
    lyapunov_henon2d_ensemble,
    lyapunov_max_ensemble,
    lyapunov_max_pole_filtered,
)


class TestLyapunov(unittest.TestCase):
    def test_lyapunov_max_returns_expected_keys(self):
        result = lyapunov_max_pole_filtered(n_iter=200, n_discard=100)
        self.assertIsNotNone(result.lyapunov_max)
        self.assertIsNotNone(result.all_exponents)
        self.assertEqual(len(result.all_exponents), 4)

    def test_positive_exponent(self):
        result = lyapunov_max_pole_filtered(pole_radius=0.0, n_iter=500, n_discard=200)
        self.assertGreater(result.lyapunov_max, 0)

    def test_fixed_point_stability(self):
        info = fixed_point_stability()
        self.assertIn("eigenvalues", info)
        self.assertEqual(len(info["eigenvalues"]), 4)

    def test_henon2d_chaotic(self):
        res = lyapunov_henon2d(n_iter=300, n_discard=100)
        self.assertGreater(res.lyapunov_max, 0)

    def test_henon2d_fixed_points(self):
        res = lyapunov_henon2d(n_iter=100, n_discard=50)
        self.assertIsNotNone(res.fixed_point_p)
        self.assertIsNotNone(res.fixed_point_n)
        self.assertAlmostEqual(res.fixed_point_p[0], 0.8838962679253065, places=4)
        self.assertAlmostEqual(res.fixed_point_n[0], -1.5838962679253065, places=4)

    def test_fixed_point_rejects_pole_on_unit_circle(self):
        b, a = _pole_filter_coeffs(dc_gain=1.0, pole_radius=1.0, w0=0.0)
        with self.assertRaises(ValueError):
            _fixed_point(1.4, 0.3, b, a)

    def test_fixed_point_rejects_zero_gain(self):
        b, a = _pole_filter_coeffs(dc_gain=0.0, pole_radius=0.975, w0=0.0)
        with self.assertRaises(ValueError):
            _fixed_point(1.4, 0.3, b, a)


class TestLyapunovEnsemble(unittest.TestCase):
    def test_henon2d_shapes(self):
        r = lyapunov_henon2d_ensemble(n_iter=50, n_discard=30, n_initial=4, seed=0)
        self.assertGreaterEqual(len(r.lmax_per_ci), 4)

    def test_max_ensemble_shapes(self):
        r = lyapunov_max_ensemble(n_iter=50, n_discard=30, n_initial=3, seed=0)
        self.assertGreaterEqual(len(r.lmax_per_ci), 3)
        self.assertGreaterEqual(r.n_chaotic + r.n_stable, 1)

    def test_henon2d_ic_bounds(self):
        r = lyapunov_henon2d_ensemble(
            n_iter=50, n_discard=30, n_initial=5, seed=1, perturbation=0.1
        )
        lmax_arr = np.array(r.lmax_per_ci)
        self.assertEqual(lmax_arr.shape, (5,))
        self.assertTrue(np.isfinite(r.mean_lmax))

    def test_ensemble_aggregates_match(self):
        r = lyapunov_henon2d_ensemble(n_iter=100, n_discard=50, n_initial=6, seed=2)
        self.assertTrue(np.isfinite(r.mean_lmax))

    def test_determinism_with_seed(self):
        r1 = lyapunov_max_ensemble(n_iter=100, n_discard=50, n_initial=3, seed=42)
        r2 = lyapunov_max_ensemble(n_iter=100, n_discard=50, n_initial=3, seed=42)
        np.testing.assert_array_equal(r1.lmax_per_ci, r2.lmax_per_ci)
        self.assertAlmostEqual(r1.mean_lmax, r2.mean_lmax, places=10)

    def test_chaotic_average(self):
        r = lyapunov_max_ensemble(n_iter=500, n_discard=200, n_initial=4, seed=3, pole_radius=0.0)
        self.assertGreater(r.mean_lmax, 0)

    def test_csv_roundtrip(self):
        r = lyapunov_henon2d_ensemble(n_iter=100, n_discard=50, n_initial=4, seed=0)
        with TemporaryDirectory() as td:
            path = Path(td) / "out.csv"
            r.to_csv(path)
            self.assertTrue(path.exists())
            with path.open() as f:
                reader = csv.reader(f)
                header = next(reader)
                self.assertEqual(header[0], "ci")
                self.assertIn("lmax", header)
                rows = [next(reader) for _ in range(4)]
                self.assertEqual([row[0] for row in rows], ["1", "2", "3", "4"])

    def test_csv_roundtrip_4d(self):
        r = lyapunov_max_ensemble(n_iter=100, n_discard=50, n_initial=3, seed=0)
        with TemporaryDirectory() as td:
            path = Path(td) / "out4d.csv"
            r.to_csv(path)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

    def test_sample_ics_handles_negative_and_zero_components(self):
        from chaotic_pfc.dynamics.lyapunov import _sample_ics

        fp = np.array([1.0, -2.0, 0.0])
        ics = _sample_ics(fp, perturbation=0.1, n_initial=10, seed=42)
        self.assertEqual(ics.shape, (10, 3))
        self.assertTrue(np.all((ics[:, 0] >= 0.9) & (ics[:, 0] <= 1.1)))
        self.assertTrue(np.all((ics[:, 1] >= -2.2) & (ics[:, 1] <= -1.8)))
        np.testing.assert_array_equal(ics[:, 2], 0.0)

        # Negative dc_gain produces negative fixed-point components in 4-D ensemble
        r_neg = lyapunov_max_ensemble(dc_gain=-1.0, n_iter=20, n_discard=10, n_initial=2, seed=42)
        self.assertEqual(r_neg.initial_conditions.shape, (2, 4))

    def test_perturbation_validation_across_all_entrypoints(self):
        for fn in (
            lyapunov_max_pole_filtered,
            lyapunov_henon2d,
            lyapunov_max_ensemble,
            lyapunov_henon2d_ensemble,
        ):
            for bad in (0.0, -0.1):
                with self.assertRaisesRegex(ValueError, "perturbation must be > 0"):
                    fn(perturbation=bad, n_iter=10, n_discard=5)


if __name__ == "__main__":
    unittest.main()
