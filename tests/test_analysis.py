"""tests/test_analysis.py: tests for the analysis module."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chaotic_pfc.stats import (
    area_summary,
    best_chaos_preserving,
    beta_curve,
    beta_summary,
    bootstrap_confidence,
    chaos_margin,
    compare_filter_types,
    correlation_matrix,
    export_summary_json,
    lmax_distribution,
    lmax_statistics,
    load_all_sweeps,
    optimal_parameters,
    rank_configurations,
    summary_table,
    sweet_spot_per_filter,
    top_k_per_filter,
    transition_boundary,
)
from chaotic_pfc.sweep import FILTER_TYPES, SweepResult, save_sweep


class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        # Write a few dummy sweeps
        rng = np.random.default_rng(0)
        for w, ft in [("hamming", "lowpass"), ("hamming", "highpass"), ("hann", "lowpass")]:
            h = rng.uniform(-0.5, 0.5, size=(3, 4))
            h[0, 0] = np.nan
            result = SweepResult(
                lambda_max=h,
                lambda_std=np.abs(h) * 0.1,
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.linspace(0.1, 0.9, 4),
                window=w,
                filter_type=ft,
                metadata={"n_discard": 10, "n_map": 50},
            )
            out = cls.root / f"{w} ({ft})" / "variables_lyapunov.npz"
            save_sweep(result, out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_area_summary(self):
        """Validate every field of AreaSummary with known data."""
        h = np.array([[0.1, -0.2, np.nan], [np.nan, 0.0, 0.5]], dtype=float)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 4),
            cutoff_grid=np.linspace(0.1, 0.9, 3),
            window="hamming",
            filter_type="lowpass",
        )
        s = area_summary(result)
        self.assertEqual(s["n_total"], 6)
        self.assertEqual(s["n_chaotic"], 2)  # 0.1, 0.5
        self.assertEqual(s["n_non_chaotic"], 2)  # -0.2, 0.0
        self.assertEqual(s["n_divergent"], 2)  # two NaN
        self.assertAlmostEqual(s["pct_chaotic"], 100 * 2 / 6, delta=0.15)
        self.assertAlmostEqual(s["pct_chaotic_finite"], 100 * 2 / 4, delta=0.15)

    def test_area_summary_all_divergent(self):
        h = np.full((2, 3), np.nan)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.zeros_like(h),
            num_taps_grid=np.arange(2, 4),
            cutoff_grid=np.linspace(0.1, 0.9, 3),
            window="hamming",
            filter_type="lowpass",
        )
        s = area_summary(result)
        self.assertEqual(s["n_chaotic"], 0)
        self.assertEqual(s["n_non_chaotic"], 0)
        self.assertEqual(s["n_divergent"], 6)
        self.assertAlmostEqual(s["pct_chaotic"], 0.0)
        self.assertAlmostEqual(s["pct_chaotic_finite"], 0.0)

    def test_lmax_statistics_chaotic(self):
        """Verify mean/std match known distribution and CI contains mean."""
        rng = np.random.default_rng(42)
        # 50 chaotic (positive), 30 periodic (negative), 20 NaN
        chaotic_vals = rng.uniform(0.01, 0.5, size=50)
        periodic_vals = rng.uniform(-0.5, -0.01, size=30)
        h = np.concatenate([chaotic_vals, periodic_vals, np.full(20, np.nan)])
        rng.shuffle(h)
        h = h.reshape(10, 10)

        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 12),
            cutoff_grid=np.linspace(0.1, 0.9, 10),
            window="hamming",
            filter_type="lowpass",
        )
        stats = lmax_statistics(result, region="chaotic", n_bootstrap=200, seed=42)
        self.assertEqual(stats["n_used"], 50)
        self.assertAlmostEqual(stats["mean"], 0.255, delta=0.1)
        self.assertAlmostEqual(stats["std"], 0.14, delta=0.1)
        self.assertGreater(stats["max"], stats["mean"])
        self.assertLess(stats["min"], stats["mean"])
        # CI should contain mean
        self.assertLessEqual(stats["ci_95_low"], stats["mean"])
        self.assertGreaterEqual(stats["ci_95_high"], stats["mean"])

    def test_lmax_statistics_all_finite(self):
        h = np.array([[0.1, -0.2], [np.nan, 0.5]], dtype=float)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 4),
            cutoff_grid=np.linspace(0.1, 0.9, 2),
            window="hamming",
            filter_type="lowpass",
        )
        stats = lmax_statistics(result, region="all_finite", n_bootstrap=50, seed=42)
        self.assertEqual(stats["n_used"], 3)

    def test_lmax_statistics_non_chaotic(self):
        h = np.array([[0.1, -0.2, -0.3], [np.nan, -0.5, -0.1]], dtype=float)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 4),
            cutoff_grid=np.linspace(0.1, 0.9, 3),
            window="hamming",
            filter_type="lowpass",
        )
        stats = lmax_statistics(result, region="non_chaotic", n_bootstrap=50, seed=42)
        self.assertEqual(stats["n_used"], 4)
        self.assertAlmostEqual(stats["max"], -0.1, delta=0.01)
        self.assertAlmostEqual(stats["min"], -0.5, delta=0.01)

    def test_lmax_statistics_few_points(self):
        """When fewer than 3 points, CI returns NaN."""
        h = np.array([[0.1, np.nan], [np.nan, np.nan]], dtype=float)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 4),
            cutoff_grid=np.linspace(0.1, 0.9, 2),
            window="hamming",
            filter_type="lowpass",
        )
        stats = lmax_statistics(result, region="chaotic", seed=42)
        self.assertEqual(stats["n_used"], 1)
        self.assertTrue(np.isnan(stats["ci_95_low"]))

    def test_lmax_statistics_invalid_region(self):
        h = np.array([[0.1]], dtype=float)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.array([2]),
            cutoff_grid=np.array([0.5]),
            window="hamming",
            filter_type="lowpass",
        )
        with self.assertRaises(ValueError):
            lmax_statistics(result, region="invalid")

    def test_summary_table(self):
        rows = summary_table(self.root)
        self.assertGreaterEqual(len(rows), 3)
        for row in rows:
            self.assertIn("pct_chaotic", row)
            self.assertIn("pct_non_chaotic", row)
            self.assertIn("pct_divergent", row)
            self.assertAlmostEqual(
                row["pct_chaotic"] + row["pct_non_chaotic"] + row["pct_divergent"],
                100.0,
                delta=0.15,
            )

    def test_best_chaos_preserving(self):
        top = best_chaos_preserving(self.root, top_n=2)
        self.assertEqual(len(top), 2)
        self.assertGreaterEqual(top[0]["pct_chaotic"], top[1]["pct_chaotic"])

    def test_compare_filter_types(self):
        cmp = compare_filter_types(self.root)
        self.assertIn("lowpass", cmp)
        self.assertIn("highpass", cmp)

    def test_optimal_parameters(self):
        params = optimal_parameters(self.root, window="hamming", top_n=3)
        self.assertGreater(len(params), 0)
        for p in params:
            self.assertEqual(p["window"], "hamming")

    def test_export_summary_json(self):
        out = self.root / "out.json"
        path = export_summary_json(self.root, out)
        self.assertTrue(path.exists())
        self.assertGreater(path.stat().st_size, 0)

    def test_beta_summary_empty(self):
        bs = beta_summary(self.root)
        self.assertEqual(bs, {})

    def test_beta_curve_empty(self):
        betas, _pct = beta_curve(self.root, "lowpass")
        self.assertEqual(len(betas), 0)

    def test_lmax_distribution(self):
        dist = lmax_distribution(self.root)
        self.assertIsInstance(dist, dict)
        expected_keys = {"hist", "edges", "mean", "std", "skewness", "n"}
        for ft in FILTER_TYPES:
            self.assertIn(ft, dist)
            if dist[ft]:
                self.assertEqual(set(dist[ft].keys()), expected_keys)
                self.assertIsInstance(dist[ft]["hist"], list)
                self.assertIsInstance(dist[ft]["edges"], list)
                self.assertIsInstance(dist[ft]["n"], int)

    def test_transition_boundary(self):
        num_taps_grid, cutoff_grid = transition_boundary(self.root, filter_type="lowpass")
        self.assertGreaterEqual(len(num_taps_grid), 0)
        self.assertEqual(len(num_taps_grid), len(cutoff_grid))

    def test_transition_boundary_no_data(self):
        num_taps_grid, _cutoffs = transition_boundary(self.root, filter_type="bandstop")
        self.assertEqual(len(num_taps_grid), 0)

    def test_chaos_margin(self):
        num_taps_grid, widths = chaos_margin(self.root, filter_type="lowpass")
        self.assertGreaterEqual(len(num_taps_grid), 0)
        self.assertEqual(len(num_taps_grid), len(widths))

    def test_chaos_margin_no_data(self):
        num_taps_grid, _widths = chaos_margin(self.root, filter_type="bandstop")
        self.assertEqual(len(num_taps_grid), 0)

    def test_correlation_matrix(self):
        corr = correlation_matrix(self.root)
        self.assertIn("n", corr)
        self.assertIn("order_vs_lmax", corr)
        self.assertIn("cutoff_vs_lmax", corr)
        self.assertGreater(corr["n"], 0)

    def test_bootstrap_confidence(self):
        ci = bootstrap_confidence(self.root, n_bootstrap=100)
        self.assertIsInstance(ci, dict)
        for ft in FILTER_TYPES:
            self.assertIn(ft, ci)

    def test_load_all_sweeps(self):
        loaded = load_all_sweeps(self.root)
        self.assertGreaterEqual(len(loaded), 3)

    def test_load_all_sweeps_cache_invalidation_and_copy(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            sr1 = SweepResult(
                lambda_max=np.array([[0.1]]),
                lambda_std=np.array([[0.01]]),
                num_taps_grid=np.array([2]),
                cutoff_grid=np.array([0.5]),
                window="hamming",
                filter_type="lowpass",
            )
            save_sweep(sr1, root / "Hamming (lowpass)" / "variables_lyapunov.npz")
            first = load_all_sweeps(root)
            self.assertEqual(len(first), 1)
            # Mutating the returned dict must not corrupt the cache
            first.clear()
            self.assertEqual(len(load_all_sweeps(root)), 1)

            # Adding a new .npz invalidates the cache key
            sr2 = SweepResult(
                lambda_max=np.array([[0.2]]),
                lambda_std=np.array([[0.02]]),
                num_taps_grid=np.array([3]),
                cutoff_grid=np.array([0.5]),
                window="hann",
                filter_type="highpass",
            )
            save_sweep(sr2, root / "Hann (highpass)" / "variables_lyapunov.npz")
            second = load_all_sweeps(root)
            self.assertEqual(len(second), 2)

    def test_rank_configurations(self):
        """Ranking with known chaotic counts should be in correct order."""
        rng = np.random.default_rng(0)
        results: dict[tuple[str, str], SweepResult] = {}
        for w, ft, n_chaotic in [
            ("hamming", "lowpass", 8),
            ("hann", "lowpass", 4),
            ("boxcar", "lowpass", 2),
        ]:
            n_total = 12
            h_pos = np.linspace(0.1, 0.5, n_chaotic)
            h_neg = np.linspace(-0.5, -0.01, n_total - n_chaotic)
            h_vals = np.concatenate([h_pos, h_neg])
            rng.shuffle(h_vals)
            h = h_vals.reshape(3, 4)
            results[(ft, w)] = SweepResult(
                lambda_max=h,
                lambda_std=np.abs(h) * 0.1,
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.linspace(0.1, 0.9, 4),
                window=w,
                filter_type=ft,
            )
        ranking = rank_configurations(results, bootstrap_seed=0)
        self.assertEqual(len(ranking), 3)
        self.assertEqual(ranking[0]["window"], "hamming")
        self.assertEqual(ranking[0]["rank"], 1)
        self.assertEqual(ranking[1]["rank"], 2)
        self.assertEqual(ranking[2]["rank"], 3)
        self.assertGreaterEqual(ranking[0]["n_chaotic"], ranking[1]["n_chaotic"])
        self.assertGreaterEqual(ranking[1]["n_chaotic"], ranking[2]["n_chaotic"])

    def test_rank_configurations_with_kaiser(self):
        """Kaiser sweeps get synthetic window key and beta field."""
        rng = np.random.default_rng(0)
        h_vals = np.concatenate([np.full(5, 0.2), np.full(7, -0.3)])
        rng.shuffle(h_vals)
        h = h_vals.reshape(3, 4)
        result = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 5),
            cutoff_grid=np.linspace(0.1, 0.9, 4),
            window="kaiser",
            filter_type="lowpass",
            metadata={"kaiser_beta": 3.5},
        )
        ranking = rank_configurations({("lowpass", "kaiser_3.50"): result}, bootstrap_seed=0)
        self.assertEqual(len(ranking), 1)
        self.assertEqual(ranking[0]["window"], "kaiser_3.50")
        self.assertAlmostEqual(ranking[0]["beta"], 3.5)

    def test_top_k_per_filter(self):
        """Each filter gets exactly k entries, sorted descending."""
        rng = np.random.default_rng(0)
        results: dict[tuple[str, str], SweepResult] = {}
        combos = [
            ("hamming", "lowpass", 8),
            ("hann", "lowpass", 4),
            ("boxcar", "lowpass", 2),
            ("bartlett", "lowpass", 6),
            ("hamming", "highpass", 5),
            ("hann", "highpass", 3),
        ]
        for w, ft, n_chaotic in combos:
            n_total = 12
            h_pos = np.linspace(0.1, 0.5, n_chaotic)
            h_neg = np.linspace(-0.5, -0.01, n_total - n_chaotic)
            h_vals = np.concatenate([h_pos, h_neg])
            rng.shuffle(h_vals)
            h = h_vals.reshape(3, 4)
            results[(ft, w)] = SweepResult(
                lambda_max=h,
                lambda_std=np.abs(h) * 0.1,
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.linspace(0.1, 0.9, 4),
                window=w,
                filter_type=ft,
            )
        top = top_k_per_filter(results, k=2, bootstrap_seed=0)
        self.assertIn("lowpass", top)
        self.assertIn("highpass", top)
        self.assertEqual(len(top["lowpass"]), 2)
        self.assertEqual(len(top["highpass"]), 2)
        self.assertGreaterEqual(top["lowpass"][0]["n_chaotic"], top["lowpass"][1]["n_chaotic"])

    def test_top_k_per_filter_fewer_than_k(self):
        """When fewer windows exist than k, return all available."""
        rng = np.random.default_rng(0)
        results: dict[tuple[str, str], SweepResult] = {}
        h_pos = np.linspace(0.1, 0.5, 5)
        h_neg = np.linspace(-0.5, -0.01, 7)
        h_vals = np.concatenate([h_pos, h_neg])
        rng.shuffle(h_vals)
        h = h_vals.reshape(3, 4)
        results[("bandpass", "hamming")] = SweepResult(
            lambda_max=h,
            lambda_std=np.abs(h) * 0.1,
            num_taps_grid=np.arange(2, 5),
            cutoff_grid=np.linspace(0.1, 0.9, 4),
            window="hamming",
            filter_type="bandpass",
        )
        top = top_k_per_filter(results, k=5, bootstrap_seed=0)
        self.assertEqual(len(top["bandpass"]), 1)

    def test_sweet_spot_per_filter(self):
        """Sweet spot finds the grid point with highest lambda_max."""
        h = np.array([[0.1, 0.9, np.nan], [0.3, 0.2, 0.8]], dtype=float)
        lambda_std = np.full_like(h, 0.05)
        result = SweepResult(
            lambda_max=h,
            lambda_std=lambda_std,
            num_taps_grid=np.arange(3, 5),
            cutoff_grid=np.array([0.1, 0.3, 0.5]),
            window="hamming",
            filter_type="lowpass",
            metadata={"n_initial": 50},
        )
        ss = sweet_spot_per_filter({("lowpass", "hamming"): result})
        self.assertIn("lowpass", ss)
        spot = ss["lowpass"]
        self.assertEqual(spot["n_z"], 2)
        self.assertAlmostEqual(spot["omega_c"], 0.3, delta=0.01)
        self.assertAlmostEqual(spot["lmax"], 0.9, delta=0.001)
        self.assertIsNotNone(spot["lmax_ci_95_low"])
        self.assertIsNotNone(spot["lmax_ci_95_high"])

    def test_sweet_spot_and_optimal_parameters_even_nz_for_odd_taps(self):
        """Highpass and bandstop use odd num_taps, so N_z = N_s - 1 is always even."""
        with TemporaryDirectory() as td:
            root = Path(td)
            h = np.array([[0.1, 0.8], [0.4, 0.9]], dtype=float)
            for ft in ("highpass", "bandstop"):
                sr = SweepResult(
                    lambda_max=h,
                    lambda_std=np.full_like(h, 0.01),
                    num_taps_grid=np.array([3, 7]),
                    cutoff_grid=np.array([0.2, 0.6]),
                    window="hamming",
                    filter_type=ft,
                    metadata={"n_initial": 25},
                )
                save_sweep(sr, root / f"Hamming ({ft})" / "variables_lyapunov.npz")
            sweeps = load_all_sweeps(root)
            ss = sweet_spot_per_filter(sweeps)
            for ft in ("highpass", "bandstop"):
                self.assertEqual(ss[ft]["n_z"], 6)
                self.assertEqual(ss[ft]["n_z"] % 2, 0)
            for entry in optimal_parameters(root, top_n=10):
                self.assertIn(entry["order"], (2, 6))
                self.assertEqual(entry["order"] % 2, 0)

    def test_sweet_spot_ci_none_when_no_metadata(self):
        """CI is None when n_initial is missing."""
        h = np.array([[0.5]], dtype=float)
        lambda_std = np.array([[0.1]])
        result = SweepResult(
            lambda_max=h,
            lambda_std=lambda_std,
            num_taps_grid=np.array([5]),
            cutoff_grid=np.array([0.3]),
            window="hann",
            filter_type="lowpass",
        )
        ss = sweet_spot_per_filter({("lowpass", "hann"): result})
        self.assertIsNone(ss["lowpass"]["lmax_ci_95_low"])
        self.assertIsNone(ss["lowpass"]["lmax_ci_95_high"])

    def test_bootstrap_confidence_empty(self):
        with TemporaryDirectory() as td:
            ci = bootstrap_confidence(Path(td), n_bootstrap=10)
            self.assertIsInstance(ci, dict)
            # All filter types present with empty entries
            for ft in FILTER_TYPES:
                self.assertIn(ft, ci)
                self.assertEqual(ci[ft], {})

    def test_round_half_up_percentages(self):
        """Exact count fractions round half-up from the integers."""
        from chaotic_pfc._rounding import pct
        from chaotic_pfc.stats._common import pct_round

        self.assertEqual(pct_round(434, 4000, 1), 10.9)
        self.assertEqual(pct_round(149, 2000, 1), 7.5)
        self.assertEqual(pct(626, 4000, 1), "15.7")
        self.assertEqual(pct(654, 4000, 1), "16.4")
        self.assertEqual(pct(194, 4000, 1), "4.9")
        self.assertEqual(pct(75, 2000, 1), "3.8")

        h_bp = np.full((40, 100), -0.1)
        h_bp.ravel()[:434] = 0.2
        sr_bp = SweepResult(
            lambda_max=h_bp,
            lambda_std=np.zeros_like(h_bp),
            num_taps_grid=np.arange(2, 42),
            cutoff_grid=np.linspace(0.01, 0.99, 100),
            window="kaiser",
            filter_type="bandpass",
            metadata={"kaiser_beta": 13.5},
        )
        self.assertEqual(area_summary(sr_bp)["pct_chaotic"], 10.9)

        h_hp = np.full((20, 100), -0.1)
        h_hp.ravel()[:149] = 0.2
        sr_hp = SweepResult(
            lambda_max=h_hp,
            lambda_std=np.zeros_like(h_hp),
            num_taps_grid=np.arange(3, 43, 2),
            cutoff_grid=np.linspace(0.01, 0.99, 100),
            window="kaiser",
            filter_type="highpass",
            metadata={"kaiser_beta": 11.5},
        )
        self.assertEqual(area_summary(sr_hp)["pct_chaotic"], 7.5)


if __name__ == "__main__":
    unittest.main()
