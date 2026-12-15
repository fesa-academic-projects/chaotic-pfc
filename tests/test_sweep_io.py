"""Sweep I/O, path helpers and helpers."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chaotic_pfc.sweep import (
    FILTER_TYPES,
    SweepResult,
    _build_task_order,
    load_sweep,
    precompute_fir_bank,
    quick_sweep_params,
    run_sweep,
    save_sweep,
)

# ═══════════════════════════════════════════════════════════════════════════
# Catalogue sanity checks


class TestIO(unittest.TestCase):
    def test_round_trip_preserves_arrays(self):
        result = run_sweep(
            window="hann",
            filter_type="highpass",
            num_taps_grid=np.array([3, 5]),  # highpass requires odd num_taps_grid
            cutoff_grid=np.linspace(0.2, 0.8, 3),
            n_discard=20,
            n_map=100,
            n_initial=2,
            seed=0,
            warmup=False,
        )
        with TemporaryDirectory() as td:
            path = Path(td) / "sweep.npz"
            save_sweep(result, path)
            self.assertTrue(path.exists())

            loaded = load_sweep(path)
            np.testing.assert_array_equal(loaded.num_taps_grid, result.num_taps_grid)
            np.testing.assert_array_equal(loaded.cutoff_grid, result.cutoff_grid)
            self.assertEqual(loaded.window, "hann")
            self.assertEqual(loaded.filter_type, "highpass")
            self.assertEqual(loaded.display_name, "Hann (highpass)")

            # NaN-aware array equality
            both_nan = np.isnan(loaded.lambda_max) & np.isnan(result.lambda_max)
            equal = both_nan | (loaded.lambda_max == result.lambda_max)
            self.assertTrue(np.all(equal))

    def test_n_iters_used_round_trip(self):
        """``n_iters_used`` must survive a save/load round-trip."""
        result = run_sweep(
            window="hamming",
            filter_type="lowpass",
            num_taps_grid=np.arange(2, 5),
            cutoff_grid=np.linspace(0.2, 0.8, 4),
            n_discard=30,
            n_map=200,
            n_initial=3,
            seed=42,
            warmup=False,
            adaptive=True,
            n_map_min=50,
            tol=1e-2,
        )
        self.assertIsNotNone(result.n_iters_used)
        with TemporaryDirectory() as td:
            path = Path(td) / "adaptive.npz"
            save_sweep(result, path)
            loaded = load_sweep(path)
            self.assertIsNotNone(loaded.n_iters_used)
            np.testing.assert_array_equal(
                np.isnan(loaded.n_iters_used),
                np.isnan(result.n_iters_used),
            )
            finite = ~np.isnan(loaded.n_iters_used)
            np.testing.assert_array_equal(
                loaded.n_iters_used[finite],
                result.n_iters_used[finite],
            )


# ═══════════════════════════════════════════════════════════════════════════
# Adaptive Lyapunov early-stop
# ═══════════════════════════════════════════════════════════════════════════


class TestHelpers(unittest.TestCase):
    def test_quick_sweep_params_reduces_work(self):
        num_taps_grid_lp, _num_taps_grid_hp, cutoff_grid, params = quick_sweep_params()
        self.assertLess(len(num_taps_grid_lp), 10)
        self.assertLess(len(cutoff_grid), 20)
        self.assertIsInstance(params, dict)
        self.assertIn("n_discard", params)
        self.assertLess(params["n_discard"], 500)

    def test_build_task_order_covers_all_combos(self):
        num_taps_grid = np.arange(2, 5)
        tasks = _build_task_order(num_taps_grid, Ncut=4)
        self.assertEqual(len(tasks), len(num_taps_grid) * 4)
        self.assertEqual(tasks.ndim, 1)

    def test_build_task_order_empty(self):
        tasks = _build_task_order(np.array([]), Ncut=0)
        self.assertEqual(len(tasks), 0)

    def test_display_name_all_filter_types(self):
        for ft in FILTER_TYPES:
            result = SweepResult(
                lambda_max=np.zeros((2, 2)),
                lambda_std=np.zeros((2, 2)),
                num_taps_grid=np.array([3, 4]),
                cutoff_grid=np.array([0.2, 0.8]),
                window="hamming",
                filter_type=ft,
            )
            name = result.display_name
            self.assertIsInstance(name, str)
            self.assertGreater(len(name), 0)

    def test_load_sweep_no_niters(self):
        rng = np.random.default_rng(0)
        result = SweepResult(
            lambda_max=rng.uniform(-0.5, 0.5, size=(2, 2)),
            lambda_std=np.zeros((2, 2)),
            num_taps_grid=np.array([3, 4]),
            cutoff_grid=np.array([0.2, 0.8]),
            window="hamming",
            filter_type="lowpass",
        )
        with TemporaryDirectory() as td:
            path = Path(td) / "variables_lyapunov.npz"
            save_sweep(result, path)
            loaded = load_sweep(path)
            np.testing.assert_array_equal(loaded.lambda_max, result.lambda_max)

    def test_bandstop_odd_filter_raises(self):
        with self.assertRaises(ValueError):
            precompute_fir_bank(
                window="hann",
                filter_type="bandstop",
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.array([0.2, 0.8]),
            )

    def test_new_save_uses_json_string_without_pickle(self):
        result = SweepResult(
            lambda_max=np.array([[0.1, -0.2]]),
            lambda_std=np.array([[0.01, 0.02]]),
            num_taps_grid=np.array([3]),
            cutoff_grid=np.array([0.2, 0.8]),
            window="hamming",
            filter_type="lowpass",
            metadata={"n_discard": 500, "n_map": 3000, "kaiser_beta": 5.0},
        )
        with TemporaryDirectory() as td:
            path = Path(td) / "safe.npz"
            save_sweep(result, path)
            with np.load(path, allow_pickle=False) as raw:
                self.assertEqual(raw["metadata"].dtype.kind, "U")
            loaded = load_sweep(path)
            self.assertEqual(loaded.metadata, result.metadata)

    def test_pickled_object_array_is_rejected_without_executing_payload(self):
        class _Exploit:
            def __init__(self, target: Path) -> None:
                self.target = target

            def __reduce__(self):
                return (Path.write_text, (self.target, "pwned"))

        with TemporaryDirectory() as td:
            sentinel = Path(td) / "sentinel.txt"
            evil_npz = Path(td) / "Hamming (lowpass)" / "variables_lyapunov.npz"
            evil_npz.parent.mkdir(parents=True)
            np.savez(
                evil_npz,
                h=np.zeros((1, 1)),
                h_desvio=np.zeros((1, 1)),
                num_taps_grid=np.array([3]),
                cutoff_grid=np.array([0.5]),
                window=np.array("hamming"),
                filter_type=np.array("lowpass"),
                metadata=np.array([_Exploit(sentinel)], dtype=object),
            )
            with self.assertRaisesRegex(ValueError, "chaotic-pfc 0.8"):
                load_sweep(evil_npz)
            self.assertFalse(sentinel.exists(), "Pickled payload was executed!")

            # A pickled array outside metadata is rejected as well.
            evil_h = Path(td) / "evil_h.npz"
            np.savez(
                evil_h,
                h=np.array([_Exploit(sentinel)], dtype=object),
                h_desvio=np.zeros((1, 1)),
                num_taps_grid=np.array([3]),
                cutoff_grid=np.array([0.5]),
                window=np.array("hamming"),
                filter_type=np.array("lowpass"),
            )
            with self.assertRaises(ValueError):
                load_sweep(evil_h)
            self.assertFalse(sentinel.exists(), "Pickled h payload was executed!")

    def test_all_184_versioned_checkpoints_load(self):
        sweeps_dir = Path(__file__).resolve().parents[1] / "data" / "sweeps"
        paths = sorted(sweeps_dir.rglob("variables_lyapunov.npz"))
        self.assertEqual(len(paths), 184)
        for p in paths:
            sr = load_sweep(p)
            self.assertIn("n_map", sr.metadata)
