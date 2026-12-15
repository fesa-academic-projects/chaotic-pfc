"""tests/test_compat_cli.py: End-to-end smoke tests for CLI subcommands.

Complements :mod:`tests.test_cli` (parser-level checks) by actually
executing each subcommand in-process via :func:`chaotic_pfc.cli.main`
and asserting that it exits cleanly and produces its declared artefact
(figure files for visual experiments, CSV tables for Lyapunov).

Each test runs in an isolated temporary CWD so that default output
paths like ``figures/`` (from :class:`PlotConfig`) land in the tmp
directory and do not pollute the working tree.
"""

import importlib.util
import os
import tempfile
import unittest
import warnings
from pathlib import Path

import pytest

from chaotic_pfc.cli import main

HAS_PLOTLY = importlib.util.find_spec("plotly") is not None

# matplotlib's Agg backend is chatty in headless tests; none of the
# warnings are actionable here.
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")


class _IsolatedCwdMixin:
    """Chdir into a fresh TemporaryDirectory for each test.

    Stored on ``self.workdir`` as a :class:`~pathlib.Path`. The original
    CWD is restored and the directory cleaned up automatically via
    :meth:`addCleanup`.
    """

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self._tmp.name)
        os.chdir(self.workdir)
        self.addCleanup(self._restore)

    def _restore(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def assertHasFigure(self, root=None):
        """Fail unless at least one PNG or SVG exists under *root*."""
        root = Path(root) if root is not None else self.workdir
        found = list(root.rglob("*.png")) + list(root.rglob("*.svg"))
        self.assertTrue(found, f"no figure (*.png or *.svg) found under {root}")


# ───────────────────────────────────────────────────────────────────────
# Experiment subcommands
# ───────────────────────────────────────────────────────────────────────


class TestAttractorsSmoke(_IsolatedCwdMixin, unittest.TestCase):
    def test_save_produces_figure(self):
        code = main(["run", "attractors", "--save", "--no-display", "--steps", "500"])
        self.assertEqual(code, 0)
        self.assertHasFigure()


class TestSensitivitySmoke(_IsolatedCwdMixin, unittest.TestCase):
    def test_save_runs(self):
        code = main(["run", "sensitivity", "--save", "--no-display", "--steps", "200"])
        self.assertEqual(code, 0)
        self.assertHasFigure()

    def test_custom_epsilon(self):
        code = main(
            [
                "run",
                "sensitivity",
                "--save",
                "--no-display",
                "--steps",
                "200",
                "--epsilon",
                "1e-8",
            ]
        )
        self.assertEqual(code, 0)


class TestCommIdealSmoke(_IsolatedCwdMixin, unittest.TestCase):
    def test_save_runs(self):
        code = main(["run", "comm-ideal", "--save", "--no-display", "--n-samples", "2000"])
        self.assertEqual(code, 0)
        self.assertHasFigure()

    def test_custom_mu(self):
        code = main(
            [
                "run",
                "comm-ideal",
                "--save",
                "--no-display",
                "--n-samples",
                "2000",
                "--mu",
                "0.02",
            ]
        )
        self.assertEqual(code, 0)


class TestCommFirSmoke(_IsolatedCwdMixin, unittest.TestCase):
    def test_default_flags(self):
        code = main(["run", "comm-fir", "--save", "--no-display", "--n-samples", "2000"])
        self.assertEqual(code, 0)
        self.assertHasFigure()

    def test_custom_cutoff_and_taps(self):
        code = main(
            [
                "run",
                "comm-fir",
                "--save",
                "--no-display",
                "--n-samples",
                "2000",
                "--cutoff",
                "0.3",
                "--num-taps",
                "31",
            ]
        )
        self.assertEqual(code, 0)


class TestCommOrderNSmoke(_IsolatedCwdMixin, unittest.TestCase):
    def test_save_runs(self):
        code = main(["run", "comm-order-n", "--save", "--no-display", "--n-samples", "2000"])
        self.assertEqual(code, 0)
        self.assertHasFigure()


class TestLyapunovSmoke(_IsolatedCwdMixin, unittest.TestCase):
    """Lyapunov saves CSV under --sweep-dir; --no-display is a no-op here."""

    def test_save_csv_with_small_ensemble(self):
        sweep_dir = self.workdir / "lyap_out"
        code = main(
            [
                "run",
                "lyapunov",
                "--save",
                "--no-display",
                "--n-ci",
                "3",
                "--n-iter",
                "500",
                "--n-discard",
                "100",
                "--output-dir",
                str(sweep_dir),
            ]
        )
        self.assertEqual(code, 0)
        csv_files = list(sweep_dir.rglob("*.csv"))
        self.assertTrue(csv_files, f"no CSV produced under {sweep_dir}")


# ───────────────────────────────────────────────────────────────────────
# run all, end-to-end pipeline smoke test
# ───────────────────────────────────────────────────────────────────────


class TestRunAllSmoke(_IsolatedCwdMixin, unittest.TestCase):
    """Exercise :mod:`cli.run_all` top-to-bottom in quick mode.

    This test is slow (tens of seconds) because it chains every
    subcommand in sequence, but it is the only path that actually
    covers ``cli/run_all.py``.
    """

    @pytest.mark.slow
    def test_run_all_quick(self):
        code = main(["run", "all", "--no-display", "--quick-sweep"])
        self.assertEqual(code, 0)

    def test_full_resolution_sweep_parameters(self):
        """The quick=False branch of ``_run_all_sweeps`` must pass the
        full-resolution defaults and leave the grids as None so
        ``run_sweep`` uses its own defaults."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np

        import chaotic_pfc.cli.run_all as run_all_mod

        calls: list[dict] = []

        def fake_run_sweep(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                lambda_max=np.zeros((1, 1)),
                display_name="Hamming (lowpass)",
                metadata={"n_map": kwargs.get("n_map", 3000)},
            )

        with (
            patch.object(run_all_mod, "run_sweep", fake_run_sweep),
            patch.object(run_all_mod, "save_sweep", lambda *a, **k: None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_all_mod._run_all_sweeps(
                shared={},
                quick=False,
                adaptive=False,
                n_map_min=500,
                tol=1e-3,
            )

        self.assertEqual(len(calls), 184)
        self.assertTrue(calls[0]["warmup"])
        self.assertTrue(all(not c["warmup"] for c in calls[1:]))
        for kwargs in calls:
            self.assertIsNone(kwargs["num_taps_grid"])
            self.assertIsNone(kwargs["cutoff_grid"])
            self.assertEqual(kwargs["n_discard"], 500)
            self.assertEqual(kwargs["n_map"], 3000)
            self.assertEqual(kwargs["n_initial"], 25)
            self.assertEqual(kwargs["bandwidth"], 0.05)
            self.assertFalse(kwargs["adaptive"])

    def test_to_namespace_has_all_required_fields(self):
        """Every CLI subcommand reachable from ``run all`` reads its args
        from a Namespace built by ``ExperimentConfig.to_namespace``. Each
        attribute the subcommands access must be present, otherwise
        ``run all`` fails with AttributeError mid-pipeline."""
        from chaotic_pfc.config import DEFAULT_CONFIG

        ns = DEFAULT_CONFIG.to_namespace()
        required = [
            "n_samples",
            "mu",
            "period",
            "cutoff",
            "num_taps",
            "internal_num_taps",
            "internal_cutoff",
            "steps",
            "epsilon",
            "n_iter",
            "n_discard",
            "pole_radius",
            "w0",
            "n_ci",
            "perturbation",
            "output_dir",
            "lang",
        ]
        missing = [f for f in required if not hasattr(ns, f)]
        self.assertFalse(missing, f"to_namespace missing fields: {missing}")


# ───────────────────────────────────────────────────────────────────────
# Adaptive flag, argument validation
# ───────────────────────────────────────────────────────────────────────
#
# The full happy-path of ``--adaptive`` (an actual sweep with early-stop)
# is exercised by the unit tests in test_sweep_orchestration.py; wiring is the only
# CLI-specific surface here, so we limit smoke coverage to the rejection
# paths (mutually-exclusive flag combinations).


class TestAdaptiveCliRejection(_IsolatedCwdMixin, unittest.TestCase):
    """Verify that incompatible flag combinations are rejected with exit 2."""

    def test_run_sweep_compute_quick_with_adaptive_rejected(self):
        """--quick already shrinks n_map; --adaptive on top is redundant."""
        code = main(["run", "sweep", "compute", "--quick", "--adaptive"])
        self.assertEqual(code, 2)

    def test_run_all_skip_sweep_with_adaptive_rejected(self):
        """--adaptive only affects the sweep step; --skip-sweep nullifies it."""
        code = main(["run", "all", "--no-display", "--skip-sweep", "--adaptive"])
        self.assertEqual(code, 2)

    def test_run_all_quick_with_adaptive_rejected(self):
        code = main(["run", "all", "--no-display", "--quick-sweep", "--adaptive"])
        self.assertEqual(code, 2)


# ───────────────────────────────────────────────────────────────────────
# Adaptive flag, happy-path on the run_compute wiring
# ───────────────────────────────────────────────────────────────────────


class TestSweepComputeAdaptiveWiring(_IsolatedCwdMixin, unittest.TestCase):
    """Verify --adaptive propagates from CLI args to run_sweep().

    Avoids invoking the full sweep (40×100 grid would take several
    minutes). Instead, calls run_compute() directly with a Namespace
    that mimics what argparse would build, after monkey-patching
    run_sweep to (1) record the kwargs it received and (2) return a
    minimal result. Exercises the actual wiring code without the
    numerical cost.
    """

    def test_adaptive_args_forwarded_to_run_sweep(self):
        """``run_compute`` must forward ``adaptive``/``n_map_min``/``tol``
        to :func:`chaotic_pfc.sweep.run_sweep`. We monkey-patch the
        symbol on the source module (``chaotic_pfc.sweep``); the CLI
        does ``from chaotic_pfc.sweep import run_sweep`` *inside*
        ``run_compute`` so the patch must precede that local import."""
        import argparse
        from unittest.mock import patch

        import numpy as np

        import chaotic_pfc.sweep as sweep_mod
        from chaotic_pfc.cli import sweep as cli_sweep

        captured: dict = {}

        def fake_run_sweep(**kwargs):
            captured.update(kwargs)
            # ``num_taps_grid`` / ``cutoff_grid`` may be None (run_sweep default
            # path) or an ndarray; avoid ``a or default`` because that
            # triggers an ambiguous-truth-value error on arrays.
            num_taps_grid = kwargs.get("num_taps_grid")
            if num_taps_grid is None:
                num_taps_grid = np.array([2, 3])
            cutoff_grid = kwargs.get("cutoff_grid")
            if cutoff_grid is None:
                cutoff_grid = np.array([0.5])
            n = len(num_taps_grid)
            m = len(cutoff_grid)
            h = np.full((n, m), 0.1)
            return sweep_mod.SweepResult(
                lambda_max=h,
                lambda_std=np.zeros_like(h),
                num_taps_grid=np.asarray(num_taps_grid),
                cutoff_grid=np.asarray(cutoff_grid),
                window=kwargs.get("window", "hamming"),
                filter_type=kwargs.get("filter_type", "lowpass"),
                n_iters_used=np.full((n, m), 700.0),
                metadata={"n_map": kwargs.get("n_map", 3000)},
            )

        ns = argparse.Namespace(
            window="hamming",
            filter_type="lowpass",
            all=False,
            quick=True,  # cheapest path; explicit (num_taps_grid/cutoff_grid) used
            kaiser_beta=5.0,
            sweep_dir=str(self.workdir / "data"),
            adaptive=False,
            n_map_min=500,
            tol=1e-3,
            no_display=True,
            save=False,
        )
        with (
            patch.object(sweep_mod, "run_sweep", fake_run_sweep),
            patch.object(sweep_mod, "save_sweep", lambda *a, **k: None),
        ):
            code = cli_sweep.run_compute(ns)
        self.assertEqual(code, 0)
        self.assertFalse(captured["adaptive"])
        self.assertNotIn("n_map_min", captured)  # not forwarded when adaptive=False

        # Now exercise the adaptive=True path with a non-quick grid.
        captured.clear()
        ns.quick = False
        ns.adaptive = True
        ns.n_map_min = 300
        ns.tol = 5e-4
        with (
            patch.object(sweep_mod, "run_sweep", fake_run_sweep),
            patch.object(sweep_mod, "save_sweep", lambda *a, **k: None),
        ):
            code = cli_sweep.run_compute(ns)
        self.assertEqual(code, 0)
        self.assertTrue(captured["adaptive"])
        self.assertEqual(captured["n_map_min"], 300)
        self.assertEqual(captured["tol"], 5e-4)


class TestSweepPlotSmoke(_IsolatedCwdMixin, unittest.TestCase):
    @pytest.mark.slow
    def test_run_sweep_plot_hamming_lowpass(self):
        # Sweep plot reads from versioned .npz files in the project's
        # data/ directory, not from the isolated temp CWD.
        proj_root = Path(__file__).resolve().parents[1]
        code = main(
            [
                "run",
                "sweep",
                "plot",
                "--window",
                "hamming",
                "--filter",
                "lowpass",
                "--no-display",
                "--sweep-dir",
                str(proj_root / "data" / "sweeps"),
                "--figures-dir",
                str(self.workdir / "figures"),
            ]
        )
        self.assertEqual(code, 0)


class TestAnalysisSmoke(_IsolatedCwdMixin, unittest.TestCase):
    @pytest.mark.slow
    def test_run_analysis(self):
        proj_root = Path(__file__).resolve().parents[1]
        code = main(
            [
                "run",
                "analysis",
                "--sweep-dir",
                str(proj_root / "data" / "sweeps"),
                "--json",
                str(self.workdir / "summary.json"),
            ]
        )
        self.assertEqual(code, 0)


class TestPlot3DSmoke(_IsolatedCwdMixin, unittest.TestCase):
    @pytest.mark.slow
    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_run_sweep_plot_3d(self):
        proj_root = Path(__file__).resolve().parents[1]
        code = main(
            [
                "run",
                "sweep",
                "plot-3d",
                "--sweep-dir",
                str(proj_root / "data" / "sweeps" / "kaiser"),
                "--figures-dir",
                str(self.workdir / "figures"),
            ]
        )
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
