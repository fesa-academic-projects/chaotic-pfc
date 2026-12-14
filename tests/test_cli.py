"""tests/test_cli.py: Smoke tests for the unified CLI parser."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import pytest

from chaotic_pfc.cli import build_parser, main


class TestParserStructure(unittest.TestCase):
    """Ensure the parser tree matches what README and help text promise."""

    def test_build_parser_returns_parser(self):
        parser = build_parser()
        self.assertIsNotNone(parser)

    def test_no_args_prints_help_and_returns_2(self):
        """Invocation with no subcommand should not crash; it should show help."""
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            code = main([])
        self.assertEqual(code, 2)
        self.assertIn("chaotic-pfc", buf_out.getvalue())

    def test_version_flag(self):
        """--version prints version and exits 0 (argparse convention)."""
        from chaotic_pfc._version import __version__

        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn(__version__, buf.getvalue())


class TestExperimentsRegistered(unittest.TestCase):
    """Every promised subcommand must parse without errors."""

    EXPERIMENTS = (
        "attractors",
        "sensitivity",
        "comm-ideal",
        "comm-fir",
        "comm-order-n",
        "lyapunov",
        "sweep",
        "analysis",
        "paper-figures",
        "all",
    )

    def test_each_experiment_help_parses(self):
        """`chaotic-pfc run <exp> --help` must succeed for every subcommand."""
        for exp in self.EXPERIMENTS:
            with self.subTest(experiment=exp):
                buf = io.StringIO()
                with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                    main(["run", exp, "--help"])
                self.assertEqual(cm.exception.code, 0)
                self.assertIn(exp, buf.getvalue())

    def test_sweep_compute_help_parses(self):
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            main(["run", "sweep", "compute", "--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("--quick", buf.getvalue())

    def test_sweep_plot_help_parses(self):
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            main(["run", "sweep", "plot", "--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("--fmt", buf.getvalue())


class TestArgumentValidation(unittest.TestCase):
    """argparse should reject unknown or bad values."""

    def test_unknown_experiment_rejected(self):
        """`chaotic-pfc run nonsense` must exit with error."""
        buf = io.StringIO()
        with redirect_stderr(buf), self.assertRaises(SystemExit) as cm:
            main(["run", "nonsense"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("invalid choice", buf.getvalue())

    def test_sweep_needs_action(self):
        """`chaotic-pfc run sweep` without compute/plot must fail."""
        buf = io.StringIO()
        with redirect_stderr(buf), self.assertRaises(SystemExit) as cm:
            main(["run", "sweep"])
        self.assertEqual(cm.exception.code, 2)

    def test_mutually_exclusive_sweep_flags(self):
        """--skip-sweep and --quick-sweep can't be combined."""
        import argparse

        parser = build_parser()
        ns = parser.parse_args(["run", "all", "--skip-sweep", "--quick-sweep"])
        # Parser accepts both; conflict check happens inside run(). Simulate it.
        code = ns._run(argparse.Namespace(**vars(ns)))
        self.assertEqual(code, 2)


class TestSweepComputeSmokeTest(unittest.TestCase):
    """Minimal end-to-end: actually invoke sweep compute --quick.

    This is slow (~30 s fresh, <1 s with the Numba cache warm) but is
    the cleanest evidence that the full CLI → sweep.run_compute path
    works without shelling out to subprocess.
    """

    @pytest.mark.slow
    def test_sweep_compute_quick_creates_npz(self):
        import shutil
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            code = main(
                [
                    "run",
                    "sweep",
                    "compute",
                    "--quick",
                    "--sweep-dir",
                    tmp,
                ]
            )
            self.assertEqual(code, 0)
            # The output path follows the "<Window> (<filter>)" convention.
            npz_files = list(Path(tmp).rglob("variables_lyapunov.npz"))
            self.assertEqual(len(npz_files), 1)
            self.assertGreater(npz_files[0].stat().st_size, 0)
            # Explicit cleanup belt-and-suspenders; tempfile handles it too.
            shutil.rmtree(tmp, ignore_errors=True)


class TestExportTablesSmokeTest(unittest.TestCase):
    """Minimal end-to-end: CLI export-tables with a synthetic sweep."""

    def test_export_tables_creates_tex_files(self):
        from pathlib import Path

        import numpy as np

        from chaotic_pfc.sweep import SweepResult, save_sweep

        with tempfile.TemporaryDirectory() as sweep_tmp, tempfile.TemporaryDirectory() as out_tmp:
            # Create one synthetic sweep
            rng = np.random.default_rng(0)
            h = rng.uniform(-0.5, 0.5, size=(3, 4))
            h[0, 0] = np.nan
            result = SweepResult(
                lambda_max=h,
                lambda_std=np.abs(h) * 0.1,
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.linspace(0.1, 0.9, 4),
                window="hamming",
                filter_type="lowpass",
                metadata={"n_initial": 50},
            )
            save_sweep(result, Path(sweep_tmp) / "Hamming (lowpass)" / "variables_lyapunov.npz")

            code = main(
                [
                    "run",
                    "analysis",
                    "export-tables",
                    "--sweep-dir",
                    sweep_tmp,
                    "--output-dir",
                    out_tmp,
                    "--lang",
                    "en",
                ]
            )
            self.assertEqual(code, 0)

            tex_files = sorted(Path(out_tmp).rglob("*.tex"))
            self.assertEqual(len(tex_files), 8)  # 4 regular + 4 consolidated
            for f in tex_files:
                content = f.read_text(encoding="utf-8")
                self.assertIn(
                    r"\begin{tabular}" if "longtable" not in content else r"\begin{longtable}",
                    content,
                )

    def test_export_tables_all_lang_generates_both(self):
        from pathlib import Path

        import numpy as np

        from chaotic_pfc.sweep import SweepResult, save_sweep

        with tempfile.TemporaryDirectory() as sweep_tmp, tempfile.TemporaryDirectory() as out_tmp:
            rng = np.random.default_rng(0)
            h = rng.uniform(-0.5, 0.5, size=(3, 4))
            result = SweepResult(
                lambda_max=h,
                lambda_std=np.abs(h) * 0.1,
                num_taps_grid=np.arange(2, 5),
                cutoff_grid=np.linspace(0.1, 0.9, 4),
                window="hamming",
                filter_type="lowpass",
                metadata={"n_initial": 50},
            )
            save_sweep(result, Path(sweep_tmp) / "Hamming (lowpass)" / "variables_lyapunov.npz")

            code = main(
                [
                    "run",
                    "analysis",
                    "export-tables",
                    "--sweep-dir",
                    sweep_tmp,
                    "--output-dir",
                    out_tmp,
                    "--lang",
                    "all",
                ]
            )
            self.assertEqual(code, 0)

            en_dir = Path(out_tmp) / "en"
            pt_dir = Path(out_tmp) / "pt"
            self.assertTrue(en_dir.is_dir())
            self.assertTrue(pt_dir.is_dir())
            self.assertEqual(len(list(en_dir.rglob("*.tex"))), 8)
            self.assertEqual(len(list(pt_dir.rglob("*.tex"))), 8)

    def test_export_tables_missing_dir(self):
        with tempfile.TemporaryDirectory() as out_tmp:
            code = main(
                [
                    "run",
                    "analysis",
                    "export-tables",
                    "--sweep-dir",
                    "/nonexistent_sweep_dir_xyz",
                    "--output-dir",
                    out_tmp,
                ]
            )
            self.assertEqual(code, 1)

    def test_chaotic_plot_cli_prints_only_svg(self):
        from pathlib import Path

        import numpy as np

        from chaotic_pfc.sweep import SweepResult, save_sweep

        with tempfile.TemporaryDirectory() as sweep_tmp, tempfile.TemporaryDirectory() as out_tmp:
            result = SweepResult(
                lambda_max=np.array([[0.1, -0.2], [0.3, 0.4]]),
                lambda_std=np.zeros((2, 2)),
                num_taps_grid=np.array([2, 3]),
                cutoff_grid=np.array([0.2, 0.8]),
                window="hamming",
                filter_type="lowpass",
            )
            save_sweep(result, Path(sweep_tmp) / "Hamming (lowpass)" / "variables_lyapunov.npz")
            for subcmd, stem_name in (
                ("plot-chaotic-map", "fig_chaotic_map"),
                ("plot-chaotic-density", "fig_chaotic_density"),
            ):
                buf = io.StringIO()
                out_stem = Path(out_tmp) / stem_name
                with redirect_stdout(buf):
                    code = main(
                        [
                            "run",
                            "analysis",
                            subcmd,
                            "--sweep-dir",
                            sweep_tmp,
                            "--output",
                            str(out_stem),
                        ]
                    )
                self.assertEqual(code, 0)
                output = buf.getvalue()
                self.assertIn(".svg", output)
                self.assertNotIn(".png", output)
                self.assertTrue(out_stem.with_suffix(".svg").is_file())
                self.assertFalse(out_stem.with_suffix(".png").exists())


if __name__ == "__main__":
    unittest.main()
