"""Tests for the shared figure writer."""

from __future__ import annotations

import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from chaotic_pfc._figure_io import save_figure


class TestSaveFigure(unittest.TestCase):
    def test_svg_is_byte_identical_across_runs(self):
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 0])
        with self.subTest("same process"):
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                first = Path(tmp) / "first.svg"
                second = Path(tmp) / "second.svg"
                save_figure(fig, first)
                save_figure(fig, second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
        plt.close(fig)
