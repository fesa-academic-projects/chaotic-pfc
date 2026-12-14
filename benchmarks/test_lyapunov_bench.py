"""Benchmarks for Lyapunov exponent computation, 71% of sweep time."""

from __future__ import annotations

import numpy as np

from chaotic_pfc.dynamics.lyapunov import (
    lyapunov_henon2d,
    lyapunov_henon2d_ensemble,
    lyapunov_max_pole_filtered,
)


def test_lyapunov_henon2d_2000_iters(benchmark):
    """Single Lyapunov calculation, 2000 iterations."""
    result = benchmark(
        lyapunov_henon2d,
        alpha=1.4,
        beta=0.3,
        n_iter=2000,
        n_discard=1000,
        seed=42,
    )
    assert result.lyapunov_max > 0


def test_lyapunov_ensemble_25_ics(benchmark):
    """Ensemble Lyapunov with 25 ICs, typical sweep grid point load."""
    result = benchmark(
        lyapunov_henon2d_ensemble,
        alpha=1.4,
        beta=0.3,
        n_iter=500,
        n_discard=200,
        n_initial=25,
        seed=42,
        perturbation=0.1,
    )
    assert result.n_chaotic > 0


def test_lyapunov_max_4d_2000_iters(benchmark):
    """4-D pole-filtered Lyapunov, 2000 iterations."""
    result = benchmark(
        lyapunov_max_pole_filtered,
        alpha=1.4,
        beta=0.3,
        n_iter=2000,
        n_discard=500,
        seed=42,
    )
    assert np.isfinite(result.lyapunov_max)
