"""Manuscript numbers: validation."""

from __future__ import annotations

import math

import numpy as np

from chaotic_pfc._rounding import pct as pct

from ._records import (
    NITERA,
    NMAP,
)


def validation_ns1_exact() -> tuple[float, float]:
    """Return the full-spectrum mean and the maximum tangent-sum residual."""
    from chaotic_pfc.sweep._kernel import _henon_n12_inplace, _lyap_online_n12
    from chaotic_pfc.sweep._orchestration import _precompute_perturbations

    alpha, beta = 1.4, 0.3
    c = np.array([1.0])
    gain = 1.0
    disc = (1.0 - beta) ** 2 + 4.0 * alpha * gain**2
    p1 = 2.0 * alpha / ((1.0 - beta) + disc**0.5)
    pert = _precompute_perturbations(np.array([1]), 1, 25, 42)
    lams, residuals = [], []
    for ci in range(25):
        noise = pert[0, 0, ci, :1]
        xx = np.empty((2, 2))
        xx[0, 0] = 0.1 * noise[0] + p1
        xx[0, 1] = 0.0
        tick = 0
        for _ in range(NITERA):
            _henon_n12_inplace(xx[tick], xx[1 - tick], alpha, beta, c)
            tick = 1 - tick
        if tick == 1:
            xx[0, 0], xx[0, 1] = xx[1, 0], xx[1, 1]
        ww = np.empty((2, 2, 2))
        lyap_sum = np.empty(2)
        lam, n_used = _lyap_online_n12(
            xx.copy(), ww, lyap_sum, NMAP, NMAP, 0.0, 1, c.copy(), alpha, beta, 0
        )
        lams.append(float(lam))
        lam_sum = float((lyap_sum[0] + lyap_sum[1]) / n_used)
        residuals.append(abs(lam_sum - math.log(beta)))
    return float(np.mean(lams)), float(max(residuals))


def validation_single_vector() -> float:
    """Production single-vector value for the Ns=1 validation."""
    from chaotic_pfc.sweep import run_sweep

    result = run_sweep(
        window="hamming",
        filter_type="lowpass",
        num_taps_grid=np.array([1], dtype=np.int64),
        cutoff_grid=np.array([0.5], dtype=np.float64),
        n_discard=500,
        n_map=3000,
        n_initial=25,
        adaptive=True,
        n_map_min=500,
        tol=1e-3,
        seed=42,
    )
    return float(result.lambda_max[0, 0])
