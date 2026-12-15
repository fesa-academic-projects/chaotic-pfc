"""Manuscript numbers: cost."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._rounding import pct as pct
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    SweepResult,
    precompute_fir_bank,
)

from ._records import (
    BANDWIDTH,
    LOW_GAIN,
    fmt,
)


def section_cost(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``COST.*`` labels."""
    total = 0.0
    for r in recs:
        it = np.asarray(r.n_iters_used, dtype=np.float64)
        total += float(np.nansum(it))
    out["COST.sum_n_iters_used"] = f"{total:.4g}"
    benchmark = Path("benchmarks/baseline/sweeps_184_i7_8550u.json")
    if benchmark.is_file():
        data = json.loads(benchmark.read_text())
        out["COST.sweeps_184_minutes"] = fmt(data["total_minutes"], 0)


def _abs_gain(sr: SweepResult) -> np.ndarray:
    """|G| per grid point, G = sum of the FIR coefficients (DC gain)."""
    beta = float(sr.metadata.get("kaiser_beta", 5.0))
    bw = float(sr.metadata.get("bandwidth", BANDWIDTH))
    _, gains = precompute_fir_bank(
        np.asarray(sr.num_taps_grid),
        np.asarray(sr.cutoff_grid),
        sr.filter_type,
        sr.window,
        kaiser_beta=beta,
        bandwidth=bw,
    )
    return np.abs(gains)


def _gain_band_table(
    recs: Sequence[SweepResult], filter_type: str, out: dict[str, Any], key: str
) -> None:
    """Count |G| >= 0.1 points per N_z x (omega_c/pi band)."""
    nz_vals = sorted(
        {
            int(o) - 1
            for r in recs
            if r.filter_type == filter_type
            for o in np.asarray(r.num_taps_grid)
        }
    )
    n_bands = 10
    counts = {nz: [0] * n_bands for nz in nz_vals}
    for r in recs:
        if r.filter_type != filter_type:
            continue
        gain = _abs_gain(r)
        num_taps_grid = np.asarray(r.num_taps_grid)
        cut = np.asarray(r.cutoff_grid)
        for i, order in enumerate(num_taps_grid):
            row = counts[int(order) - 1]
            for j, wc in enumerate(cut):
                if gain[i, j] >= LOW_GAIN:
                    row[min(int(float(wc) * n_bands), n_bands - 1)] += 1
    header = "  Nz | " + " ".join(f"{k / 10:.1f}-{(k + 1) / 10:.1f}" for k in range(n_bands))
    lines = [header]
    lines.extend(
        f"{nz:>4} | " + " ".join(f"{c:>7d}" for c in counts[nz])
        for nz in nz_vals
        if sum(counts[nz])
    )
    out[key] = "\n".join(lines)


def section_gain(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """DC-gain (G = sum of coefficients) composition analysis."""
    n_low = n_per_low = n_cha_low = 0
    hp_cha_total = hp_cha_low = 0
    lp_fin_chaotic = lp_fin_non_chaotic = lp_fin_divergent = 0
    for r in recs:
        gain = _abs_gain(r)
        h = np.asarray(r.lambda_max, dtype=np.float64)
        low = gain < LOW_GAIN
        nan = np.isnan(h)
        chaotic = h > LAMBDA_CHAOS_THRESHOLD
        non_chaotic = (~nan) & (h <= LAMBDA_CHAOS_THRESHOLD)

        n_low += int(low.sum())
        n_per_low += int((low & non_chaotic).sum())
        n_cha_low += int((low & chaotic).sum())

        if r.filter_type == "highpass":
            hp_cha_total += int(chaotic.sum())
            hp_cha_low += int((low & chaotic).sum())

        if r.filter_type == "lowpass":
            finite = np.isfinite(gain)
            lp_fin_chaotic += int((finite & chaotic).sum())
            lp_fin_non_chaotic += int((finite & non_chaotic).sum())
            lp_fin_divergent += int((finite & nan).sum())

    out["GAIN.n_absG_lt_0.1"] = str(n_low)
    out["GAIN.bounded_count_absG_lt_0.1"] = str(n_per_low)
    out["GAIN.bounded_pct_absG_lt_0.1"] = pct(n_per_low, n_low, 1)
    out["GAIN.chaotic_count_absG_lt_0.1"] = str(n_cha_low)
    out["GAIN.highpass.chaotic_absG_lt_0.1"] = str(hp_cha_low)
    out["GAIN.highpass.chaotic_total"] = str(hp_cha_total)

    lp_fin_total = lp_fin_chaotic + lp_fin_non_chaotic + lp_fin_divergent
    out["GAIN.lowpass.chaotic_pct"] = pct(lp_fin_chaotic, lp_fin_total, 1)
    out["GAIN.lowpass.non_chaotic_pct"] = pct(lp_fin_non_chaotic, lp_fin_total, 1)
    out["GAIN.lowpass.divergent_pct"] = pct(lp_fin_divergent, lp_fin_total, 1)

    _gain_band_table(recs, "highpass", out, "GAIN.highpass.Nz_x_wc")
    _gain_band_table(recs, "bandpass", out, "GAIN.bandpass.Nz_x_wc")
