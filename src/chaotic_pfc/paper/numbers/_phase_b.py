"""Manuscript numbers: phase B labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from chaotic_pfc._rounding import pct as pct
from chaotic_pfc.stats import kaiser_beta_global
from chaotic_pfc.sweep import LAMBDA_CHAOS_THRESHOLD, SweepResult

from ._records import fmt, kaiser_map


def _positive_bins(all_values: np.ndarray, out: dict[str, Any]) -> None:
    """Fill the ``POS.*`` bins from every finite positive exponent."""
    positive = np.isfinite(all_values) & (all_values > 0.0)
    bins = (
        (1e-3, 2e-3, "POS.bin_1_2"),
        (2e-3, 3e-3, "POS.bin_2_3"),
        (3e-3, 4e-3, "POS.bin_3_4"),
        (4e-3, 5e-3, "POS.bin_4_5"),
    )
    for low, high, label in bins:
        out[label] = str(
            int(np.count_nonzero(positive & (all_values > low) & (all_values <= high)))
        )
    out["POS.positive"] = str(int(np.count_nonzero(positive)))
    out["POS.marginal_le_1e-3"] = str(
        int(np.count_nonzero(positive & (all_values > 0.0) & (all_values <= 1e-3)))
    )
    upper = [
        int(np.count_nonzero(positive & (all_values > low) & (all_values <= low + 1e-3)))
        for low in np.arange(5e-3, 2e-2, 1e-3)
    ]
    out["POS.bin_5_20_min"] = str(min(upper))
    out["POS.bin_5_20_max"] = str(max(upper))


def _grid_counts(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the grid-size and maximum-tap labels."""
    lowpass = next(r for r in recs if r.filter_type == "lowpass" and r.window == "boxcar")
    highpass = next(r for r in recs if r.filter_type == "highpass" and r.window == "boxcar")
    out["GRID.lowpass_bandpass"] = str(np.asarray(lowpass.lambda_max).size)
    out["GRID.highpass_bandstop"] = str(np.asarray(highpass.lambda_max).size)
    out["KAI.max_taps"] = str(max(int(np.max(r.num_taps_grid)) for r in recs))


def _chaotic_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the inclusive ``(start, end)`` runs of ``True`` in *mask*."""
    runs: list[tuple[int, int]] = []
    start = None
    for j, value in enumerate(mask):
        if value and start is None:
            start = j
        elif not value and start is not None:
            runs.append((start, j - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _bandpass_numbers(recs: Sequence[SweepResult], kaiser_beta: float, out: dict[str, Any]) -> None:
    """Fill the bandpass band-count and centre labels."""
    band = next(
        (
            r
            for r in recs
            if r.filter_type == "bandpass"
            and r.window == "kaiser"
            and abs(float(r.metadata.get("kaiser_beta", 0.0)) - kaiser_beta) < 1e-9
        ),
        None,
    )
    if band is None:
        return
    hb = np.asarray(band.lambda_max, dtype=np.float64)
    nz = np.asarray(band.num_taps_grid, dtype=np.int64) - 1
    wc = np.asarray(band.cutoff_grid, dtype=np.float64)
    runs_by_nz = {
        int(order): _chaotic_runs(np.isfinite(hb[k]) & (hb[k] > LAMBDA_CHAOS_THRESHOLD))
        for k, order in enumerate(nz)
    }
    out["BAND.bandpass_max_bands"] = str(max(len(v) for v in runs_by_nz.values()))
    high_counts = [len(runs_by_nz[int(order)]) for order in nz if int(order) >= 12]
    if high_counts:
        out["BAND.bandpass_high_Nz_bands"] = str(
            max(sorted(set(high_counts)), key=high_counts.count)
        )
        out["BAND.bandpass_high_Nz_start"] = str(
            min(int(order) for order in nz if int(order) >= 12)
        )
    if 12 in runs_by_nz and 40 in runs_by_nz:
        second_12 = runs_by_nz[12][1]
        second_40 = runs_by_nz[40][1]
        out["BAND.bandpass_center_start"] = fmt(wc[second_12[0]], 2)
        out["BAND.bandpass_center_end"] = fmt(
            (wc[second_40[0]] + wc[second_40[1]]) / 2.0,
            2,
        )


def _hamming_numbers(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``HAM.*`` labels from the lowpass Hamming sweep."""
    hamming = next(
        (r for r in recs if r.filter_type == "lowpass" and r.window == "hamming"),
        None,
    )
    if hamming is None:
        return
    hh = np.asarray(hamming.lambda_max, dtype=np.float64)
    hnz = np.asarray(hamming.num_taps_grid, dtype=np.int64) - 1
    n_chaotic = np.array(
        [
            np.count_nonzero(np.isfinite(hh[k]) & (hh[k] > LAMBDA_CHAOS_THRESHOLD))
            for k in range(len(hnz))
        ]
    )
    n_divergent = np.array([np.count_nonzero(np.isnan(hh[k])) for k in range(len(hnz))])
    n_non = np.array(
        [
            np.count_nonzero(np.isfinite(hh[k]) & (hh[k] <= LAMBDA_CHAOS_THRESHOLD))
            for k in range(len(hnz))
        ]
    )
    best = np.argsort(n_chaotic)[::-1]
    chaotic_orders = np.flatnonzero(n_chaotic > 0)
    if chaotic_orders.size:
        out["HAM.nz_first_chaos"] = str(int(hnz[int(chaotic_orders[0])]))
    if best.size >= 2:
        out["HAM.nz_most_chaos_1"] = str(int(hnz[int(best[0])]))
        out["HAM.nz_most_chaos_2"] = str(int(hnz[int(best[1])]))
    divergent_orders = np.flatnonzero(n_divergent / hh.shape[1] >= 0.40)
    if divergent_orders.size:
        out["HAM.nz_divergence_ge40"] = str(int(hnz[int(divergent_orders[0])]))
    divergent_most = np.flatnonzero((n_divergent > n_non) & (n_divergent > n_chaotic))
    if divergent_most.size:
        out["HAM.nz_divergence_most"] = str(int(hnz[int(divergent_most[0])]))


def section_phase_b_numbers(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Labels for the numerical statements added in the final revision."""
    kaiser_beta = kaiser_beta_global(kaiser_map(recs))["beta"]
    all_values = np.concatenate([np.asarray(r.lambda_max, dtype=np.float64).ravel() for r in recs])
    _positive_bins(all_values, out)
    _grid_counts(recs, out)
    _bandpass_numbers(recs, kaiser_beta, out)
    _hamming_numbers(recs, out)
