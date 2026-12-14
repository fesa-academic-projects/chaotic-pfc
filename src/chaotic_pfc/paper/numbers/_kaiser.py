"""Manuscript numbers: kaiser."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._rounding import pct as pct
from chaotic_pfc._rounding import round_fraction
from chaotic_pfc.config import DEFAULT_CONFIG
from chaotic_pfc.stats import (
    kaiser_beta_global,
)
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    SweepResult,
    precompute_fir_bank,
)

from ._records import (
    BANDWIDTH,
    FIXED,
    TYPES,
    counts,
    fixed_of,
    fmt,
    is_kaiser,
    kaiser_map,
)
from ._sections import spearman_exact


def section_kaiser(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``KAISER.*`` labels."""
    for ft in TYPES:
        cands = sorted(
            (
                (float(r.metadata["kaiser_beta"]), r)
                for r in recs
                if r.filter_type == ft and is_kaiser(r)
            ),
            key=lambda p: p[0],
        )
        vals = {b: pct(counts(r)["nc"], counts(r)["n"], 1) for b, r in cands}
        out[f"KAI.{ft}.all"] = ", ".join(f"{b:g}:{vals[b]}" for b in sorted(vals))
        for b in (0.5, 1.0, 1.5, 2.0, 10.0, 11.5, 13.0, 13.5, 14.0):
            if b in vals:
                out[f"KAI.{ft}.beta{b:g}"] = vals[b]

    def span(ft: Any, lo: Any, hi: Any) -> str:
        sub = [
            float(pct(counts(r)["nc"], counts(r)["n"], 1))
            for b, r in _kaiser_pairs(recs, ft)
            if lo <= b <= hi
        ]
        return f"[{fmt(min(sub), 1)}, {fmt(max(sub), 1)}]"

    out["KAI.lowpass.plateau_10_14"] = span("lowpass", 10.0, 14.0)
    out["KAI.bandpass.plateau_10_14"] = span("bandpass", 10.0, 14.0)
    out["KAI.highpass.plateau_12_14"] = span("highpass", 12.0, 14.0)
    high_beta = [
        float(pct(counts(r)["nc"], counts(r)["n"], 1))
        for beta, r in _kaiser_pairs(recs, "highpass")
        if beta >= 17.0
    ]
    out["KAI.highpass.beta_ge17_min"] = fmt(min(high_beta), 1)
    out["KAI.highpass.beta_ge17_max"] = fmt(max(high_beta), 1)
    out["KAI.bandstop.all"] = span("bandstop", 0.5, 20.0)
    bandstop_large = [
        Decimal(pct(counts(r)["nc"], counts(r)["n"], 1))
        for beta, r in _kaiser_pairs(recs, "bandstop")
        if beta > 2.0
    ]
    if bandstop_large:
        out["KAI.bandstop.large_beta_min"] = str(min(bandstop_large))
        out["KAI.bandstop.large_beta_max"] = str(max(bandstop_large))
    lp = dict(_kaiser_pairs(recs, "lowpass"))
    out["KAI.lowpass.Nc_13.0"] = str(counts(lp[13.0])["nc"])
    out["KAI.lowpass.Nc_13.5"] = str(counts(lp[13.5])["nc"])

    global_beta = kaiser_beta_global(kaiser_map(recs))
    out["KAI.global.beta"] = fmt(global_beta["beta"], 1)
    out["KAI.global.n_chaotic"] = str(global_beta["n_chaotic"])
    out["KAI.global.n_total"] = str(global_beta["n_total"])
    out["KAI.global.pct_chaotic"] = fmt(global_beta["pct_chaotic"], 3)


def _kaiser_pairs(recs: Sequence[SweepResult], ft: str) -> list[tuple[float, SweepResult]]:
    return [
        (float(r.metadata["kaiser_beta"]), r) for r in recs if r.filter_type == ft and is_kaiser(r)
    ]


def _bandstop_attenuation(window: str, beta: float, num_taps: int) -> float:
    """Attenuation at the centre of a bandstop filter, in dB."""
    from scipy.signal import freqz

    bank, _gains = precompute_fir_bank(
        np.array([num_taps], dtype=np.int64),
        np.array([0.5], dtype=np.float64),
        "bandstop",
        window,
        kaiser_beta=beta,
        bandwidth=BANDWIDTH,
    )
    coefficients = np.asarray(bank[0, 0, :num_taps], dtype=np.float64)
    frequency, response = freqz(coefficients, worN=8192, fs=2.0)
    magnitude = np.abs(response)
    index = int(np.argmin(np.abs(frequency - 0.5)))
    value = magnitude[index] / magnitude[0] if magnitude[0] > 0 else float("nan")
    return -20.0 * math.log10(value) if value > 0 else float("inf")


def section_attenuation(out: dict[str, Any]) -> None:
    """Bandstop attenuation at the center of the band for the low-beta points."""
    for beta in (0.5, 1.0, 1.5, 2.0):
        out[f"ATT.bandstop.beta{beta:g}"] = fmt(_bandstop_attenuation("kaiser", beta, 41), 1)
    out["ATT.bandstop.beta0"] = fmt(_bandstop_attenuation("boxcar", 0.0, 41), 1)
    nz10 = [_bandstop_attenuation(window, 0.0, 11) for window, _name, _db in FIXED]
    out["ATT.bandstop.Nz10_min"] = fmt(min(nz10), 2)
    out["ATT.bandstop.Nz10_max"] = fmt(max(nz10), 2)
    others = [
        _bandstop_attenuation(window, 0.0, 41) for window, _name, _db in FIXED if window != "boxcar"
    ]
    out["ATT.bandstop.others_max_db"] = fmt(max(others), 1)
    out["ATT.bandstop.others_bound_db"] = "6.2"


def _three_db_width(w: np.ndarray, magnitude: np.ndarray) -> float:
    peak = float(np.max(magnitude))
    above = magnitude >= peak / np.sqrt(2.0)
    centre = int(np.argmax(magnitude))
    left = centre
    while left > 0 and above[left - 1]:
        left -= 1
    right = centre
    while right < len(magnitude) - 1 and above[right + 1]:
        right += 1
    return float(w[right] - w[left])


def section_width_spearman(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Speed of the realized bandpass width against N_c over the fixed windows."""
    from scipy.signal import freqz

    fixed = fixed_of(recs, "bandpass")
    nc = np.array([counts(fixed[w])["nc"] for w, _name, _db in FIXED], dtype=np.float64)
    per_window = []
    for window, _name, _db in FIXED:
        values = []
        for num_taps in (3, 5, 7, 11, 21, 41):
            for cutoff in (0.1, 0.2, 0.4):
                bank, _gains = precompute_fir_bank(
                    np.array([num_taps], dtype=np.int64),
                    np.array([cutoff], dtype=np.float64),
                    "bandpass",
                    window,
                    kaiser_beta=13.5,
                    bandwidth=BANDWIDTH,
                )
                coefficients = np.asarray(bank[0, 0, :num_taps], dtype=np.float64)
                frequency, response = freqz(coefficients, worN=8192, fs=2.0)
                values.append(_three_db_width(frequency, np.abs(response)) / BANDWIDTH)
        per_window.append(float(np.median(values)))
    rho, p_value = spearman_exact(np.asarray(per_window), nc)
    out["WIDTH.bandpass.rho"] = fmt(rho, 2)
    out["WIDTH.bandpass.p"] = fmt(p_value, 3)
    widths = []
    for window, _name, _db in FIXED:
        bank, _gains = precompute_fir_bank(
            np.array([11], dtype=np.int64),
            np.array([0.5], dtype=np.float64),
            "bandpass",
            window,
            kaiser_beta=13.5,
            bandwidth=BANDWIDTH,
        )
        coefficients = np.asarray(bank[0, 0, :11], dtype=np.float64)
        frequency, response = freqz(coefficients, worN=8192, fs=2.0)
        widths.append(_three_db_width(frequency, np.abs(response)))
    out["WIDTH.bandpass.Nz10_min"] = fmt(min(widths), 2)
    out["WIDTH.bandpass.Nz10_max"] = fmt(max(widths), 2)


def section_robustness(
    recs: Sequence[SweepResult], best: dict[str, Any], out: dict[str, Any]
) -> None:
    """Fill the ``ROBUST.*`` labels."""

    def frac(sr: SweepResult, fn: Any) -> tuple[int, int]:
        h = np.asarray(sr.lambda_max, dtype=np.float64)
        s = np.asarray(sr.lambda_std, dtype=np.float64)
        ch = h > LAMBDA_CHAOS_THRESHOLD
        if not ch.any():
            return 0, 0
        return int(np.count_nonzero(fn(h, s)[ch])), int(ch.sum())

    def pct_pair(recs_: Any) -> tuple[int, int, int, int]:
        num_se = den = n1 = n5 = 0
        for r in recs_:
            a, b = frac(r, lambda h, s: h > 2 * s / math.sqrt(25))
            num_se += a
            den += b
            a1, _ = frac(r, lambda h, s: h > 1e-3)
            a5, _ = frac(r, lambda h, s: h > 5e-3)
            n1 += a1
            n5 += a5
        return num_se, den, n1, n5

    num_se, den, n1, n5 = pct_pair(recs)
    out["ROB.all.pct_mean_above_2se"] = pct(num_se, den, 1)
    out["ROB.all.kept_1e-3"] = pct(n1, den, 1)
    out["ROB.all.kept_5e-3"] = pct(n5, den, 1)

    t2 = []
    t2_1, t2_5 = [], []
    for ft in TYPES:
        for row in best[ft][:2]:
            a, b = pct_pair([row["sr"]])[:2]
            t2.append(float(pct(a, b, 1)))
            a1, _ = frac(row["sr"], lambda h, s: h > 1e-3)
            a5, _ = frac(row["sr"], lambda h, s: h > 5e-3)
            _, bb = frac(row["sr"], lambda h, s: h > LAMBDA_CHAOS_THRESHOLD)
            t2_1.append(float(pct(a1, bb, 1)))
            t2_5.append(float(pct(a5, bb, 1)))
    out["ROB.tableII.pct_mean_above_2se"] = f"[{fmt(min(t2), 1)}, {fmt(max(t2), 1)}]"
    out["ROB.tableII.kept_1e-3"] = f"[{fmt(min(t2_1), 1)}, {fmt(max(t2_1), 1)}]"
    out["ROB.tableII.kept_5e-3"] = f"[{fmt(min(t2_5), 1)}, {fmt(max(t2_5), 1)}]"


def section_threshold_sensitivity(best: dict[str, Any], out: dict[str, Any]) -> None:
    """Reduction/increase of N_c when theta moves away from 5e-3."""
    for ft in TYPES:
        h = np.asarray(best[ft][0]["sr"].lambda_max, dtype=np.float64)
        n5 = int(np.count_nonzero(h > LAMBDA_CHAOS_THRESHOLD))
        n2 = int(np.count_nonzero(h > 1e-2))
        out[f"ROB.threshold_1e-2.{ft}_drop_pct"] = pct(n5 - n2, n5, 1)
    h = np.asarray(best["lowpass"][0]["sr"].lambda_max, dtype=np.float64)
    n5 = int(np.count_nonzero(h > LAMBDA_CHAOS_THRESHOLD))
    n1 = int(np.count_nonzero(h > 1e-3))
    out["ROB.threshold_1e-3.lowpass_gain_pct"] = pct(n1 - n5, n5, 0)


def _wilson_interval(count: int, total: int) -> tuple[float, float]:
    """Wilson score interval used by the long-horizon summary."""
    if total == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    proportion = count / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def section_review_metrics(out: dict[str, Any]) -> None:
    """Labels from the long-horizon and spectrum review summaries."""
    out["STAT.bonferroni_alpha"] = round_fraction(Fraction(5, 400), 4)
    out["EST.Nmap"] = str(DEFAULT_CONFIG.sweep.n_map)
    long_horizon = Path("data/analysis_output/review/long_horizon_summary.json")
    if long_horizon.is_file():
        data = json.loads(long_horizon.read_text())
        for row in data["summary"]:
            ft = str(row["filter_type"])
            total = int(row["n"])
            out[f"LH.{ft}.keep"] = pct(int(row["keep"]), total, 1)
            out[f"LH.{ft}.below"] = pct(int(row["below"]), total, 1)
            out[f"LH.{ft}.non"] = pct(int(row["nonchaotic_or_divergent"]), total, 1)
            out[f"LH.{ft}.keep_ci_low"] = fmt(row["keep_ci_low"], 1)
            out[f"LH.{ft}.keep_ci_high"] = fmt(row["keep_ci_high"], 1)
            out[f"LH.{ft}.non_ci_low"] = fmt(row["non_ci_low"], 1)
            out[f"LH.{ft}.non_ci_high"] = fmt(row["non_ci_high"], 1)
            below_low, below_high = _wilson_interval(int(row["below"]), total)
            out[f"LH.{ft}.below_ci_low"] = fmt(100.0 * below_low, 1)
            out[f"LH.{ft}.below_ci_high"] = fmt(100.0 * below_high, 1)

    fixed_point = Path("data/analysis_output/review/fixed_point_summary.json")
    if fixed_point.is_file():
        payload = json.loads(fixed_point.read_text())
        data = payload["absG_lt_0.1"]
        out["GAIN.nonconverged_absG_lt_0.1"] = str(data["nonconverged"])
        high_gain = payload.get("absG_ge_0.1")
        if high_gain:
            for ft, row in high_gain["per_filter"].items():
                out[f"GAIN.{ft}.n_absG_ge_0.1"] = str(row["n"])
                out[f"GAIN.{ft}.converged_absG_ge_0.1"] = str(row["converged"])
                out[f"GAIN.{ft}.converged_pct_absG_ge_0.1"] = pct(
                    int(row["converged"]), int(row["n"]), 0
                )

    locality = Path("data/analysis_output/review/locality_summary.json")
    if locality.is_file():
        data = json.loads(locality.read_text())
        out["LOCALITY.n_points"] = str(data["n_points"])
        out["LOCALITY.kept_positive"] = str(data["kept_positive_all_horizons"])
        out["LOCALITY.changed_sign"] = str(data["changed_sign"])
        out["LOCALITY.median_slope"] = fmt(data["median_slope"], 2)

    spectrum = Path("data/analysis_output/review/psd_summary.json")
    if spectrum.is_file():
        payload = json.loads(spectrum.read_text())
        data = payload["metrics"]
        welch = payload.get("welch", {})
        if welch:
            out["PSD.welch_nperseg"] = str(int(welch["nperseg"]))
            out["PSD.welch_overlap_pct"] = str(int(welch["overlap_pct"]))
            out["PSD.n_samples_x3"] = str(int(welch["n_samples_x3"]))
            out["PSD.n_samples_x1"] = str(int(welch["n_samples_x1"]))
            out["PSD.log2_samples_x3"] = str(int(math.log2(welch["n_samples_x3"])))
            out["PSD.log2_samples_x1"] = str(int(math.log2(welch["n_samples_x1"])))
        out["PSD.lowpass.Nz_ge8.median_f_over_f0"] = fmt(data["lowpass_Nz_ge8_median_f_over_f0"], 1)
        out["PSD.bandstop.median_f_over_f0"] = fmt(data["bandstop_median_f_over_f0"], 2)
        out["PSD.highpass.c1.f_over_f0"] = fmt(data["highpass_c1_f_over_f0"], 2)
        out["PSD.bandstop.top5_p90_pct"] = fmt(100.0 * data["bandstop_top5_p90_fraction"], 0)
        out["PSD.bandpass.point_gain"] = fmt(data["bandpass_point_gain"], 2)
        for filter_type, point in data["fig6_points"].items():
            out[f"FIG6.{filter_type}.omega_c_pi"] = fmt(point["omega_c_pi"], 3)
        for band, key in (("le_0.1", "le_0.1"), ("gt_0.1", "gt_0.1")):
            row = data["c5_lowpass_Nz_ge8"][key]
            prefix = f"PSD.C5.lowpass.{band}"
            out[f"{prefix}.n"] = str(row["n"])
            out[f"{prefix}.n_valid"] = str(row["n_valid"])
            out[f"{prefix}.median"] = fmt(row["median"], 3)
            out[f"{prefix}.p10"] = fmt(row["p10"], 3)
            out[f"{prefix}.p90"] = fmt(row["p90"], 3)
