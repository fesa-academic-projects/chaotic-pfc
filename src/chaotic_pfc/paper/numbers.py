"""Compute every number of the manuscript that derives from the sweeps.

Each quantity is printed with a fixed label, so the output of two sweep
directories can be compared line by line. Fractions are computed from
integer counts and rounded with ``decimal.ROUND_HALF_UP``.

Usage::

    chaotic-pfc paper numbers --sweeps DIR --json OUT.json
    chaotic-pfc paper numbers --compare OLD.json NEW.json

The slow quantities (seed runs, the Ns=1 validation) are computed by
``--extras`` and stored in the same JSON, so that the comparison can read
them when they are present.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import warnings
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._machine import cpu_model
from chaotic_pfc._output import progress
from chaotic_pfc._rounding import pct as pct
from chaotic_pfc._rounding import round_decimal, round_fraction
from chaotic_pfc.config import DEFAULT_CONFIG
from chaotic_pfc.stats import (
    consolidate_kaiser,
    kaiser_beta_global,
    lmax_statistics,
    load_all_sweeps,
)
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    SweepResult,
    load_sweep,
    precompute_fir_bank,
)
from chaotic_pfc.sweep._types import WINDOW_DISPLAY_NAMES, WINDOW_SIDELOBE_DB

TYPES = ("lowpass", "highpass", "bandpass", "bandstop")
LOW_GAIN = 0.1
# Default pass/stop bandwidth for the versioned sweeps (bandpass/bandstop),
# which predate the ``bandwidth`` metadata entry.
BANDWIDTH = 0.05
FIXED = (
    ("boxcar", "Rectangular", WINDOW_SIDELOBE_DB["boxcar"]),
    ("bartlett", "Bartlett", WINDOW_SIDELOBE_DB["bartlett"]),
    ("hann", "Hann", WINDOW_SIDELOBE_DB["hann"]),
    ("hamming", "Hamming", WINDOW_SIDELOBE_DB["hamming"]),
    ("blackman", "Blackman", WINDOW_SIDELOBE_DB["blackman"]),
    ("blackmanharris", "Blackman--Harris", WINDOW_SIDELOBE_DB["blackmanharris"]),
)
NITERA = 500
NMAP = 3000
N_BOOT = 1000
BOOT_SEED = 42
CACHE = Path(".cache/paper")
SEED_LIST = (1, 2, 3, 4, 5, 6, 7, 8, 9, 42)
# Neighbouring values compared with the global Kaiser choice in Section IV-E.
GLOBAL_KAISER_BETAS = (15.0, 15.5, 16.0, 16.5)
# Four largest reference fractions per filter, forming the local plateau.  The
# bandstop values 4.5, 6.5 and 7.5 tie at 2.65% but are isolated from the
# low-beta plateau, so the four contiguous low-beta values are kept.
FILTER_KAISER_BETAS = {
    "lowpass": (16.0, 16.5, 17.0, 17.5),
    "highpass": (15.0, 15.5, 16.0, 16.5),
    "bandpass": (15.0, 15.5, 16.0, 16.5),
    "bandstop": (0.5, 1.0, 1.5, 2.0),
}
# Cells of the four filter-type grids (3,000 per configuration, four types).
GLOBAL_KAISER_CELLS = 12000
# The manuscript cites the radius of the initial-condition sphere used in the
# reference work (Borges, Silva and Eisencraft, CNSNS 2024), not the half-width
# of the cube used by this sweep.
REFERENCE_SPHERE_RADIUS = 0.01
# Constants of the review scripts cited in the Methodology.
REVIEW_N_PER_TYPE = 400
REVIEW_N_POINTS = 200
REVIEW_N_LOWPASS = 30
REVIEW_RANGE = 1.5
N_KAISER_BETAS = 40
N_SWEEPS = len(TYPES) * (len(FIXED) + N_KAISER_BETAS)
ODD_SWEEPS = 2 * (len(FIXED) + N_KAISER_BETAS)
FIXED_CONFIGS = len(TYPES) * len(FIXED)
KAISER_CONFIGS = len(TYPES) * N_KAISER_BETAS
TOTAL_POINTS = (
    (len(TYPES) // 2) * len(FIXED) * 4000
    + (len(TYPES) // 2) * len(FIXED) * 2000
    + (len(TYPES) // 2) * N_KAISER_BETAS * 4000
    + (len(TYPES) // 2) * N_KAISER_BETAS * 2000
)


# ── formatting ──────────────────────────────────────────────────────────────


def fmt(x: Any, places: int) -> str:
    """Round a float with ROUND_HALF_UP to *places* decimals."""
    return round_decimal(repr(float(x)), places)


# ── loading and counts ──────────────────────────────────────────────────────


def load_all(root: Path, args: argparse.Namespace | None = None) -> list[SweepResult]:
    """Load every sweep checkpoint under ``root`` (reporting progress to stderr)."""
    paths = sorted(root.rglob("variables_lyapunov.npz"))
    if not paths:
        raise FileNotFoundError(f"no checkpoints under {root}")
    records: list[SweepResult] = []
    for k, path in enumerate(paths, 1):
        records.append(load_sweep(path))
        progress(k, len(paths), path.parent.name, args)
    return records


def counts(sr: SweepResult) -> dict[str, Any]:
    """Return the chaotic/non-chaotic/divergent counts of a sweep."""
    h = np.asarray(sr.lambda_max, dtype=np.float64)
    nc = int(np.count_nonzero(h > LAMBDA_CHAOS_THRESHOLD))
    nper = int(np.count_nonzero((h <= LAMBDA_CHAOS_THRESHOLD) & ~np.isnan(h)))
    ndiv = int(np.count_nonzero(np.isnan(h)))
    return {"nc": nc, "nper": nper, "nb": nc + nper, "ndiv": ndiv, "n": h.size}


def chaotic_values(sr: SweepResult) -> np.ndarray:
    """Return the λ_max values of the chaotic grid points."""
    h = np.asarray(sr.lambda_max, dtype=np.float64)
    return h[h > LAMBDA_CHAOS_THRESHOLD]


def is_kaiser(sr: SweepResult) -> bool:
    """Return whether the sweep used the Kaiser window."""
    return bool(sr.window == "kaiser")


def fixed_of(recs: Sequence[SweepResult], ft: str) -> dict[str, SweepResult]:
    """Return the fixed-window sweeps for a filter type."""
    out = {}
    for w, _name, _ in FIXED:
        match = [r for r in recs if r.filter_type == ft and r.window == w]
        if len(match) != 1:
            raise ValueError(f"expected one {ft}/{w} sweep, found {len(match)}")
        out[w] = match[0]
    return out


def best_kaiser(recs: Sequence[SweepResult], ft: str) -> SweepResult:
    """Return the best Kaiser-β sweep for a filter type."""
    cands = [r for r in recs if r.filter_type == ft and is_kaiser(r)]
    if not cands:
        raise ValueError(f"expected at least one Kaiser sweep for {ft}, found none")
    return max(cands, key=lambda r: (counts(r)["nc"], -float(r.metadata["kaiser_beta"])))


def kaiser_at_beta(recs: Sequence[SweepResult], ft: str, beta: float) -> SweepResult:
    """Return the Kaiser sweep at a numeric β for a filter type."""
    target = float(beta)
    cands = [
        r
        for r in recs
        if r.filter_type == ft
        and is_kaiser(r)
        and abs(float(r.metadata.get("kaiser_beta", 0.0)) - target) < 1e-9
    ]
    if len(cands) != 1:
        raise ValueError(f"expected one Kaiser β={target:g} for {ft}, found {len(cands)}")
    return cands[0]


def kaiser_map(recs: Sequence[SweepResult]) -> dict[tuple[str, str], SweepResult]:
    """Return the Kaiser sweeps keyed by filter type and numeric β."""
    return {
        (r.filter_type, f"kaiser_{float(r.metadata['kaiser_beta']):.2f}"): r
        for r in recs
        if is_kaiser(r)
    }


def kaiser_label(sr: SweepResult) -> str:
    """Format the Kaiser-β label used in the tables."""
    return f"Kaiser ($\\beta_K={float(sr.metadata['kaiser_beta']):.1f}$)"


def candidates(
    recs: Sequence[SweepResult], ft: str, kaiser_beta: float | None = None
) -> list[dict[str, Any]]:
    """Six fixed windows plus a Kaiser choice: the 7 rows per type.

    Without ``kaiser_beta`` the per-filter best Kaiser is kept, which is the
    original behaviour used by the review tools. With ``kaiser_beta`` the
    requested numeric β is used instead.
    """
    fx = fixed_of(recs, ft)
    rows: list[dict[str, Any]] = []
    for w, name, db in FIXED:
        rows.append({"name": name, "sr": fx[w], "db": db})
    kb = best_kaiser(recs, ft) if kaiser_beta is None else kaiser_at_beta(recs, ft, kaiser_beta)
    rows.append({"name": kaiser_label(kb), "sr": kb, "db": None})
    for row in rows:
        row["nc"] = counts(row["sr"])["nc"]
    return rows


def table2_row(row: dict[str, Any]) -> dict[str, Any]:
    """Table II/III entry, with raw chaotic-region mean and standard deviation."""
    sr = row["sr"]
    c = counts(sr)
    values = chaotic_values(sr)
    st = lmax_statistics(sr, region="chaotic", n_bootstrap=N_BOOT, seed=BOOT_SEED)
    return {
        "name": row["name"],
        "nc": c["nc"],
        "rho_cond": pct(c["nc"], c["nb"], 1),
        "rho_abs": pct(c["nc"], c["n"], 1),
        "mean": fmt(float(np.mean(values)), 4),
        "std": fmt(float(np.std(values, ddof=1)), 4),
        "ci": f"[{fmt(st['ci_95_low'], 4)}, {fmt(st['ci_95_high'], 4)}]",
    }


# ── sections ────────────────────────────────────────────────────────────────


def section_recalc(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``RECALC.*`` labels (fallback recomputation)."""
    out["GRID.n_sweeps"] = str(N_SWEEPS)
    out["GRID.odd_sweeps"] = str(ODD_SWEEPS)
    out["GRID.fixed_configs"] = str(FIXED_CONFIGS)
    out["GRID.kaiser_configs"] = str(KAISER_CONFIGS)
    out["GRID.kaiser_betas"] = str(N_KAISER_BETAS)
    out["GRID.total_points"] = str(TOTAL_POINTS)
    out["REFERENCE.sphere_radius"] = fmt(REFERENCE_SPHERE_RADIUS, 2)
    out["REVIEW.n_per_type"] = str(REVIEW_N_PER_TYPE)
    out["REVIEW.n_points"] = str(REVIEW_N_POINTS)
    out["REVIEW.n_lowpass"] = str(REVIEW_N_LOWPASS)
    out["REVIEW.range"] = fmt(REVIEW_RANGE, 1)
    out["STAT.ci_level"] = "95"
    total = sum(counts(r)["n"] for r in recs)
    if all("n_fallback" in r.metadata for r in recs):
        fb = sum(int(r.metadata["n_fallback"]) for r in recs)
        out["RECALC.n_fallback"] = str(fb)
        out["RECALC.pct_fallback"] = pct(fb, total, 2)
    else:
        out["RECALC.n_fallback"] = "n/a (metadata without n_fallback)"
        out["RECALC.pct_fallback"] = "n/a"
    medians, cap_points, cap_cfgs = [], 0, 0
    for r in recs:
        it = np.asarray(r.n_iters_used, dtype=np.float64)
        fin = it[~np.isnan(np.asarray(r.lambda_max, dtype=np.float64))]
        if fin.size:
            medians.append(float(np.median(fin)))
        hit = int(np.count_nonzero(fin >= NMAP))
        cap_points += hit
        cap_cfgs += int(hit > 0)
    out["RECALC.median_iters_min"] = fmt(min(medians), 0)
    out["RECALC.median_iters_max"] = fmt(max(medians), 0)
    out["RECALC.median_iters_floor"] = fmt(min(medians), 0)
    out["RECALC.cap_points"] = str(cap_points)
    out["RECALC.cap_pct"] = pct(cap_points, total, 2)
    out["RECALC.cap_configs"] = str(cap_cfgs)


def section_table2_table3(recs: Sequence[SweepResult], out: dict[str, Any]) -> dict[str, Any]:
    """Fill the ``T2.*``/``T3.*`` labels and return the best rows."""
    kaiser_beta = kaiser_beta_global(kaiser_map(recs))["beta"]
    best = {}
    all_rows: list[Any] = []
    for ft in TYPES:
        rows = sorted(candidates(recs, ft, kaiser_beta), key=lambda r: (-r["nc"], r["name"]))
        best[ft] = rows
        for k, row in enumerate(rows[:2], 1):
            t = table2_row(row)
            base = f"T2.{ft}.{k}"
            out[f"{base}.name"] = t["name"]
            out[f"{base}.Nc"] = str(t["nc"])
            out[f"{base}.rho_cond"] = t["rho_cond"]
            out[f"{base}.rho_abs"] = t["rho_abs"]
            out[f"{base}.mean"] = t["mean"]
            out[f"{base}.std"] = t["std"]
            out[f"{base}.ci"] = t["ci"]
        all_rows.extend((ft, row) for row in rows)
    bs_fixed = fixed_of(recs, "bandstop")
    other_nc = [
        counts(bs_fixed[w])["nc"]
        for w in ("bartlett", "hann", "hamming", "blackman", "blackmanharris")
    ]
    out["T2.bandstop.other_Nc_min"] = str(min(other_nc))
    out["T2.bandstop.other_Nc_max"] = str(max(other_nc))
    ordered = sorted(
        all_rows,
        key=lambda p: (
            -Fraction(100 * p[1]["nc"], counts(p[1]["sr"])["n"]),
            p[0],
            p[1]["name"],
        ),
    )
    for k, (ft, row) in enumerate(ordered, 1):
        t = table2_row(row)
        out[f"T3.rank{k:02d}"] = (
            f"{ft} | {t['name']} | Nc={t['nc']} | rho_cond={t['rho_cond']} | "
            f"mean={t['mean']} | ci={t['ci']}"
        )
        rank = f"T2.rank{k:02d}"
        out[f"{rank}.Nc"] = str(t["nc"])
        out[f"{rank}.rho_abs"] = t["rho_abs"]
        out[f"{rank}.rho_cond"] = t["rho_cond"]
        out[f"{rank}.mean"] = t["mean"]
        out[f"{rank}.std"] = t["std"]
    return best


def spearman_exact(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return the Spearman correlation and its exact p-value.

    Computed over the six fixed windows (``n = 6``), so the exact permutation
    test is **exploratory**: there is no correction for the four filter types it
    is run on, and only the bandpass coefficient remains significant at 5 % after
    a Bonferroni correction (see the article).
    """

    def rank_corr(a: Any, b: Any) -> float:
        ra = _rankdata(a)
        rb = _rankdata(b)
        return float(np.corrcoef(ra, rb)[0, 1])

    r_obs = rank_corr(x, y)
    vals = y.copy()
    perms = list(itertools.permutations(range(len(vals))))
    hits = 0
    for p in perms:
        r = rank_corr(x, vals[list(p)])
        if abs(r) >= abs(r_obs) - 1e-12:
            hits += 1
    return r_obs, hits / len(perms)


def _rankdata(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return np.asarray(rankdata(a, method="average"))


def section_spearman(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``SPEARMAN.*`` labels."""
    db = np.array([d for _, _, d in FIXED], dtype=np.float64)
    for ft in TYPES:
        fx = fixed_of(recs, ft)
        nc = np.array([counts(fx[w])["nc"] for w, _, _ in FIXED], dtype=np.float64)
        r, p = spearman_exact(db, nc)
        out[f"SP.{ft}"] = f"r_s={fmt(r, 3)}, p={fmt(p, 4)}"
        if ft == "bandstop":
            out["SP.bandstop.abs_rho"] = fmt(abs(r), 2)


def section_totals(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``TOTALS.*`` labels."""
    tot_c = tot_p = tot_d = 0
    for ft in TYPES:
        c = c_p = c_d = n_all = 0
        for r in (x for x in recs if x.filter_type == ft):
            k = counts(r)
            c += k["nc"]
            c_p += k["nper"]
            c_d += k["ndiv"]
            n_all += k["n"]
        nb = c + c_p
        out[f"TOT.{ft}.chaotic"] = str(c)
        out[f"TOT.{ft}.non_chaotic"] = str(c_p)
        out[f"TOT.{ft}.divergent"] = str(c_d)
        out[f"TOT.{ft}.pct_chaotic"] = pct(c, n_all, 1)
        out[f"TOT.{ft}.pct_non_chaotic"] = pct(c_p, n_all, 1)
        out[f"TOT.{ft}.pct_divergent"] = pct(c_d, n_all, 2)
        out[f"TOT.{ft}.rho_cond_agg"] = pct(c, nb, 2)
        tot_c += c
        tot_p += c_p
        tot_d += c_d
    out["TOT.chaotic"] = str(tot_c)
    out["TOT.non_chaotic"] = str(tot_p)
    out["TOT.divergent"] = str(tot_d)


def section_representatives(root: Path, out: dict[str, Any]) -> None:
    """Fill the labels computed over the 28 representative configurations."""
    sweeps = load_all_sweeps(root)
    beta = kaiser_beta_global(sweeps)["beta"]
    representatives = list(consolidate_kaiser(sweeps, kaiser_beta=beta).values())

    for ft in TYPES:
        selected = [r for r in representatives if r.filter_type == ft]
        c = c_p = c_d = n_all = 0
        for r in selected:
            k = counts(r)
            c += k["nc"]
            c_p += k["nper"]
            c_d += k["ndiv"]
            n_all += k["n"]
        out[f"TOT28.{ft}.chaotic"] = str(c)
        out[f"TOT28.{ft}.non_chaotic"] = str(c_p)
        out[f"TOT28.{ft}.divergent"] = str(c_d)
        out[f"TOT28.{ft}.pct_chaotic"] = pct(c, n_all, 1)
        out[f"TOT28.{ft}.pct_non_chaotic"] = pct(c_p, n_all, 1)
        out[f"TOT28.{ft}.pct_divergent"] = pct(c_d, n_all, 2)

    n_low = n_cha_low = hp_cha_total = 0
    for r in representatives:
        gain = _abs_gain(r)
        h = np.asarray(r.lambda_max, dtype=np.float64)
        low = gain < LOW_GAIN
        chaotic = h > LAMBDA_CHAOS_THRESHOLD
        n_low += int(low.sum())
        n_cha_low += int((low & chaotic).sum())
        if r.filter_type == "highpass":
            hp_cha_total += int(chaotic.sum())
    out["GAIN28.n_absG_lt_0.1"] = str(n_low)
    out["GAIN28.chaotic_count_absG_lt_0.1"] = str(n_cha_low)
    out["GAIN28.highpass.chaotic_total"] = str(hp_cha_total)

    all_h = np.concatenate(
        [np.asarray(r.lambda_max, dtype=np.float64).ravel() for r in representatives]
    )
    positive = np.isfinite(all_h) & (all_h > 0.0)
    for lo, hi, label in (
        (1e-3, 2e-3, "POS28.bin_1_2"),
        (2e-3, 3e-3, "POS28.bin_2_3"),
        (3e-3, 4e-3, "POS28.bin_3_4"),
        (4e-3, 5e-3, "POS28.bin_4_5"),
    ):
        out[label] = str(int(np.count_nonzero(positive & (all_h > lo) & (all_h <= hi))))
    out["POS28.positive"] = str(int(np.count_nonzero(positive)))
    out["POS28.marginal_le_1e-3"] = str(
        int(np.count_nonzero(positive & (all_h > 0.0) & (all_h <= 1e-3)))
    )
    upper = [
        int(np.count_nonzero(positive & (all_h > low) & (all_h <= low + 1e-3)))
        for low in np.arange(5e-3, 2e-2, 1e-3)
    ]
    out["POS28.bin_5_20_min"] = str(min(upper))
    out["POS28.bin_5_20_max"] = str(max(upper))


def section_maps(best: dict[str, Any], out: dict[str, Any], *, prefix: str = "MAP.") -> None:
    """Fill one set of map labels with the given best rows."""
    out[f"{prefix}sqrt_beta"] = fmt(math.sqrt(DEFAULT_CONFIG.comm.henon.beta), 3)
    lp = best["lowpass"][0]["sr"]
    h = np.asarray(lp.lambda_max, dtype=np.float64)
    wc = np.asarray(lp.cutoff_grid, dtype=np.float64)  # already omega_c / pi
    nz = np.asarray(lp.num_taps_grid, dtype=np.int64) - 1
    entries, none = [], []
    for i, z in enumerate(nz):
        mask = h[i] > LAMBDA_CHAOS_THRESHOLD
        if mask.any():
            entries.append(f"{z}:{fmt(wc[np.flatnonzero(mask).max()], 2)}")
        else:
            none.append(str(z))
    out[f"{prefix}lowpass.max_wc_by_Nz"] = ", ".join(entries)
    out[f"{prefix}lowpass.Nz_without_chaos"] = ", ".join(none) if none else "none"

    hp = best["highpass"][0]["sr"]
    h = np.asarray(hp.lambda_max, dtype=np.float64)
    wc = np.asarray(hp.cutoff_grid, dtype=np.float64)
    nz = np.asarray(hp.num_taps_grid, dtype=np.int64) - 1
    ge6 = []
    for i, z in enumerate(nz):
        if z >= 6:
            mask = h[i] > LAMBDA_CHAOS_THRESHOLD
            ge6.append(
                f"{z}:{fmt(wc[np.flatnonzero(mask).max()], 2)}" if mask.any() else f"{z}:none"
            )
    out[f"{prefix}highpass.max_wc_Nz_ge6"] = ", ".join(ge6)
    i4 = int(np.flatnonzero(nz == 4)[0])
    cols4 = np.flatnonzero(h[i4] > LAMBDA_CHAOS_THRESHOLD)
    out[f"{prefix}highpass.Nz4_band"] = (
        f"[{fmt(wc[cols4.min()], 2)}, {fmt(wc[cols4.max()], 2)}]" if cols4.size else "none"
    )
    hm = np.nanmax(h)
    ii, jj = np.unravel_index(np.nanargmax(h), h.shape)
    out[f"{prefix}highpass.lambda_max"] = f"{fmt(hm, 4)} at Nz={nz[ii]}, wc/pi={fmt(wc[jj], 5)}"

    bp = best["bandpass"][0]["sr"]
    out[f"{prefix}bandpass.lambda_max"] = fmt(
        np.nanmax(np.asarray(bp.lambda_max, dtype=np.float64)), 4
    )

    bs = best["bandstop"][0]["sr"]
    h = np.asarray(bs.lambda_max, dtype=np.float64)
    nz = np.asarray(bs.num_taps_grid, dtype=np.int64) - 1
    no_div = [str(z) for i, z in enumerate(nz) if not np.isnan(h[i]).any()]
    all_div = [str(z) for i, z in enumerate(nz) if np.isnan(h[i]).all()]
    out[f"{prefix}bandstop.Nz_without_divergent"] = ", ".join(no_div) if no_div else "none"
    out[f"{prefix}bandstop.Nz_all_divergent"] = ", ".join(all_div) if all_div else "none"


def _fill_density(
    out: dict[str, Any],
    prefix: str,
    nz: np.ndarray,
    wc: np.ndarray,
    percent: np.ndarray,
    n_cont: np.ndarray,
) -> None:
    """Fill one set of density labels with the given table."""
    counts = np.rint(percent * n_cont[:, None] / 100.0).astype(np.int64)

    def band_mean(rows: np.ndarray, cols: np.ndarray) -> str:
        values = [
            Fraction(int(counts[k, j]), int(n_cont[k]))
            for k in np.flatnonzero(rows)
            for j in np.flatnonzero(cols)
            if n_cont[k] > 0
        ]
        if not values:
            return "n/a"
        mean = sum(values, Fraction(0)) / len(values) * 100
        return round_fraction(mean, 1)

    bands = {
        "<=0.1": wc <= 0.1,
        "(0.1,0.2]": (wc > 0.1) & (wc <= 0.2),
        "(0.2,0.4]": (wc > 0.2) & (wc <= 0.4),
        ">0.4": wc > 0.4,
    }
    ge8 = nz >= 8
    le7 = nz <= 7
    for label, cols in bands.items():
        out[f"{prefix}Nz_ge8.wc_{label}"] = band_mean(ge8, cols)
        out[f"{prefix}Nz_le7.wc_{label}"] = band_mean(le7, cols)
    le7_vals = [Decimal(out[f"{prefix}Nz_le7.wc_{label}"]) for label in bands]
    out[f"{prefix}Nz_le7_band_range"] = f"[{min(le7_vals)}, {max(le7_vals)}]"

    def point(kk: Any, jj: Any) -> str:
        n = int(n_cont[kk])
        count = int(counts[kk, jj])
        return f"Nz={nz[kk]}, wc/pi={fmt(wc[jj], 4)}, {pct(count, n, 1)}%, k={count} of n={n}"

    kk, jj = np.unravel_index(np.nanargmax(percent), percent.shape)
    out[f"{prefix}max_global"] = point(kk, jj)
    even = np.where((nz % 2 == 0)[:, None], percent, -np.inf)
    kk, jj = np.unravel_index(np.argmax(even), even.shape)
    out[f"{prefix}max_even_Nz"] = point(kk, jj)


def section_density(root: Path, out: dict[str, Any]) -> None:
    """Fill the representative and full density labels."""
    from chaotic_pfc.plotting.sweep import chaotic_density_norm_table

    sweeps = load_all_sweeps(root)
    kaiser_beta = kaiser_beta_global(sweeps)["beta"]
    consolidated = consolidate_kaiser(sweeps, kaiser_beta=kaiser_beta)
    nz, wc, percent, n_cont = chaotic_density_norm_table(
        root, strict=True, sweeps=consolidated.values()
    )
    _fill_density(out, "DEN.", nz, wc, percent, n_cont)

    # The PFC figure and text use the full 184-configuration density, while
    # the JCIS uses the 28 representative configurations. Keep both sets of
    # labels so the two manuscripts can be checked against the same run.
    nz_full, wc_full, percent_full, n_cont_full = chaotic_density_norm_table(root, strict=True)
    _fill_density(out, "DEN_FULL.", nz_full, wc_full, percent_full, n_cont_full)


def section_concordance(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Fill the ``CONCORDANCE.*`` labels."""
    for ft in TYPES:
        fx = fixed_of(recs, ft)
        arrs = [np.asarray(fx[w].lambda_max, dtype=np.float64) for w, _, _ in FIXED]
        cls = np.stack(
            [
                np.where(
                    np.isnan(a),
                    -1,
                    np.where(a > LAMBDA_CHAOS_THRESHOLD, 1, 0),
                )
                for a in arrs
            ]
        )
        agree = np.all(cls == cls[0], axis=0)
        orders = np.asarray(fx["boxcar"].num_taps_grid, dtype=np.int64)
        cutoffs = np.asarray(fx["boxcar"].cutoff_grid, dtype=np.float64)
        # [30] Hann and Bartlett have non-finite FIR coefficients for two taps.
        # Those cells stay divergent in maps and counts, but cannot participate
        # in a comparison whose other windows have a finite filter there.
        valid = np.ones_like(agree, dtype=bool)
        for w, _name, _sidelobe in FIXED:
            bank, _gains = precompute_fir_bank(orders, cutoffs, ft, w)
            valid &= np.isfinite(bank).all(axis=2)
        nz = orders - 1
        le10 = (nz <= 10)[:, None] & valid
        gt20 = (nz > 20)[:, None] & valid
        out[f"CON.{ft}.pooled_Nz_le10"] = pct(int(agree[le10].sum()), int(le10.sum()), 1)
        out[f"CON.{ft}.pooled_Nz_gt20"] = pct(int(agree[gt20].sum()), int(gt20.sum()), 1)
        if ft == "lowpass":
            out["CON.lowpass.disagreement_pct_Nz_le10"] = pct(
                int((~agree[le10]).sum()), int(le10.sum()), 0
            )
        if ft == "lowpass":
            agreement_pct = [
                100.0 * int(agree[i][valid[i]].sum()) / int(valid[i].sum())
                for i in range(agree.shape[0])
                if valid[i].any()
            ]
            out["CON.lowpass.max_disagreement_per_Nz"] = (
                round(100.0 - min(agreement_pct), 1) if agreement_pct else 0.0
            )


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


# ── DC-gain analysis ────────────────────────────────────────────────────────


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
    for nz in nz_vals:
        if sum(counts[nz]):
            lines.append(f"{nz:>4} | " + " ".join(f"{c:>7d}" for c in counts[nz]))
    out[key] = "\n".join(lines)


def section_gain(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """DC-gain (G = sum of coefficients) composition analysis."""
    n_low = n_per_low = n_cha_low = 0
    hp_cha_total = hp_cha_low = 0
    lp_fin_chaotic = lp_fin_periodic = lp_fin_divergent = 0
    for r in recs:
        gain = _abs_gain(r)
        h = np.asarray(r.lambda_max, dtype=np.float64)
        low = gain < LOW_GAIN
        nan = np.isnan(h)
        chaotic = h > LAMBDA_CHAOS_THRESHOLD
        periodic = (~nan) & (h <= LAMBDA_CHAOS_THRESHOLD)

        n_low += int(low.sum())
        n_per_low += int((low & periodic).sum())
        n_cha_low += int((low & chaotic).sum())

        if r.filter_type == "highpass":
            hp_cha_total += int(chaotic.sum())
            hp_cha_low += int((low & chaotic).sum())

        if r.filter_type == "lowpass":
            finite = np.isfinite(gain)
            lp_fin_chaotic += int((finite & chaotic).sum())
            lp_fin_periodic += int((finite & periodic).sum())
            lp_fin_divergent += int((finite & nan).sum())

    out["GAIN.n_absG_lt_0.1"] = str(n_low)
    out["GAIN.bounded_count_absG_lt_0.1"] = str(n_per_low)
    out["GAIN.bounded_pct_absG_lt_0.1"] = pct(n_per_low, n_low, 1)
    out["GAIN.chaotic_count_absG_lt_0.1"] = str(n_cha_low)
    out["GAIN.highpass.chaotic_absG_lt_0.1"] = str(hp_cha_low)
    out["GAIN.highpass.chaotic_total"] = str(hp_cha_total)

    lp_fin_total = lp_fin_chaotic + lp_fin_periodic + lp_fin_divergent
    out["GAIN.lowpass.chaotic_pct"] = pct(lp_fin_chaotic, lp_fin_total, 1)
    out["GAIN.lowpass.non_chaotic_pct"] = pct(lp_fin_periodic, lp_fin_total, 1)
    out["GAIN.lowpass.divergent_pct"] = pct(lp_fin_divergent, lp_fin_total, 1)

    _gain_band_table(recs, "highpass", out, "GAIN.highpass.Nz_x_wc")
    _gain_band_table(recs, "bandpass", out, "GAIN.bandpass.Nz_x_wc")


# ── slow quantities (extras) ────────────────────────────────────────────────


def _sweep_source_path(root: Path, sr: SweepResult) -> Path | None:
    """Return the canonical ``.npz`` path of *sr* under *root*, if present."""
    if sr.window == "kaiser":
        beta = float(sr.metadata.get("kaiser_beta", 0.0))
        path = root / "kaiser" / sr.filter_type / f"beta_{beta:.2f}" / "variables_lyapunov.npz"
    else:
        name = WINDOW_DISPLAY_NAMES.get(sr.window, sr.window)
        path = root / f"{name} ({sr.filter_type})" / "variables_lyapunov.npz"
    return path if path.is_file() else None


def _sweep_content_sha256(sr: SweepResult) -> str:
    """Hash the in-memory sweep when no canonical file can be located."""
    digest = hashlib.sha256()
    for label, value in (
        ("window", sr.window),
        ("filter_type", sr.filter_type),
        ("metadata", json.dumps(sr.metadata, sort_keys=True, default=str)),
    ):
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    for label, array in (
        ("lambda_max", sr.lambda_max),
        ("lambda_std", sr.lambda_std),
        ("num_taps_grid", sr.num_taps_grid),
        ("cutoff_grid", sr.cutoff_grid),
        ("n_iters_used", sr.n_iters_used),
        ("v_mean", sr.v_mean),
    ):
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        if array is None:
            digest.update(b"none")
        else:
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.dtype).encode("utf-8"))
            digest.update(str(contiguous.shape).encode("utf-8"))
            digest.update(contiguous.tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _seed_cache_identity(root: Path, sr: SweepResult) -> tuple[str, str, Path | None]:
    """Return the provenance-keyed cache stem, digest and source path."""
    source = _sweep_source_path(root, sr)
    if source is not None:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        digest = _sweep_content_sha256(sr)
    beta = float(sr.metadata.get("kaiser_beta", 0.0))
    stem = f"{sr.filter_type}.{sr.window}.{beta:g}.{digest}"
    return stem, digest, source


def seed_runs(root: Path, recs: Sequence[SweepResult]) -> dict[str, Any]:
    """Fill the ``SEED.*`` labels with protocol D.

    Protocol D repeats, for every filter type, the best Kaiser configuration
    and the best fixed-window configuration by ``Nc``; the bandstop type also
    repeats Hamming.  It also repeats the four global-β candidates of
    Section IV-E.  The ten seeds are 1 to 9 and 42.
    """
    from chaotic_pfc.sweep import run_sweep

    cache = CACHE / "seeds"
    cache.mkdir(parents=True, exist_ok=True)
    configs: dict[str, list[dict[str, Any]]] = {}
    for ft in TYPES:
        fx = fixed_of(recs, ft)
        fixed_best = max(fx.values(), key=lambda r: counts(r)["nc"])
        kb = best_kaiser(recs, ft)
        rows: list[dict[str, Any]] = [
            {"role": "best_kaiser", "name": kaiser_label(kb), "sr": kb},
            {
                "role": "best_fixed",
                "name": WINDOW_DISPLAY_NAMES.get(fixed_best.window, fixed_best.window),
                "sr": fixed_best,
            },
        ]
        if ft == "bandstop" and fixed_best.window != "hamming":
            rows.append(
                {
                    "role": "bandstop_hamming",
                    "name": WINDOW_DISPLAY_NAMES.get("hamming", "Hamming"),
                    "sr": fx["hamming"],
                }
            )
        if ft == "lowpass":
            beta16 = [
                r
                for r in recs
                if r.filter_type == ft
                and is_kaiser(r)
                and abs(float(r.metadata["kaiser_beta"]) - 16.0) < 1e-9
            ]
            if beta16:
                rows.append(
                    {
                        "role": "lowpass_beta16",
                        "name": kaiser_label(beta16[0]),
                        "sr": beta16[0],
                    }
                )
        present = {
            round(float(row["sr"].metadata["kaiser_beta"]), 6)
            for row in rows
            if is_kaiser(row["sr"])
        }
        for beta in GLOBAL_KAISER_BETAS:
            if round(beta, 6) in present:
                continue
            try:
                sr_beta = kaiser_at_beta(recs, ft, beta)
            except ValueError:
                continue
            rows.append({"role": "global_beta", "name": kaiser_label(sr_beta), "sr": sr_beta})
            present.add(round(beta, 6))
        for beta in FILTER_KAISER_BETAS[ft]:
            if round(beta, 6) in present:
                continue
            try:
                sr_beta = kaiser_at_beta(recs, ft, beta)
            except ValueError:
                continue
            rows.append({"role": "filter_beta", "name": kaiser_label(sr_beta), "sr": sr_beta})
            present.add(round(beta, 6))
        configs[ft] = rows

    results: dict[str, Any] = {}
    for ft, rows in configs.items():
        for row in rows:
            sr = row["sr"]
            key = f"{ft}.{sr.window}.{float(sr.metadata.get('kaiser_beta', 0)):g}"
            cache_stem, digest, source = _seed_cache_identity(root, sr)
            ncs = {}
            for seed in SEED_LIST:
                f = cache / f"{cache_stem}.seed{seed}.json"
                if f.exists():
                    ncs[seed] = json.loads(f.read_text())["nc"]
                    continue
                m = sr.metadata
                res = run_sweep(
                    window=sr.window,
                    filter_type=sr.filter_type,
                    kaiser_beta=float(m["kaiser_beta"]),
                    num_taps_grid=sr.num_taps_grid,
                    cutoff_grid=sr.cutoff_grid,
                    bandwidth=float(m.get("bandwidth", BANDWIDTH)),
                    n_iter=int(m["n_iter"]),
                    n_map=int(m["n_map"]),
                    n_initial=int(m["n_initial"]),
                    alpha=float(m["alpha"]),
                    beta=float(m["beta"]),
                    seed=seed,
                    adaptive=bool(m["adaptive"]),
                    n_map_min=int(m["n_map_min"]),
                    tol=float(m["tol"]),
                    fallback_mode=1,
                    warmup=True,
                )
                nc = int(np.count_nonzero(np.asarray(res.lambda_max) > LAMBDA_CHAOS_THRESHOLD))
                ncs[seed] = nc
                payload: dict[str, Any] = {"nc": nc, "seed": seed, "sha256": digest}
                if source is not None:
                    payload["source"] = str(source)
                f.write_text(json.dumps(payload))
            results[key] = {
                "ft": ft,
                "role": row["role"],
                "label": row["name"],
                "ncs": ncs,
                "kaiser": is_kaiser(sr),
                "beta": float(sr.metadata["kaiser_beta"]) if is_kaiser(sr) else None,
                "sha256": digest,
            }
    return results


def seed_statistics(seeds: dict[str, Any]) -> dict[str, str]:
    """Return the seed labels for the global-β comparison of Section IV-E."""
    by_filter_beta = {
        (info["ft"], round(float(info["beta"]), 6)): info
        for info in seeds.values()
        if info.get("beta") is not None
    }
    out: dict[str, str] = {}
    emitted: set[tuple[str, float]] = set()
    for beta in GLOBAL_KAISER_BETAS:
        rows: list[dict[str, Any]] = []
        for ft in TYPES:
            info = by_filter_beta.get((ft, round(beta, 6)))
            if info is None:
                rows = []
                break
            rows.append(info)
        if not rows:
            continue
        for ft, info in zip(TYPES, rows, strict=True):
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out[f"SEED.{ft}.{beta:.1f}.mean"] = fmt(np.mean(values), 2)
            out[f"SEED.{ft}.{beta:.1f}.std"] = fmt(np.std(values, ddof=1), 2)
            emitted.add((ft, round(beta, 6)))
        totals = [sum(info["ncs"][seed] for info in rows) for seed in SEED_LIST]
        out[f"SEED.global.{beta:.1f}.mean_cells"] = fmt(np.mean(totals), 2)
        out[f"SEED.global.{beta:.1f}.std_cells"] = fmt(np.std(totals, ddof=1), 2)
        out[f"SEED.global.{beta:.1f}.mean_pct"] = fmt(
            100.0 * np.mean(totals) / GLOBAL_KAISER_CELLS, 4
        )
        out[f"SEED.global.{beta:.1f}.std_pct"] = fmt(
            100.0 * np.std(totals, ddof=1) / GLOBAL_KAISER_CELLS, 4
        )
    for ft, betas in FILTER_KAISER_BETAS.items():
        for beta in betas:
            key = (ft, round(beta, 6))
            if key in emitted:
                continue
            info = by_filter_beta.get(key)
            if info is None:
                continue
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out[f"SEED.{ft}.{beta:.1f}.mean"] = fmt(np.mean(values), 2)
            out[f"SEED.{ft}.{beta:.1f}.std"] = fmt(np.std(values, ddof=1), 2)
            emitted.add(key)
    for info in seeds.values():
        if info["ft"] == "bandstop" and info["role"] == "best_fixed":
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out["SEED.bandstop.rectangular.mean"] = fmt(np.mean(values), 2)
            out["SEED.bandstop.rectangular.std"] = fmt(np.std(values, ddof=1), 2)
            break
    return out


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
        n_iter=500,
        n_map=3000,
        n_initial=25,
        adaptive=True,
        n_map_min=500,
        tol=1e-3,
        seed=42,
    )
    return float(result.lambda_max[0, 0])


def pct_float(num: float, den: float, places: int) -> str:
    """Format ``num/den`` as a percentage string."""
    if den == 0:
        return "n/a"
    return round_decimal(Decimal(repr(100.0 * num)) / Decimal(repr(den)), places)


# ── driver ──────────────────────────────────────────────────────────────────


def section_phase_b_numbers(recs: Sequence[SweepResult], out: dict[str, Any]) -> None:
    """Labels for the numerical statements added in the final revision."""
    kaiser_beta = kaiser_beta_global(kaiser_map(recs))["beta"]
    all_h = np.concatenate([np.asarray(r.lambda_max, dtype=np.float64).ravel() for r in recs])
    positive = np.isfinite(all_h) & (all_h > 0.0)
    bins = (
        (1e-3, 2e-3, "POS.bin_1_2"),
        (2e-3, 3e-3, "POS.bin_2_3"),
        (3e-3, 4e-3, "POS.bin_3_4"),
        (4e-3, 5e-3, "POS.bin_4_5"),
    )
    for low, high, label in bins:
        out[label] = str(int(np.count_nonzero(positive & (all_h > low) & (all_h <= high))))
    out["POS.positive"] = str(int(np.count_nonzero(positive)))
    out["POS.marginal_le_1e-3"] = str(
        int(np.count_nonzero(positive & (all_h > 0.0) & (all_h <= 1e-3)))
    )
    upper = [
        int(np.count_nonzero(positive & (all_h > low) & (all_h <= low + 1e-3)))
        for low in np.arange(5e-3, 2e-2, 1e-3)
    ]
    out["POS.bin_5_20_min"] = str(min(upper))
    out["POS.bin_5_20_max"] = str(max(upper))

    lowpass = next(r for r in recs if r.filter_type == "lowpass" and r.window == "boxcar")
    highpass = next(r for r in recs if r.filter_type == "highpass" and r.window == "boxcar")
    out["GRID.lowpass_bandpass"] = str(np.asarray(lowpass.lambda_max).size)
    out["GRID.highpass_bandstop"] = str(np.asarray(highpass.lambda_max).size)
    out["KAI.max_taps"] = str(max(int(np.max(r.num_taps_grid)) for r in recs))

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
    if band is not None:
        hb = np.asarray(band.lambda_max, dtype=np.float64)
        nz = np.asarray(band.num_taps_grid, dtype=np.int64) - 1
        wc = np.asarray(band.cutoff_grid, dtype=np.float64)
        runs_by_nz: dict[int, list[tuple[int, int]]] = {}
        for k, order in enumerate(nz):
            chaotic = np.isfinite(hb[k]) & (hb[k] > LAMBDA_CHAOS_THRESHOLD)
            runs: list[tuple[int, int]] = []
            start = None
            for j, value in enumerate(chaotic):
                if value and start is None:
                    start = j
                elif not value and start is not None:
                    runs.append((start, j - 1))
                    start = None
            if start is not None:
                runs.append((start, len(chaotic) - 1))
            runs_by_nz[int(order)] = runs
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

    hamming = next(
        (r for r in recs if r.filter_type == "lowpass" and r.window == "hamming"),
        None,
    )
    if hamming is not None:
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


def compute(root: Path, extras: bool, args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Compute every manuscript quantity and return the label mapping."""
    recs = load_all(root, args)
    out: dict[str, Any] = {}
    section_recalc(recs, out)
    best = section_table2_table3(recs, out)
    best_per_filter = {
        ft: sorted(
            candidates(recs, ft, float(best_kaiser(recs, ft).metadata["kaiser_beta"])),
            key=lambda r: (-r["nc"], r["name"]),
        )
        for ft in TYPES
    }
    section_spearman(recs, out)
    section_totals(recs, out)
    section_maps(best, out)
    section_maps(best_per_filter, out, prefix="MAP_PER_FILTER.")
    section_density(root, out)
    section_concordance(recs, out)
    section_kaiser(recs, out)
    section_attenuation(out)
    section_width_spearman(recs, out)
    section_robustness(recs, best, out)
    section_threshold_sensitivity(best, out)
    section_cost(recs, out)
    section_gain(recs, out)
    section_representatives(root, out)
    section_review_metrics(out)
    section_phase_b_numbers(recs, out)
    if extras:
        seeds = seed_runs(root, recs)
        for key, info in seeds.items():
            ncs = list(info["ncs"].values())
            out[f"SEED.{key}"] = (
                f"{info['label']}: Nc mean={fmt(np.mean(ncs), 2)} sd={fmt(np.std(ncs, ddof=1), 2)} "
                f"min={min(ncs)} max={max(ncs)} seed42={info['ncs'][42]} "
                f"(seeds {SEED_LIST}: {ncs})"
            )
        for ft in TYPES:
            kaiser = [v for v in seeds.values() if v["ft"] == ft and v["role"] == "best_kaiser"]
            fixed = [v for v in seeds.values() if v["ft"] == ft and v["role"] == "best_fixed"]
            if kaiser and fixed:
                k = kaiser[0]
                f = fixed[0]
                wins = sum(k["ncs"][s] > f["ncs"][s] for s in SEED_LIST)
                out[f"SEED.kaiser_gt_fixed.{ft}"] = f"{wins}/{len(SEED_LIST)} seeds"
        out.update(seed_statistics(seeds))
        full_mean, full_residual = validation_ns1_exact()
        single_mean = validation_single_vector()
        out["VAL.ns1"] = {
            "lambda1_mean": fmt(full_mean, 4),
            "rel_err_pct": pct_float(abs(full_mean - 0.41922), 0.41922, 2),
            "max_sum_residual": f"{full_residual:.2e}",
        }
        out["VAL.ns1.full_spectrum"] = fmt(full_mean, 4)
        out["VAL.ns1.single_vector"] = fmt(single_mean, 4)
        out["VAL.ns1.full_vs_ref"] = pct_float(abs(full_mean - 0.41922), 0.41922, 2)
        out["VAL.ns1.single_vs_full"] = pct_float(abs(single_mean - full_mean), full_mean, 2)
        out["VAL.ns1.single_vs_ref"] = pct_float(abs(single_mean - 0.41922), 0.41922, 2)
        out["COST.machine"] = f"{cpu_model()}, {os.cpu_count()} logical CPUs"
    wall = CACHE / "regen_seconds.txt"
    if wall.exists():
        out["COST.regen_wall_seconds"] = wall.read_text().strip()
    return out


def compare(old: dict[str, Any], new: dict[str, Any]) -> None:
    """Print a line-by-line diff of two ``compute`` outputs."""
    keys = list(dict.fromkeys(list(new.keys()) + list(old.keys())))
    print(f"{'label':<36} | old | new | changed?")
    for k in keys:
        a = old.get(k, "n/a")
        b = new.get(k, "n/a")
        if isinstance(a, dict):
            a = json.dumps(a, sort_keys=True)
        if isinstance(b, dict):
            b = json.dumps(b, sort_keys=True)
        changed = "yes" if a != b else "no"
        print(f"{k} | {a} | {b} | {changed}")


# ── threshold sensitivity (report only; does not feed the JSON) ─────────────

SENS_THRESHOLDS = (0.0, 1e-3, 5e-3)


def counts_at(sr: SweepResult, thr: float) -> int:
    """Return the number of points above ``thr``."""
    h = np.asarray(sr.lambda_max, dtype=np.float64)
    return int(np.count_nonzero(h > thr))


def candidates_at(recs: Sequence[SweepResult], ft: str, thr: float) -> list[dict[str, Any]]:
    """Return the fixed-window rows above ``thr``."""
    fx = fixed_of(recs, ft)
    rows = [
        {"name": name, "sr": fx[w], "db": db, "nc": counts_at(fx[w], thr)} for w, name, db in FIXED
    ]
    cands = [r for r in recs if r.filter_type == ft and is_kaiser(r)]
    kb = max(cands, key=lambda r: (counts_at(r, thr), -float(r.metadata["kaiser_beta"])))
    rows.append({"name": kaiser_label(kb), "sr": kb, "db": None, "nc": counts_at(kb, thr)})
    return rows


def sensitivity_report(recs: Sequence[SweepResult]) -> str:
    """Return the threshold sensitivity report as text."""
    per: dict[float, Any] = {}
    for thr in SENS_THRESHOLDS:
        allrows: list[Any] = []
        t2 = {}
        sp = {}
        for ft in TYPES:
            rows = candidates_at(recs, ft, thr)
            t2[ft] = sorted(rows, key=lambda r: (-r["nc"], r["name"]))[:2]
            allrows.extend((ft, r) for r in rows)
            fixed = [r for r in rows if r["db"] is not None]
            db = np.array([r["db"] for r in fixed], dtype=np.float64)
            nc = np.array([r["nc"] for r in fixed], dtype=np.float64)
            rs, p = spearman_exact(db, nc)
            sp[ft] = (rs, p)
        order = sorted(allrows, key=lambda q: (-q[1]["nc"], q[0], q[1]["name"]))
        per[thr] = {"order": order, "t2": t2, "sp": sp}

    def tag(ft: Any, r: Any) -> str:
        return f"{ft} {r['name']}"

    base = per[0.0]
    lines = ["(a) Table III order (28 rows), Nc = count(h > thr)", ""]
    header = f"{'rank':>4} | {'thr=0':<52} {'Nc':>5} | {'thr=1e-3':<52} {'Nc':>5} | {'thr=5e-3':<52} {'Nc':>5}"
    lines.append(header)
    changed = {thr: 0 for thr in SENS_THRESHOLDS}
    for k in range(28):
        cells = []
        for thr in SENS_THRESHOLDS:
            ft, r = per[thr]["order"][k]
            cells.append((tag(ft, r), r["nc"]))
            if (ft, r["name"]) != (base["order"][k][0], base["order"][k][1]["name"]):
                changed[thr] += 1
        mark = "" if all(c[0] == cells[0][0] for c in cells) else " *"
        lines.append(
            f"{k + 1:>4} | {cells[0][0]:<52} {cells[0][1]:>5} | {cells[1][0]:<52} {cells[1][1]:>5} | {cells[2][0]:<52} {cells[2][1]:>5}{mark}"
        )
    lines.append("")
    lines.append(
        "rows whose position differs from thr=0: "
        + ", ".join(f"thr={thr:g}: {changed[thr]}" for thr in SENS_THRESHOLDS[1:])
    )
    lines += ["", "(b) Table II: the two lines of each type (by Nc, ties by name)", ""]
    for ft in TYPES:
        for thr in SENS_THRESHOLDS:
            top = per[thr]["t2"][ft]
            desc = " ; ".join(f"{r['name']} Nc={r['nc']}" for r in top)
            lines.append(f"{ft:<9} thr={thr:<6g} {desc}")
        lines.append("")
    lines += ["(c) Spearman r_s and exact p per type (6 fixed windows)", ""]
    for ft in TYPES:
        sp_cells = [
            f"thr={thr:g}: r_s={per[thr]['sp'][ft][0]:+.3f} p={per[thr]['sp'][ft][1]:.4f}"
            for thr in SENS_THRESHOLDS
        ]
        lines.append(f"{ft:<9} " + " | ".join(sp_cells))
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc paper numbers``."""
    parser = subparsers.add_parser(
        "numbers",
        help="Recompute every manuscript number from the versioned sweeps.",
        description="Recompute every manuscript number from the versioned sweeps.",
    )
    parser.add_argument("--sweeps", type=Path, help="Root directory of the sweep checkpoints.")
    parser.add_argument(
        "--json", type=Path, help="Write the computed numbers as JSON to this path."
    )
    parser.add_argument(
        "--extras", action="store_true", help="also run seeds and the Ns=1 validation"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("OLD", "NEW"),
        help="Compare two previously written JSON files.",
    )
    parser.add_argument(
        "--sensitivity", action="store_true", help="print the threshold sensitivity report"
    )
    parser.set_defaults(_run=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``chaotic-pfc paper numbers``."""
    if args.compare:
        old = json.loads(args.compare[0].read_text())
        new = json.loads(args.compare[1].read_text())
        compare(old, new)
        return 0
    if args.sensitivity:
        if not args.sweeps:
            raise SystemExit("--sweeps is required with --sensitivity")
        print(sensitivity_report(load_all(args.sweeps, args)))
        return 0
    if not args.sweeps or not args.json:
        raise SystemExit("--sweeps and --json are required unless --compare is given")
    # ``firwin`` emits "invalid value encountered in divide" for the Hann and
    # Bartlett lowpass/bandpass cells whose coefficients are non-finite; those
    # cells are classified as divergent on purpose (see the algorithm docs).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered in divide", category=RuntimeWarning
        )
        out = compute(args.sweeps, args.extras, args)
    if not getattr(args, "quiet", False):
        print(
            "note: non-finite FIR coefficients (Hann/Bartlett lowpass/bandpass) "
            "are expected and classified as divergent.",
            file=sys.stderr,
        )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in out.items():
        print(f"{k} = {v}")
    return 0
