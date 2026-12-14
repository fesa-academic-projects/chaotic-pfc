"""Manuscript numbers: sections."""

from __future__ import annotations

import itertools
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
    consolidate_kaiser,
    kaiser_beta_global,
    load_all_sweeps,
)
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    SweepResult,
    precompute_fir_bank,
)

from ._cost import _abs_gain
from ._records import (
    FIXED,
    FIXED_CONFIGS,
    KAISER_CONFIGS,
    LOW_GAIN,
    N_KAISER_BETAS,
    N_SWEEPS,
    NMAP,
    ODD_SWEEPS,
    REFERENCE_SPHERE_RADIUS,
    REVIEW_N_LOWPASS,
    REVIEW_N_PER_TYPE,
    REVIEW_N_POINTS,
    REVIEW_RANGE,
    TOTAL_POINTS,
    TYPES,
    candidates,
    counts,
    fixed_of,
    fmt,
    kaiser_map,
    table2_row,
)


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
