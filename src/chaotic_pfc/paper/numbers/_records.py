"""Shared records, constants and small helpers for the manuscript numbers."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._output import progress
from chaotic_pfc._rounding import pct as pct
from chaotic_pfc._rounding import round_decimal
from chaotic_pfc.stats import lmax_statistics
from chaotic_pfc.sweep import LAMBDA_CHAOS_THRESHOLD, SweepResult, load_sweep
from chaotic_pfc.sweep._types import WINDOW_SIDELOBE_DB

TYPES = ("lowpass", "highpass", "bandpass", "bandstop")

LOW_GAIN = 0.1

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

GLOBAL_KAISER_BETAS = (15.0, 15.5, 16.0, 16.5)

FILTER_KAISER_BETAS = {
    "lowpass": (16.0, 16.5, 17.0, 17.5),
    "highpass": (15.0, 15.5, 16.0, 16.5),
    "bandpass": (15.0, 15.5, 16.0, 16.5),
    "bandstop": (0.5, 1.0, 1.5, 2.0),
}

GLOBAL_KAISER_CELLS = 12000

REFERENCE_SPHERE_RADIUS = 0.01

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


def fmt(x: Any, places: int) -> str:
    """Round a float with ROUND_HALF_UP to *places* decimals."""
    return round_decimal(repr(float(x)), places)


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


def pct_float(num: float, den: float, places: int) -> str:
    """Format ``num/den`` as a percentage string."""
    if den == 0:
        return "n/a"
    return round_decimal(Decimal(repr(100.0 * num)) / Decimal(repr(den)), places)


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
