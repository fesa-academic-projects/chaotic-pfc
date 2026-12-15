#!/usr/bin/env python3
"""Per-configuration statistics read from the versioned ``.npz`` checkpoints.

Reads only the checkpoints (no recomputation). The classification is NOT
stored in the files, so it is reconstructed from ``h``: ``NaN`` is a diverged
orbit, ``h > LAMBDA_CHAOS_THRESHOLD`` is chaotic and
``h <= LAMBDA_CHAOS_THRESHOLD`` is non-chaotic. That reconstruction is
a caveat, not a measurement, and the ``NaN`` count per configuration is
printed so the assumption is visible.

Divergence rule, read from the kernel (``_kernel.py``): a cell becomes ``NaN``
when at least one of the 25 initial conditions diverges during the ``n_discard``
burn-in (an OR over the ensemble in ``_burn_in_n12`` and ``_burn_in_nN`` inside
``_sweep_kernel``). An IC that diverges later, inside the ``n_map`` Lyapunov
window, is dropped and the cell value is the mean over the remaining finite ICs
(``_lyap_online_core``, ``_lyap_online_core_v`` and ``_samples_summary``).

Usage::

    chaotic-pfc checkpoints stats --sweep-dir data/sweeps \
        --tex articles/jcis/article.tex --csv /tmp/sweep_stats.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from chaotic_pfc.paper import audit as audit_paper
from chaotic_pfc.sweep import LAMBDA_CHAOS_THRESHOLD, load_sweep
from chaotic_pfc.sweep._types import WINDOW_SIDELOBE_DB

CSV_FIELDS = [
    "filter_type",
    "window",
    "kaiser_beta",
    "N_grid",
    "N_chaotic",
    "N_non_chaotic",
    "N_divergent",
    "N_bounded",
    "rho_cond_pct",
    "rho_abs_pct",
    "n_fallback",
    "n_fallback_frac",
    "niters_min",
    "niters_q1",
    "niters_median",
    "niters_q3",
    "niters_max",
    "niters_at_cap_frac",
]


def _percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else float("nan")


class ConfigStats(TypedDict):
    """Per-configuration statistics read from one checkpoint."""

    path: str
    filter_type: str
    window: str
    kaiser_beta: float | None
    N_grid: int
    N_chaotic: int
    N_non_chaotic: int
    N_divergent: int
    N_bounded: int
    rho_cond_pct: float
    rho_abs_pct: float
    n_fallback: int
    n_fallback_frac: float
    niters_min: float
    niters_q1: float
    niters_median: float
    niters_q3: float
    niters_max: float
    niters_at_cap_frac: float


def load_configs(sweep_dir: Path) -> list[ConfigStats]:
    """Load the per-configuration statistics from the checkpoints."""
    configs: list[ConfigStats] = []
    for path in sorted(sweep_dir.rglob("variables_lyapunov.npz")):
        sr = load_sweep(path)
        md = sr.metadata
        h = np.asarray(sr.lambda_max, dtype=float)
        finite = np.isfinite(h)
        chaotic = finite & (h > LAMBDA_CHAOS_THRESHOLD)
        non_chaotic = finite & (h <= LAMBDA_CHAOS_THRESHOLD)
        divergent = ~finite
        n_grid = int(h.size)
        n_chaotic = int(np.count_nonzero(chaotic))
        n_non_chaotic = int(np.count_nonzero(non_chaotic))
        n_divergent = int(np.count_nonzero(divergent))
        n_bounded = n_grid - n_divergent
        n_fallback = int(md.get("n_fallback", 0))
        niters = (
            np.asarray(sr.n_iters_used, dtype=float)[finite]
            if sr.n_iters_used is not None
            else np.array([], dtype=float)
        )
        cap = float(md.get("n_map", 0) or 0)
        at_cap = (
            float(np.count_nonzero(niters >= cap) / niters.size) if niters.size and cap else 0.0
        )
        configs.append(
            {
                "path": str(path),
                "filter_type": sr.filter_type,
                "window": sr.window,
                "kaiser_beta": md.get("kaiser_beta"),
                "N_grid": n_grid,
                "N_chaotic": n_chaotic,
                "N_non_chaotic": n_non_chaotic,
                "N_divergent": n_divergent,
                "N_bounded": n_bounded,
                "rho_cond_pct": 100.0 * n_chaotic / n_bounded if n_bounded else float("nan"),
                "rho_abs_pct": 100.0 * n_chaotic / n_grid if n_grid else float("nan"),
                "n_fallback": n_fallback,
                "n_fallback_frac": n_fallback / n_grid if n_grid else float("nan"),
                "niters_min": _percentile(niters, 0),
                "niters_q1": _percentile(niters, 25),
                "niters_median": _percentile(niters, 50),
                "niters_q3": _percentile(niters, 75),
                "niters_max": _percentile(niters, 100),
                "niters_at_cap_frac": at_cap,
            }
        )
    return configs


def _sort_key(config: ConfigStats) -> tuple[str, str, float]:
    beta = config["kaiser_beta"]
    return (config["filter_type"], config["window"], -1.0 if beta is None else float(beta))


def print_table(configs: list[ConfigStats]) -> None:
    """Print the per-configuration statistics table."""
    header = (
        f"{'filter':<9} {'window':<15} {'beta':>5} {'N_grid':>6} {'N_chaotic':>9} "
        f"{'N_non_chaotic':>13} {'N_divergent':>11} {'rho_cond%':>8} {'rho_abs%':>8} "
        f"{'n_fb':>5} {'fb_frac':>8}"
    )
    print(header)
    print("-" * len(header))
    for cfg in configs:
        beta = "-" if cfg["kaiser_beta"] is None else f"{float(cfg['kaiser_beta']):.1f}"
        print(
            f"{cfg['filter_type']:<9} {cfg['window']:<15} {beta:>5} {cfg['N_grid']:>6} "
            f"{cfg['N_chaotic']:>9} {cfg['N_non_chaotic']:>13} {cfg['N_divergent']:>11} "
            f"{cfg['rho_cond_pct']:>8.2f} {cfg['rho_abs_pct']:>8.2f} "
            f"{cfg['n_fallback']:>5} {cfg['n_fallback_frac']:>8.4f}"
        )


def write_csv(configs: list[ConfigStats], path: Path) -> None:
    """Write the statistics table as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for cfg in configs:
            writer.writerow({key: cfg.get(key) for key in CSV_FIELDS})


def _article_rows(tex_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = tex_path.read_text(encoding="utf-8", errors="replace")
    clean = audit_paper._strip_comments(text)
    best_tab = audit_paper._extract_tabular(clean, "tab:best")
    rank_tab = audit_paper._extract_tabular(clean, "tab:ranking")
    best = audit_paper._parse_best_rows(best_tab)[0] if best_tab else []
    ranking = audit_paper._parse_ranking_rows(rank_tab)[0] if rank_tab else []
    return best, ranking


def _norm_window(name: str) -> str:
    key = name.lower().replace("-", "").replace(" ", "")
    return "boxcar" if key == "rectangular" else key


def _match_config(row: dict[str, Any], configs: list[ConfigStats]) -> ConfigStats | None:
    filt = row.get("filter_key", row["filter"].lower())
    window = row["window"]
    if window.startswith("Kaiser"):
        digits = "".join(ch if ch.isdigit() or ch == "." else " " for ch in window).split()
        beta = float(digits[0]) if digits else None
        for cfg in configs:
            if (
                cfg["filter_type"] == filt
                and cfg["window"] == "kaiser"
                and beta is not None
                and cfg["kaiser_beta"] is not None
                and abs(float(cfg["kaiser_beta"]) - beta) < 1e-6
            ):
                return cfg
        return None
    for cfg in configs:
        if cfg["filter_type"] == filt and _norm_window(cfg["window"]) == _norm_window(window):
            return cfg
    return None


def print_by_filter(configs: list[ConfigStats]) -> None:
    """Print the per-filter-type aggregation."""
    print("\naggregate divergent fraction by filter type (G ~ 1 vs G ~ 0 groups):")
    header = (
        f"{'filter':<9} {'N_grid':>7} {'N_chaotic':>9} {'N_non_chaotic':>13} "
        f"{'N_divergent':>11} {'div_frac%':>9} {'rho_cond%':>8} {'rho_abs%':>8}"
    )
    print(header)
    print("-" * len(header))
    for filter_type in ("lowpass", "highpass", "bandpass", "bandstop"):
        subset = [cfg for cfg in configs if cfg["filter_type"] == filter_type]
        n_grid = sum(cfg["N_grid"] for cfg in subset)
        n_chaotic = sum(cfg["N_chaotic"] for cfg in subset)
        n_non_chaotic = sum(cfg["N_non_chaotic"] for cfg in subset)
        n_divergent = sum(cfg["N_divergent"] for cfg in subset)
        n_bounded = n_grid - n_divergent
        div_frac = 100.0 * n_divergent / n_grid if n_grid else float("nan")
        rho_cond = 100.0 * n_chaotic / n_bounded if n_bounded else float("nan")
        rho_abs = 100.0 * n_chaotic / n_grid if n_grid else float("nan")
        print(
            f"{filter_type:<9} {n_grid:>7} {n_chaotic:>9} {n_non_chaotic:>13} "
            f"{n_divergent:>11} {div_frac:>9.2f} {rho_cond:>8.2f} {rho_abs:>8.2f}"
        )


def print_iters_distribution(configs: list[ConfigStats]) -> None:
    """Print the distribution of iterations used."""
    print("\nn_iters_used distribution per configuration (sorted by fraction at the n_map cap):")
    header = (
        f"{'filter':<9} {'window':<15} {'beta':>5} {'min':>6} {'q1':>6} {'med':>6} "
        f"{'q3':>6} {'max':>6} {'at_cap%':>8}"
    )
    print(header)
    print("-" * len(header))
    for cfg in sorted(configs, key=lambda item: -item["niters_at_cap_frac"]):
        beta = "-" if cfg["kaiser_beta"] is None else f"{float(cfg['kaiser_beta']):.1f}"
        print(
            f"{cfg['filter_type']:<9} {cfg['window']:<15} {beta:>5} {cfg['niters_min']:>6.0f} "
            f"{cfg['niters_q1']:>6.0f} {cfg['niters_median']:>6.0f} {cfg['niters_q3']:>6.0f} "
            f"{cfg['niters_max']:>6.0f} {100.0 * cfg['niters_at_cap_frac']:>8.2f}"
        )


ATTENUATION_DB = WINDOW_SIDELOBE_DB


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def _exact_spearman_p(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Exact two-sided Spearman p by enumerating every pairing (n! permutations)."""
    from itertools import permutations

    observed = abs(_spearman_rho(x, y))
    total = 0
    extreme = 0
    for order in permutations(range(len(y))):
        total += 1
        if abs(_spearman_rho(x, np.asarray(y)[list(order)])) >= observed - 1e-12:
            extreme += 1
    return extreme / total, total


def report_attenuation_correlation(configs: list[ConfigStats]) -> None:
    """Print the attenuation/exponent correlation."""
    print(
        "\nSpearman: Table I stopband attenuation versus measured coverage, "
        "fixed windows only (Kaiser excluded)."
    )
    print(
        "  8 tests were run (4 filter types x 2 metrics); p-values are exact two-sided "
        "permutation over all pairings (minimum attainable p = 2/720 = 0.0028)."
    )
    tests = 0
    for filter_type in ("lowpass", "highpass", "bandpass", "bandstop"):
        subset = [
            cfg
            for cfg in configs
            if cfg["filter_type"] == filter_type
            and cfg["window"] != "kaiser"
            and _norm_window(cfg["window"]) in WINDOW_SIDELOBE_DB
        ]
        if not subset:
            continue
        attenuation = np.array(
            [WINDOW_SIDELOBE_DB[_norm_window(c["window"])] for c in subset], dtype=float
        )
        n_chaotic = np.array([c["N_chaotic"] for c in subset], dtype=float)
        rho_cond = np.array([c["rho_cond_pct"] for c in subset], dtype=float)
        order = np.argsort(attenuation)
        pairs = ", ".join(f"({int(attenuation[k])},{int(n_chaotic[k])})" for k in order)
        print(f"\n  {filter_type}: {len(subset)} windows")
        print(f"    raw (attenuation dB, N_chaotic): {pairs}")
        for label, values in (("N_chaotic", n_chaotic), ("rho_cond", rho_cond)):
            rho = _spearman_rho(attenuation, values)
            p_value, permutations = _exact_spearman_p(attenuation, values)
            tests += 1
            print(
                f"    {label:<10} rho={rho:+.4f} p_exact={p_value:.4f} "
                f"n={len(subset)} permutations={permutations}"
            )
    print(f"  total tests: {tests} (note the multiplicity in the caption)")


def cross_check(tex_path: Path, configs: list[ConfigStats]) -> dict[str, Any]:
    """Cross-check the tables against the checkpoints."""
    best, ranking = _article_rows(tex_path)
    issues: list[str] = []
    matched = {"tab:best": 0, "tab:ranking": 0}
    for label, rows in (("tab:best", best), ("tab:ranking", ranking)):
        for row in rows:
            cfg = _match_config(row, configs)
            if cfg is None:
                issues.append(
                    f"ERROR {label}: no checkpoint matched {row['filter']}/{row['window']}"
                )
                continue
            matched[label] += 1
            if cfg["N_chaotic"] != int(row["nc"]):
                issues.append(
                    f"ERROR {label} {row['filter']}/{row['window']}: N_chaotic "
                    f"article={int(row['nc'])} checkpoint={cfg['N_chaotic']}"
                )
            if abs(cfg["rho_cond_pct"] - row["rho_cond"]) > 0.05:
                issues.append(
                    f"ERROR {label} {row['filter']}/{row['window']}: rho_cond "
                    f"article={row['rho_cond']:.2f} checkpoint={cfg['rho_cond_pct']:.2f}"
                )
    return {
        "matched_best": matched["tab:best"],
        "total_best": len(best),
        "matched_rank": matched["tab:ranking"],
        "total_rank": len(ranking),
        "issues": issues,
    }


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc checkpoints stats``."""
    parser = subparsers.add_parser(
        "stats",
        help="Per-configuration statistics read from the .npz checkpoints.",
        description="Per-configuration statistics read from the .npz checkpoints.",
    )
    parser.add_argument(
        "--sweep-dir",
        default="data/sweeps",
        help="Root directory of the sweep checkpoints (default: data/sweeps).",
    )
    parser.add_argument(
        "--tex",
        default=None,
        help="Manuscript .tex to cross-check against (enables the tab:best cross-check).",
    )
    parser.add_argument(
        "--csv", default=None, help="Optional CSV output path (keep it out of version control)."
    )
    parser.set_defaults(_run=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``chaotic-pfc checkpoints stats``."""
    configs = load_configs(Path(args.sweep_dir))
    configs.sort(key=_sort_key)
    print_table(configs)
    if args.csv is not None:
        write_csv(configs, Path(args.csv))
        print(f"\n{len(configs)} configurations; CSV written to {args.csv}")
    else:
        print(f"\n{len(configs)} configurations")

    total_nan = sum(cfg["N_divergent"] for cfg in configs)
    total_fb = sum(cfg["n_fallback"] for cfg in configs)
    total_grid = sum(cfg["N_grid"] for cfg in configs)
    print(f"total NaN cells: {total_nan} / {total_grid} ({100.0 * total_nan / total_grid:.2f}%)")
    print(
        f"total n_fallback cells: {total_fb} / {total_grid} ({100.0 * total_fb / total_grid:.4f}%)"
    )

    print_by_filter(configs)

    print_iters_distribution(configs)
    report_attenuation_correlation(configs)

    if args.tex is not None:
        coverage = cross_check(Path(args.tex), configs)
        print("\ncross-check against Tables II and III (article vs checkpoint):")
        print(
            f"  matched {coverage['matched_best']}/{coverage['total_best']} rows from tab:best, "
            f"{coverage['matched_rank']}/{coverage['total_rank']} rows from tab:ranking"
        )
        if coverage["issues"]:
            for issue in coverage["issues"]:
                print(f"  {issue}")
            print("  cross-check FAILED")
            return 1
        print("  no divergence on N_chaotic and rho_cond for the matched rows.")
    return 0
