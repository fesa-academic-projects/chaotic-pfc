"""Compute every number of the manuscript that derives from the sweeps.

Each quantity is printed with a fixed label, so the output of two sweep
directories can be compared line by line. Fractions are computed from
integer counts and rounded with ``decimal.ROUND_HALF_UP``.

Usage::

    chaotic-pfc paper numbers --sweep-dir DIR --json OUT.json
    chaotic-pfc paper numbers --compare OLD.json NEW.json

The slow quantities (seed runs, the Ns=1 validation) are computed by
``--extras`` and stored in the same JSON, so that the comparison can read
them when they are present.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._machine import cpu_model

from ._cost import section_cost, section_gain
from ._kaiser import (
    section_attenuation,
    section_kaiser,
    section_review_metrics,
    section_robustness,
    section_threshold_sensitivity,
    section_width_spearman,
)
from ._phase_b import section_phase_b_numbers
from ._records import (
    BANDWIDTH,
    BOOT_SEED,
    CACHE,
    FILTER_KAISER_BETAS,
    FIXED,
    FIXED_CONFIGS,
    GLOBAL_KAISER_BETAS,
    GLOBAL_KAISER_CELLS,
    KAISER_CONFIGS,
    LOW_GAIN,
    N_BOOT,
    N_KAISER_BETAS,
    N_SWEEPS,
    NITERA,
    NMAP,
    ODD_SWEEPS,
    REFERENCE_SPHERE_RADIUS,
    REVIEW_N_LOWPASS,
    REVIEW_N_PER_TYPE,
    REVIEW_N_POINTS,
    REVIEW_RANGE,
    SEED_LIST,
    TOTAL_POINTS,
    TYPES,
    best_kaiser,
    candidates,
    candidates_at,
    counts,
    counts_at,
    fixed_of,
    fmt,
    is_kaiser,
    kaiser_at_beta,
    kaiser_label,
    kaiser_map,
    load_all,
    pct,
    pct_float,
    table2_row,
)
from ._sections import (
    section_concordance,
    section_density,
    section_maps,
    section_recalc,
    section_representatives,
    section_spearman,
    section_table2_table3,
    section_totals,
    spearman_exact,
)
from ._seeds import _seed_cache_identity as _seed_cache_identity
from ._seeds import seed_runs, seed_statistics
from ._sensitivity import sensitivity_report
from ._validation import validation_ns1_exact, validation_single_vector

__all__ = [
    "BANDWIDTH",
    "BOOT_SEED",
    "CACHE",
    "FILTER_KAISER_BETAS",
    "FIXED",
    "FIXED_CONFIGS",
    "GLOBAL_KAISER_BETAS",
    "GLOBAL_KAISER_CELLS",
    "KAISER_CONFIGS",
    "LOW_GAIN",
    "NITERA",
    "NMAP",
    "N_BOOT",
    "N_KAISER_BETAS",
    "N_SWEEPS",
    "ODD_SWEEPS",
    "REFERENCE_SPHERE_RADIUS",
    "REVIEW_N_LOWPASS",
    "REVIEW_N_PER_TYPE",
    "REVIEW_N_POINTS",
    "REVIEW_RANGE",
    "SEED_LIST",
    "TOTAL_POINTS",
    "add_parser",
    "best_kaiser",
    "candidates",
    "candidates_at",
    "compare",
    "compute",
    "counts",
    "counts_at",
    "fixed_of",
    "fmt",
    "is_kaiser",
    "kaiser_at_beta",
    "kaiser_label",
    "kaiser_map",
    "load_all",
    "pct",
    "pct_float",
    "run",
    "section_concordance",
    "section_kaiser",
    "section_maps",
    "section_phase_b_numbers",
    "section_review_metrics",
    "seed_runs",
    "seed_statistics",
    "sensitivity_report",
    "spearman_exact",
    "table2_row",
]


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


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc paper numbers``."""
    parser = subparsers.add_parser(
        "numbers",
        help="Recompute every manuscript number from the versioned sweeps.",
        description="Recompute every manuscript number from the versioned sweeps.",
    )
    parser.add_argument("--sweep-dir", type=Path, help="Root directory of the sweep checkpoints.")
    parser.add_argument(
        "--json", type=Path, help="Write the computed numbers as JSON to this path."
    )
    parser.add_argument(
        "--extras", action="store_true", help="Also run seeds and the Ns=1 validation."
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("OLD", "NEW"),
        help="Compare two previously written JSON files.",
    )
    parser.add_argument(
        "--sensitivity", action="store_true", help="Print the threshold sensitivity report."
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
        if not args.sweep_dir:
            raise SystemExit("--sweep-dir is required with --sensitivity")
        print(sensitivity_report(load_all(args.sweep_dir, args)))
        return 0
    if not args.sweep_dir or not args.json:
        raise SystemExit("--sweep-dir and --json are required unless --compare is given")
    # ``firwin`` emits "invalid value encountered in divide" for the Hann and
    # Bartlett lowpass/bandpass cells whose coefficients are non-finite; those
    # cells are classified as divergent on purpose (see the algorithm docs).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered in divide", category=RuntimeWarning
        )
        out = compute(args.sweep_dir, args.extras, args)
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
