"""Regenerate the sweeps keeping the exponent of every initial condition.

The default checkpoints under ``data/sweeps`` store only the mean exponent of
each grid point.  This command recomputes the same configurations with
``run_sweep(per_ic=True)`` and writes the per-condition classes and the
plurality class of each point under ``--dst`` (by default
``data/sweeps_per_ic``).

The checkpoints carry ``ic_class``, ``ic_fallback``, ``class`` and ``counts``.
The float64 per-condition exponents are used for the validation and then
dropped, because they dominate the file size; the classes and counts are
enough to reproduce the aggregation.  ``SUMMARY.json`` records, per
configuration, how many points reproduce the versioned ``h`` bit for bit and
how many changed class.  ``SHA256SUMS`` and ``ENVIRONMENT.json`` follow the
same pattern as ``data/sweeps``.

The stored per-condition and plurality class codes use their own scheme:
``0`` non-chaotic, ``1`` chaotic, ``2`` divergent, and ``3`` for an
indeterminate plurality tie.  This differs from ``OrbitClass`` in the
plotting layer (``-1`` non-chaotic, ``0`` chaotic, ``2`` divergent); the
data keep the per-IC scheme.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._output import info, progress
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    aggregate_ic_classes,
    load_sweep,
    run_sweep,
    save_sweep,
)
from chaotic_pfc.sweep._types import _VONLY_MARGIN

from .regenerate import PAPER_BANDWIDTH, write_environment, write_manifest

_SUMMARY_NAME = "SUMMARY.json"


def _mean_class(lambda_max: np.ndarray) -> np.ndarray:
    """Default classification from the mean exponent: 0 non-chaotic, 1 chaotic, 2 divergent.

    These codes differ from ``OrbitClass`` (``-1``/``0``/``2``); see the
    module docstring.
    """
    lambda_max = np.asarray(lambda_max, dtype=np.float64)
    return np.where(
        np.isnan(lambda_max),
        2,
        np.where(lambda_max > LAMBDA_CHAOS_THRESHOLD, 1, 0),
    ).astype(np.int8)


def _compare(old: Any, result: Any) -> dict[str, Any]:
    """Compare one per-condition result against its versioned checkpoint."""
    fallback_cells = np.any(result.ic_fallback, axis=2)
    if old.v_mean is not None:
        old_fallback = np.isfinite(old.v_mean) & (
            np.abs(old.v_mean - LAMBDA_CHAOS_THRESHOLD) < _VONLY_MARGIN
        )
    else:
        old_fallback = np.zeros_like(old.lambda_max, dtype=bool)
    comparable = np.isfinite(old.lambda_max) & ~fallback_cells & ~old_fallback
    same = np.isclose(result.lambda_max, old.lambda_max, rtol=0.0, atol=0.0, equal_nan=True)
    mismatched = comparable & ~same

    old_class = _mean_class(old.lambda_max)
    new_class, counts = aggregate_ic_classes(result.ic_class)
    changed = old_class != new_class
    indeterminate = int(np.count_nonzero(new_class == 3))

    transitions: dict[str, int] = {}
    for source, target in zip(old_class[changed], new_class[changed], strict=True):
        key = f"{int(source)}->{int(target)}"
        transitions[key] = transitions.get(key, 0) + 1

    return {
        "N_grid": int(old.lambda_max.size),
        "N_finite_h": int(np.count_nonzero(np.isfinite(old.lambda_max))),
        "N_fallback_cells": int(np.count_nonzero(fallback_cells)),
        "N_fallback_conditions": int(np.sum(result.ic_fallback)),
        "N_comparable": int(np.count_nonzero(comparable)),
        "N_bitwise_equal": int(np.count_nonzero(comparable & same)),
        "N_mismatched": int(np.count_nonzero(mismatched)),
        "N_changed_class": int(np.count_nonzero(changed)),
        "N_indeterminate": indeterminate,
        "transitions": dict(sorted(transitions.items())),
        "counts_total": counts.sum(axis=(0, 1)).astype(int).tolist(),
    }


def regenerate_per_ic(src: Path, dst: Path, args: Any = None) -> dict[str, Any]:
    """Recompute every checkpoint under ``src`` with the per-condition kernel."""
    paths = sorted(src.rglob("variables_lyapunov.npz"))
    if not paths:
        raise FileNotFoundError(f"no checkpoints under {src}")
    started = time.monotonic()
    summary: dict[str, Any] = {}
    totals = {
        "N_grid": 0,
        "N_finite_h": 0,
        "N_fallback_cells": 0,
        "N_fallback_conditions": 0,
        "N_comparable": 0,
        "N_bitwise_equal": 0,
        "N_mismatched": 0,
        "N_changed_class": 0,
        "N_indeterminate": 0,
    }
    transitions_total: dict[str, int] = {}
    counts_total = [0, 0, 0]
    for k, path in enumerate(paths, 1):
        old = load_sweep(path)
        m = old.metadata
        result = run_sweep(
            window=old.window,
            filter_type=old.filter_type,
            kaiser_beta=float(m["kaiser_beta"]),
            num_taps_grid=old.num_taps_grid,
            cutoff_grid=old.cutoff_grid,
            bandwidth=PAPER_BANDWIDTH,
            n_discard=int(m["n_discard"]),
            n_map=int(m["n_map"]),
            n_initial=int(m["n_initial"]),
            alpha=float(m["alpha"]),
            beta=float(m["beta"]),
            seed=int(m["seed"]),
            adaptive=bool(m["adaptive"]),
            n_map_min=int(m["n_map_min"]),
            tol=float(m["tol"]),
            fallback_mode=1,
            per_ic=True,
            warmup=True,
        )
        relative = path.relative_to(src).as_posix()
        record = _compare(old, result)
        summary[relative] = record
        for key in totals:
            totals[key] += int(record[key])
        for transition, count in record["transitions"].items():
            transitions_total[transition] = transitions_total.get(transition, 0) + int(count)
        counts_total = [a + b for a, b in zip(counts_total, record["counts_total"], strict=True)]

        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_sweep(result, out, store_ic_lambda=False)
        progress(k, len(paths), relative, args)

    elapsed = time.monotonic() - started
    summary["_total"] = {
        **totals,
        "transitions": dict(sorted(transitions_total.items())),
        "counts_total": counts_total,
        "wall_seconds": round(elapsed, 3),
        "checkpoints": len(paths),
    }
    dst.mkdir(parents=True, exist_ok=True)
    (dst / _SUMMARY_NAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    info(f"wrote {write_manifest(dst)}", args)
    info(
        f"wrote {write_environment(dst, checkpoints=len(paths), elapsed_seconds=elapsed, description=DESCRIPTION)}",
        args,
    )
    info(f"wrote {dst / _SUMMARY_NAME}", args)
    return summary


DESCRIPTION = (
    "Environment that regenerated the per-initial-condition sweep checkpoints "
    "in data/sweeps_per_ic/ from data/sweeps/ with run_sweep(per_ic=True). The "
    "float64 per-condition exponents are not stored; ic_class, ic_fallback, "
    "class and counts are, and SUMMARY.json records the comparison against "
    "the versioned mean-based checkpoints."
)


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc checkpoints per-ic``."""
    parser = subparsers.add_parser(
        "per-ic",
        help="Recompute the sweeps keeping every initial condition.",
        description=(
            "Recompute the versioned sweeps with per_ic=True and write the "
            "per-condition classes, the plurality class and the comparison "
            "against data/sweeps."
        ),
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/sweeps"),
        help="Directory of versioned checkpoints to read (default: data/sweeps).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("data/sweeps_per_ic"),
        help="Directory to write the per-condition checkpoints (default: data/sweeps_per_ic).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would be recomputed without writing anything.",
    )
    parser.set_defaults(_run=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``chaotic-pfc checkpoints per-ic``."""
    if args.dry_run:
        paths = sorted(args.src.rglob("variables_lyapunov.npz"))
        if not paths:
            raise FileNotFoundError(f"no checkpoints under {args.src}")
        info(f"would recompute {len(paths)} checkpoint(s) from {args.src} into {args.dst}", args)
        return 0
    regenerate_per_ic(args.src, args.dst, args=args)
    return 0
