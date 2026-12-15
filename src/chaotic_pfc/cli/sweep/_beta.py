from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from chaotic_pfc._output import progress

# ════════════════════════════════════════════════════════════════════════════
# run sweep beta-sweep
# ════════════════════════════════════════════════════════════════════════════


def _add_beta_sweep_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``run sweep beta-sweep``."""
    from chaotic_pfc.sweep import FILTER_TYPES

    p = subparsers.add_parser(
        "beta-sweep",
        help="Run one Kaiser sweep per β value and emit one .npz per β.",
        description=(
            "For each β in [beta_min, beta_max] step beta_step, run a full "
            "(order, cutoff) sweep with window=kaiser and save the result. "
            "Defaults: β in [0.5, 20] step 0.5 (40 values)."
        ),
    )
    p.add_argument(
        "--filter",
        choices=FILTER_TYPES,
        default="lowpass",
        dest="filter_type",
        help="Filter pass-zero configuration (default: lowpass).",
    )
    p.add_argument(
        "--beta-min",
        type=float,
        default=0.5,
        dest="beta_min",
        help="Inclusive lower bound of β range (default: 0.5).",
    )
    p.add_argument(
        "--beta-max",
        type=float,
        default=20.0,
        dest="beta_max",
        help="Inclusive upper bound of β range (default: 20.0).",
    )
    p.add_argument(
        "--beta-step",
        type=float,
        default=0.5,
        dest="beta_step",
        help="Step between consecutive β values (default: 0.5 → 40 values).",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Run tiny sweeps for smoke-testing (~seconds per β).",
    )
    p.add_argument(
        "--sweep-dir",
        default="data/sweeps/kaiser",
        help="Root directory for .npz output (default: data/sweeps/kaiser).",
    )
    p.set_defaults(_run=run_beta_sweep)


def beta_values(beta_min: float, beta_max: float, beta_step: float) -> list[float]:
    """Build the inclusive β grid, validating the range."""
    import numpy as np

    if beta_step <= 0:
        raise ValueError(f"--beta-step must be > 0, got {beta_step!r}")
    if beta_max < beta_min:
        raise ValueError(f"--beta-max ({beta_max}) must be >= --beta-min ({beta_min})")
    if beta_min < 0:
        raise ValueError(f"--beta-min must be >= 0, got {beta_min!r}")
    n = round((beta_max - beta_min) / beta_step) + 1
    grid = np.linspace(beta_min, beta_max, n)
    return [float(round(b, 6)) for b in grid]


def run_beta_sweep(args: argparse.Namespace) -> int:
    """Execute ``run sweep beta-sweep``."""
    import numpy as np

    from chaotic_pfc.sweep import (
        QuickSweepConfig,
        quick_sweep_params,
        run_sweep,
        save_sweep,
    )

    betas = beta_values(args.beta_min, args.beta_max, args.beta_step)
    sweep_dir = Path(args.sweep_dir)

    if args.quick:
        num_taps_grid_lp, num_taps_grid_hp, cutoff_grid, params = quick_sweep_params()
    else:
        num_taps_grid_lp = None
        num_taps_grid_hp = None
        cutoff_grid = None
        params = QuickSweepConfig(
            n_discard=500, n_map=3000, n_initial=25, bandwidth=getattr(args, "bandwidth", 0.05)
        )
    num_taps_grid = (
        num_taps_grid_hp if args.filter_type in ("highpass", "bandstop") else num_taps_grid_lp
    )

    total_start = time.perf_counter()
    warmup_needed = True

    print(f"[beta-sweep] {len(betas)} β value(s): {betas}")
    for idx, beta in enumerate(betas, start=1):
        progress(idx, len(betas), f"kaiser/{args.filter_type} beta_{beta:.2f}", args)
        print(f"\n[beta-sweep] {idx}/{len(betas)}  β = {beta}")
        t0 = time.perf_counter()
        result = run_sweep(
            window="kaiser",
            filter_type=args.filter_type,
            num_taps_grid=num_taps_grid,
            cutoff_grid=cutoff_grid,
            warmup=warmup_needed,
            kaiser_beta=beta,
            **params,
        )
        elapsed = time.perf_counter() - t0
        warmup_needed = False

        valid = int(np.count_nonzero(~np.isnan(result.lambda_max)))
        total = result.lambda_max.size
        print(f"     Elapsed: {elapsed:6.1f} s")
        print(f"     Valid points: {valid}/{total} ({100 * valid / total:.1f} %)")

        # One sub-directory per β so plotting / loading can iterate easily.
        out_path = sweep_dir / args.filter_type / f"beta_{beta:.2f}" / "variables_lyapunov.npz"
        save_sweep(result, out_path)
        print(f"     Saved -> {out_path}")

    total_elapsed = time.perf_counter() - total_start
    print(
        f"\n[beta-sweep] done, {len(betas)} sweep(s) in "
        f"{total_elapsed:.1f} s ({total_elapsed / 60:.1f} min)"
    )
    return 0
