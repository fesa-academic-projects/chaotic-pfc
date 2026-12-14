from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def _add_plot_3d_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``run sweep plot-3d``."""
    p = subparsers.add_parser(
        "plot-3d",
        help="Render an interactive 3-D surface stack of Kaiser β-sweeps.",
        description=(
            "Aggregate all per-β .npz files under --sweep-dir into a single "
            "3-D volume λ_max(N_z, ω_c, β) and save an interactive HTML figure."
        ),
    )
    p.add_argument(
        "--sweep-dir",
        default="data/sweeps/kaiser",
        help="Root directory with per-β .npz files (default: data/sweeps/kaiser).",
    )
    p.add_argument(
        "--figures-dir",
        default="figures/sweeps",
        help="Root directory for the output HTML (default: figures/sweeps).",
    )
    p.add_argument(
        "--filter-type",
        default="lowpass",
        dest="filter_type",
        help="Filter type subdirectory under --sweep-dir (default: lowpass).",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Generate 3-D plots for every filter type found under --sweep-dir.",
    )
    p.set_defaults(_run=run_plot_3d)


def run_plot_3d(args: argparse.Namespace) -> int:
    """Execute ``run sweep plot-3d``."""
    from chaotic_pfc.plotting.volume3d import (
        aggregate_beta_sweeps,
        plot_3d_beta_volume,
    )

    base_dir = Path(args.sweep_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.all:
        filter_types = [d.name for d in sorted(base_dir.iterdir()) if d.is_dir()]
        if not filter_types:
            print(f"[plot-3d] No filter type directories found under {base_dir}")
            return 1
    else:
        filter_types = [args.filter_type]

    for ft in filter_types:
        sweep_dir = base_dir / ft
        if not sweep_dir.is_dir():
            print(f"[plot-3d] Skipping {ft}: directory not found")
            continue

        out_html = figures_dir / f"beta_sweep_3d_{ft}.html"
        print(f"[plot-3d] Aggregating {ft} sweeps from {sweep_dir}")
        lambda_volume, betas, num_taps_grid, cutoff_grid = aggregate_beta_sweeps(sweep_dir)
        print(f"[plot-3d] Loaded {len(betas)} β values: {betas[0]:.1f}..{betas[-1]:.1f}")
        print(f"[plot-3d] Volume shape: {lambda_volume.shape}")

        plot_3d_beta_volume(lambda_volume, betas, num_taps_grid, cutoff_grid, save_path=out_html)
        print(f"[plot-3d] Saved → {out_html}")

    print("[plot-3d] done")
    return 0
