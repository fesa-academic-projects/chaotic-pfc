r"""Run every experiment in sequence.

Nested under ``chaotic-pfc run all``. Previously the top-level
``run_all.py`` script, which shelled out to each numbered script via
``subprocess``. The in-process version here is faster (no fork
overhead, the Numba cache is shared across experiments) and makes the
control flow much easier to follow.

Usage examples
--------------
Display every figure interactively::

    chaotic-pfc run all

Save all figures to disk (keeps display for non-sweep experiments)::

    chaotic-pfc run all --save

Headless mode (implies ``--save``)::

    chaotic-pfc run all --no-display

Skip the long Lyapunov sweep (~5 h); assumes the ``.npz`` checkpoints
are already present, so plotting still works::

    chaotic-pfc run all --no-display --skip-sweep

Run the sweep in quick mode (tiny grid, seconds) — useful for CI::

    chaotic-pfc run all --no-display --quick-sweep

Run the sweep with adaptive Lyapunov early-stop (≈3-4× speedup, mean
\\|Δλ\\| < 0.001 vs. the fixed-Nmap reference)::

    chaotic-pfc run all --no-display --adaptive

Tighten the adaptive tolerance for closer-to-reference accuracy::

    chaotic-pfc run all --no-display --adaptive --tol 1e-4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._output import progress
from chaotic_pfc.analysis.sweep import (
    FILTER_TYPES,
    WINDOW_DISPLAY_NAMES,
    WINDOWS,
    QuickSweepConfig,
    quick_sweep_params,
    run_sweep,
    save_sweep,
)
from chaotic_pfc.cli.sweep import beta_values
from chaotic_pfc.config import DEFAULT_CONFIG as cfg
from chaotic_pfc.errors import InvalidParameterError

from . import attractors, comm_fir, comm_ideal, comm_order_n, lyapunov, sensitivity
from . import sweep as sweep_mod
from ._common import add_lang_flag

# Experiments run before the sweep, in order. Each module exposes
# a run(args) function whose signature is documented in its own module.
COMM_EXPERIMENTS = (
    ("01", attractors.run),
    ("02", sensitivity.run),
    ("03", comm_ideal.run),
    ("04", comm_fir.run),
    ("05", comm_order_n.run),
    ("06", lyapunov.run),
)


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register the ``run all`` subcommand."""
    p = subparsers.add_parser(
        "all",
        help="Run every experiment in sequence (full pipeline).",
        description="Run every experiment in sequence (full pipeline).",
    )
    p.add_argument("--save", action="store_true", help="Save figures produced by each experiment.")
    p.add_argument(
        "--no-display",
        dest="no_display",
        action="store_true",
        help="Run headless (implies --save).",
    )
    p.add_argument(
        "--skip-sweep",
        action="store_true",
        help="Skip the sweep compute step; plot from existing .npz only.",
    )
    p.add_argument(
        "--quick-sweep",
        action="store_true",
        help="Run the sweep compute step in quick mode (seconds instead of hours).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="List the checkpoint paths the sweep step would write, then exit.",
    )
    # Adaptive Lyapunov early-stop. Defaults to off to preserve
    # bit-exactness with previous releases. See cli/sweep/_compute.py for the
    # full justification of the default Nmap_min / tol values.
    p.add_argument(
        "--adaptive",
        action="store_true",
        help=(
            "Enable adaptive Lyapunov early-stop in the sweep step. "
            "Typical speedup: 3-4× on the full sweep. Mean \\|Δλ\\| vs the "
            "fixed-Nmap reference is < 0.001. Mutually exclusive with "
            "--quick-sweep."
        ),
    )
    p.add_argument(
        "--Nmap-min",
        type=int,
        default=500,
        dest="Nmap_min",
        help=(
            "Minimum Lyapunov iterations before --adaptive may fire "
            "(default: 500). Ignored without --adaptive."
        ),
    )
    p.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help=("Adaptive convergence tolerance (default: 1e-3). Ignored without --adaptive."),
    )
    add_lang_flag(p)
    p.set_defaults(_run=run)


def _banner(title: str) -> None:
    """Print a section banner that matches the legacy run_all.py output."""
    print(f"\n{'=' * 60}\nRunning: {title}\n{'=' * 60}")


def _common_args(no_display: bool, save: bool) -> dict[str, bool]:
    """Build the ``--save`` / ``--no-display`` defaults shared by every step."""
    if no_display:
        return {"no_display": True, "save": True}
    return {"no_display": False, "save": bool(save)}


def _sweep_output_paths() -> list[Path]:
    """Return the canonical checkpoint paths written by ``run all``."""
    betas = beta_values(0.5, 20.0, 0.5)
    paths: list[Path] = []
    for window in WINDOWS:
        if window == "kaiser":
            paths.extend(
                Path("data/sweeps/kaiser")
                / filter_type
                / f"beta_{beta:.2f}"
                / "variables_lyapunov.npz"
                for filter_type in FILTER_TYPES
                for beta in betas
            )
        else:
            paths.extend(
                Path("data/sweeps")
                / f"{WINDOW_DISPLAY_NAMES[window]} ({filter_type})"
                / "variables_lyapunov.npz"
                for filter_type in FILTER_TYPES
            )
    return paths


def _run_all_sweeps(
    shared: dict[str, Any],
    quick: bool,
    adaptive: bool,
    Nmap_min: int,
    tol: float,
    progress_args: Any = None,
) -> None:
    """Run every (window, filter) combination.

    Non-Kaiser windows produce one ``.npz`` per filter type (24 total).
    Kaiser expands into a β-sweep (β ∈ [0.5, 20] step 0.5) per filter type
    (160 total), for 184 checkpoints overall.

    When ``adaptive`` is True, every sweep enables the Lyapunov
    early-stop with the supplied ``Nmap_min`` and ``tol`` parameters.
    """
    if quick:
        num_taps_grid_lp, num_taps_grid_hp, cutoff_grid, params = quick_sweep_params()
    else:
        num_taps_grid_lp = None  # → run_sweep default (np.arange(2, 42))
        num_taps_grid_hp = None  # → run_sweep default (np.arange(3, 43, 2))
        cutoff_grid = None
        params = QuickSweepConfig(Nitera=500, Nmap=3000, n_initial=25, bandwidth=0.05)

    # Adaptive parameters propagated only when the user opted in.
    adaptive_kwargs: dict[str, Any] = {"adaptive": adaptive}
    if adaptive:
        adaptive_kwargs["Nmap_min"] = Nmap_min
        adaptive_kwargs["tol"] = tol
        print(f"[07] adaptive enabled: Nmap_min={Nmap_min}, tol={tol}")

    warmup_needed = True
    total_start = time.perf_counter()

    # Build the full sweep list: (window, filter_type, beta_or_None)
    betas = beta_values(0.5, 20.0, 0.5)
    kaiser_dir = Path("data/sweeps/kaiser")
    sweeps: list[tuple[str, str, float | None]] = []
    for window in WINDOWS:
        if window == "kaiser":
            sweeps.extend((window, ft, b) for ft in FILTER_TYPES for b in betas)
        else:
            sweeps.extend((window, ft, None) for ft in FILTER_TYPES)

    total = len(sweeps)
    for idx, (window, filter_type, beta) in enumerate(sweeps, start=1):
        progress(idx, len(sweeps), f"{window} {filter_type}", progress_args)
        label = (
            f"Kaiser β={beta:.1f} / {filter_type}"
            if beta is not None
            else f"{window} / {filter_type}"
        )
        print(f"\n[07] {idx}/{total}  {label}")
        t0 = time.perf_counter()
        result = run_sweep(
            window=window,
            filter_type=filter_type,
            num_taps_grid=num_taps_grid_hp
            if filter_type in ("highpass", "bandstop")
            else num_taps_grid_lp,
            cutoff_grid=cutoff_grid,
            warmup=warmup_needed,
            kaiser_beta=beta if beta is not None else 5.0,
            **params,
            **adaptive_kwargs,
        )
        elapsed = time.perf_counter() - t0
        warmup_needed = False

        if beta is not None:
            out_path = kaiser_dir / filter_type / f"beta_{beta:.2f}" / "variables_lyapunov.npz"
        else:
            out_path = Path("data/sweeps") / result.display_name / "variables_lyapunov.npz"

        valid = int(np.count_nonzero(~np.isnan(result.h)))
        n_total = result.h.size
        print(f"     Elapsed: {elapsed:6.1f} s ({elapsed / 60:.1f} min)")
        print(f"     Valid points: {valid}/{n_total} ({100 * valid / n_total:.1f} %)")
        print(f"     Throughput:   {n_total / elapsed:.1f} pts/s")
        if adaptive and result.n_iters_used is not None:
            ni = result.n_iters_used[~np.isnan(result.n_iters_used)]
            if ni.size:
                print(
                    f"     Iters used:   mean={ni.mean():.0f} / "
                    f"max={int(ni.max())} (budget {result.metadata['Nmap']})"
                )
        save_sweep(result, out_path)
        print(f"     Saved -> {out_path}")

    total_elapsed = time.perf_counter() - total_start
    print(f"\n[07] done — {total} sweep(s) in {total_elapsed:.0f} s ({total_elapsed / 60:.0f} min)")


def run(args: argparse.Namespace) -> int:
    """Execute ``run all``."""
    if args.skip_sweep and args.quick_sweep:
        print("run all: --skip-sweep and --quick-sweep are mutually exclusive")
        return 2

    # --adaptive applies inside the Lyapunov loop, so it makes no sense
    # without an actual sweep run; reject early with a clear message
    # rather than silently ignoring the flag.
    adaptive = bool(getattr(args, "adaptive", False))
    if adaptive and args.skip_sweep:
        print("run all: --adaptive has no effect with --skip-sweep")
        return 2
    if adaptive and args.quick_sweep:
        print(
            "run all: --adaptive and --quick-sweep are redundant "
            "(quick mode already uses Nmap=200; adaptive early-stop has "
            "no meaningful budget left to save). Pass at most one."
        )
        return 2

    if getattr(args, "dry_run", False):
        paths = _sweep_output_paths()
        print(f"would write {len(paths)} checkpoint(s)")
        for path in paths:
            print(path)
        return 0

    shared = _common_args(args.no_display, args.save)

    # ── 1) Communication + Lyapunov (01–06) ───────────────────────────────
    for tag, experiment_run in COMM_EXPERIMENTS:
        _banner(tag)
        # Each experiment gets a namespace with every flag it might look up.
        # Extra fields (e.g. "taps") are harmless because argparse resolved
        # them to defaults earlier when the individual subcommand was built.
        step_args = _build_step_args(shared)
        step_args.lang = getattr(args, "lang", "pt")
        # Attractors need the full 50k steps for dense phase portraits
        if tag == "01":
            step_args.steps = 50_000
        # Sensitivity keeps fewer steps to avoid unreadable point overlay
        if tag == "02":
            step_args.steps = 50
        experiment_run(step_args)

    # ── 2) Sweep compute (07) ─────────────────────────────────────────────
    if args.skip_sweep:
        _banner("07  (skipped)")
    else:
        _banner("07")
        _run_all_sweeps(
            shared=shared,
            quick=bool(args.quick_sweep),
            adaptive=adaptive,
            Nmap_min=args.Nmap_min,
            tol=args.tol,
            progress_args=args,
        )

    # ── 3) Sweep plot (08) ────────────────────────────────────────────────
    _banner("08")
    sweep_mod.run_plot(
        argparse.Namespace(
            no_display=shared["no_display"],
            all=True,
            data_dir="data/sweeps",
            figures_dir="figures/sweeps",
            fmt=["svg"],
            lang=getattr(args, "lang", "pt"),
            no_parallel=False,
        )
    )

    # ── 4) Plot 3-D (09) ──────────────────────────────────────────────────
    if args.skip_sweep or args.quick_sweep:
        _banner("09  (skipped — use normal run for 3-D plot)")
    else:
        _banner("09")
        sweep_mod.run_plot_3d(
            argparse.Namespace(
                all=True,
                data_dir="data/sweeps/kaiser",
                figures_dir="figures/sweeps",
            )
        )

    # ── 5) Chaotic union figures (10) ─────────────────────────────────────
    _banner("10")
    from chaotic_pfc.analysis.sweep_plotting import plot_chaotic_all

    chaotic_paths = plot_chaotic_all(
        "data/sweeps",
        out_dir="figures/sweeps",
        close_figures=True,
        lang=getattr(args, "lang", "pt"),
    )
    for p in chaotic_paths:
        print(f"    Saved -> {p}")

    # ── 6) Export analysis tables (11) ──────────────────────────────────────
    _banner("11")
    from chaotic_pfc.analysis.latex_export import (
        export_consolidated_extended_table,
        export_consolidated_full_ranking,
        export_consolidated_top_k_table,
        export_extended_top_k_table,
        export_full_ranking_table,
        export_kaiser_beta_optimal_table,
        export_sweet_spots_table,
        export_top_k_table,
    )
    from chaotic_pfc.analysis.stats import (
        consolidate_kaiser,
        kaiser_beta_global,
        kaiser_beta_optimal,
        load_all_sweeps,
        rank_configurations,
        sweet_spot_per_filter,
        top_k_per_filter,
    )

    sweeps = load_all_sweeps("data/sweeps")
    try:
        beta_global: float | None = kaiser_beta_global(sweeps)["beta"]
    except InvalidParameterError:
        beta_global = None
    top_k = top_k_per_filter(sweeps)
    ranking = rank_configurations(sweeps)
    sweet = sweet_spot_per_filter(sweeps)
    consolidated = consolidate_kaiser(sweeps, kaiser_beta=beta_global)
    cons_top_k = top_k_per_filter(consolidated)
    cons_ranking = rank_configurations(consolidated)
    beta_opt = kaiser_beta_optimal(sweeps)

    out = Path("data/analysis_output/tables") / getattr(args, "lang", "pt")
    out.mkdir(parents=True, exist_ok=True)
    lang_i18n = getattr(args, "lang", "pt")

    tables = [
        export_top_k_table(top_k, out / "tab_top_k.tex", lang=lang_i18n),
        export_extended_top_k_table(top_k, out / "tab_top_k_extended.tex", lang=lang_i18n),
        export_full_ranking_table(ranking, out / "tab_full_ranking.tex", lang=lang_i18n),
        export_sweet_spots_table(sweet, out / "tab_sweet_spots.tex", lang=lang_i18n),
        export_consolidated_top_k_table(
            cons_top_k, out / "tab_consolidated_top_k.tex", lang=lang_i18n
        ),
        export_consolidated_extended_table(
            cons_top_k, out / "tab_consolidated_extended.tex", lang=lang_i18n
        ),
        export_consolidated_full_ranking(
            cons_ranking, out / "tab_consolidated_full_ranking.tex", lang=lang_i18n
        ),
        export_kaiser_beta_optimal_table(
            beta_opt, out / "tab_kaiser_beta_optimal.tex", lang=lang_i18n
        ),
    ]
    for t in tables:
        print(f"    Saved -> {t}")

    print("\nAll experiments completed successfully.")
    return 0


def _build_step_args(shared: dict[str, Any]) -> argparse.Namespace:
    """Build an argparse.Namespace for each experiment step."""
    ns = cfg.to_namespace()
    for k, v in shared.items():
        setattr(ns, k, v)
    return ns
