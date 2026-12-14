"""Generate the JCIS figures that the repository did not produce before.

Writes ``fig_henon_signals``, the four classification maps,
``fig_kaiser_beta`` and ``fig_chaotic_density_norm`` as SVG files in
``--output-dir`` (default ``articles/jcis/Figures``). Every number is computed
from the ``chaotic_pfc`` package and the versioned sweeps in ``data/sweeps``;
the numbers quoted in the paper are printed so that they can be checked
against the text.

Output is deterministic: the SVG hash salt is fixed and the ``Date`` metadata
is omitted, so two runs produce identical files.
"""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, TypedDict

import matplotlib.pyplot as plt
import numpy as np

from chaotic_pfc._output import info
from chaotic_pfc._rounding import round_decimal
from chaotic_pfc.dynamics.maps import henon_generalised
from chaotic_pfc.plotting.figures import setup_rc
from chaotic_pfc.plotting.sweep import (
    chaotic_density_norm_table,
    plot_chaotic_density_norm,
)
from chaotic_pfc.stats import (
    consolidate_kaiser,
    kaiser_beta_global,
    load_all_sweeps,
)
from chaotic_pfc.stats._common import pct as pct
from chaotic_pfc.sweep import LAMBDA_CHAOS_THRESHOLD, load_sweep

JCIS_W = 3.50


def _fixed(value: float, places: int) -> str:
    """Format a fixed-point number with the half-up rule of ``paper.numbers``."""
    return round_decimal(float(value), places)


def _sci(value: float, decimals: int) -> str:
    """Format a number in scientific notation, rounding the mantissa half-up."""
    number = Decimal(repr(float(value)))
    if not number.is_finite() or number == 0:
        return str(number)
    quantum = Decimal(1).scaleb(number.adjusted() - decimals)
    return format(number.quantize(quantum, rounding=ROUND_HALF_UP), f".{decimals}e")


JCIS_LABEL = 9.0
JCIS_TICK = 8.0
JCIS_LEGEND = 7.5
SVG_SALT = "chaotic-pfc-jcis"
DATA_DIR = Path("data/sweeps")
FILTER_TYPES = ("lowpass", "highpass", "bandpass", "bandstop")


class _PanelOptions(TypedDict, total=False):
    figsize: tuple[float, float]
    label_fontsize: float
    tick_fontsize: float
    legend_fontsize: float
    ytick_step: float
    xtick_step: int
    legend: bool
    lang: str
    panel_label_loc: str


# Camera-ready JCIS classification panels (one IEEEtran column). This is the
# single definition of which classification figures the JCIS deliverables need;
# ``chaotic-pfc run paper-figures`` imports it from here rather than repeating
# the list and the plotting call.
JCIS_FIG: _PanelOptions = dict(
    figsize=(3.50, 2.30),
    label_fontsize=9.0,
    tick_fontsize=8.0,
    legend_fontsize=7.5,
    ytick_step=0.2,
    xtick_step=10,
    legend=True,
    lang="en",
)


def _beta_stem(beta: float) -> str:
    """Return the file-name fragment used for a Kaiser β."""
    return f"{beta:.1f}".replace(".", "p")


def jcis_figures(kaiser_beta: float) -> tuple[tuple[str, str], ...]:
    """Return the four JCIS classification panels at the chosen Kaiser β."""
    tag = f"b{_beta_stem(kaiser_beta)}"
    return (
        (
            f"kaiser/lowpass/beta_{kaiser_beta:.2f}",
            f"kaiser_{tag}_lowpass_classification_interleaved",
        ),
        (
            f"kaiser/highpass/beta_{kaiser_beta:.2f}",
            f"kaiser_{tag}_highpass_classification_interleaved",
        ),
        (
            f"kaiser/bandpass/beta_{kaiser_beta:.2f}",
            f"kaiser_{tag}_bandpass_classification_interleaved",
        ),
        ("Rectangular (bandstop)", "rectangular_bandstop_classification_interleaved"),
    )


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = SVG_SALT
    fig.savefig(
        path,
        format="svg",
        facecolor="white",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": None},
    )
    plt.close(fig)
    text = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n", encoding="utf-8")


def _first_index(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def fig_henon_signals(out_dir: Path, args: argparse.Namespace | None = None) -> None:
    """Write the Hénon signal panels."""
    n_steps = 99
    rows = {}
    for label, alpha in (("a", 1.4), ("b", 0.9)):
        x1_a, _ = henon_generalised(n_steps, x0=0.0, y0=0.0, alpha=alpha, beta=0.3)
        x1_b, _ = henon_generalised(n_steps, x0=0.0, y0=0.001, alpha=alpha, beta=0.3)
        rows[label] = (alpha, x1_a, x1_b)

    alpha_a, xa1, xa2 = rows["a"]
    delta_a = np.abs(xa1 - xa2)
    n_01 = _first_index(delta_a > 0.1)
    n_1 = _first_index(delta_a >= 1.0)
    info(f"[fig_henon_signals] (a) alpha={alpha_a}: first n with |dx1| > 0.1: {n_01}", args)
    info(f"[fig_henon_signals] (a) alpha={alpha_a}: first n with |dx1| >= 1: {n_1}", args)

    alpha_b, xb1, xb2 = rows["b"]
    info(
        f"[fig_henon_signals] (b) alpha={alpha_b}: period-2 values "
        f"x1(98)={_fixed(xb1[98], 4)}, "
        f"x1(99)={_fixed(xb1[99], 4)}; x1(96)={_fixed(xb1[96], 4)} "
        f"(same orbit: {np.isclose(xb1[96], xb1[98])})",
        args,
    )
    info(
        f"[fig_henon_signals] (b) alpha={alpha_b}: max|dx1| over n in [50, 99] = "
        f"{_sci(np.max(np.abs(xb1[50:] - xb2[50:])), 3)}",
        args,
    )

    fig, axes = plt.subplots(2, 1, figsize=(JCIS_W, 4.6), sharex=True)
    n = np.arange(n_steps + 1)
    for ax, (label, alpha, x1, x2) in zip(
        axes, (("a", alpha_a, xa1, xa2), ("b", alpha_b, xb1, xb2)), strict=True
    ):
        ax.plot(n, x1, color="tab:blue", lw=0.9, label=r"$x_1(0)=x_2(0)=0$")
        ax.plot(n, x2, color="tab:red", lw=0.9, ls="--", label=r"$x_1(0)=0,\ x_2(0)=0.001$")
        ax.set_title(
            f"({label})  " + rf"$\alpha={alpha}$, $\beta=0.3$",
            loc="left",
            fontsize=JCIS_LABEL,
            pad=2,
        )
        ax.set_ylabel(r"$x_1(n)$", fontsize=JCIS_LABEL)
        ax.tick_params(labelsize=JCIS_TICK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=JCIS_LEGEND,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    axes[1].set_xlabel("$n$", fontsize=JCIS_LABEL)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, out_dir / "fig_henon_signals.svg")


def fig_kaiser_beta(out_dir: Path, args: argparse.Namespace | None = None) -> None:
    """Write the Kaiser-β Lyapunov curve."""
    fig, ax = plt.subplots(figsize=(JCIS_W, 2.30))
    markers = {"lowpass": "o", "highpass": "o", "bandpass": "o", "bandstop": "o"}
    for ft in FILTER_TYPES:
        rows = []
        for path in sorted((DATA_DIR / "kaiser" / ft).glob("beta_*/variables_lyapunov.npz")):
            sr = load_sweep(path)
            beta = float(sr.metadata["kaiser_beta"])
            h = np.asarray(sr.lambda_max)
            nc = int(np.count_nonzero(h > LAMBDA_CHAOS_THRESHOLD))
            rows.append((beta, 100.0 * nc / h.size, pct(nc, h.size, 1)))
        rows.sort()
        betas = np.array([r[0] for r in rows])
        rho = np.array([float(r[1]) for r in rows])
        (line,) = ax.plot(betas, rho, marker=markers[ft], ms=2.0, lw=0.8, label=ft)
        rect_path = DATA_DIR / f"Rectangular ({ft})" / "variables_lyapunov.npz"
        rect = load_sweep(rect_path)
        h_rect = np.asarray(rect.lambda_max)
        nc_rect = int(np.count_nonzero(h_rect > LAMBDA_CHAOS_THRESHOLD))
        rho_rect = 100.0 * nc_rect / h_rect.size
        ax.plot(
            [0.0],
            [rho_rect],
            marker="s",
            ms=4.0,
            mfc="none",
            linestyle="none",
            color=line.get_color(),
            label=r"rectangular ($\beta_K=0$)" if ft == "lowpass" else "_nolegend_",
        )
        info(
            f"[fig_kaiser_beta] {ft}: " + " ".join(f"{b:g}:{printed}" for b, _, printed in rows),
            args,
        )
        info(f"[fig_kaiser_beta] {ft}: rectangular={pct(nc_rect, h_rect.size, 1)}%", args)
        best = int(np.argmax(rho))
        info(
            f"[fig_kaiser_beta] {ft}: max rho_abs={rows[best][2]}% at beta_K={betas[best]:g}",
            args,
        )
    ax.set_xlabel(r"$\beta_K$", fontsize=9.0)
    ax.set_ylabel(r"$\rho_c^{\mathrm{abs}}$ (\%)", fontsize=9.0)
    ax.set_xlim(-0.5, 20.5)
    ax.tick_params(labelsize=8.0)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    _save(fig, out_dir / "fig_kaiser_beta.svg")


def fig_chaotic_density_norm(out_dir: Path, args: argparse.Namespace | None = None) -> None:
    """Write the normalised chaotic-density map for the representatives."""
    sweeps = load_all_sweeps(DATA_DIR)
    kaiser_beta = kaiser_beta_global(sweeps)["beta"]
    consolidated = consolidate_kaiser(sweeps, kaiser_beta=kaiser_beta)
    Nz, cutoff_grid, percent, n_containing = chaotic_density_norm_table(
        DATA_DIR, strict=True, sweeps=consolidated.values()
    )
    for parity, mask in (("odd", Nz % 2 == 1), ("even", Nz % 2 == 0)):
        sub = np.where(mask[:, None], percent, -np.inf)
        k, j = np.unravel_index(np.argmax(sub), sub.shape)
        n = int(n_containing[k])
        count = round(float(percent[k, j]) * n / 100.0)
        info(
            f"[fig_chaotic_density_norm] max over Nz {parity}: Nz={Nz[k]}, "
            f"omega_c/pi={_fixed(cutoff_grid[j], 4)}, {pct(count, n, 1)}%, "
            f"k={count} of n={n}",
            args,
        )
    fig = plot_chaotic_density_norm(
        DATA_DIR,
        lang="en",
        figsize=(JCIS_W, 2.30),
        label_fontsize=9.0,
        tick_fontsize=8.0,
        title_fontsize=9.0,
        cbar_fontsize=7.5,
        show_title=False,
        ytick_step=0.2,
        xtick_step=10,
        strict=True,
        sweeps=consolidated.values(),
    )
    _save(fig, out_dir / "fig_chaotic_density_norm.svg")


def fig_classification(out_dir: Path, args: argparse.Namespace | None = None) -> None:
    """Write the four JCIS classification maps."""
    from chaotic_pfc.plotting.sweep import plot_classification_interleaved

    kaiser_beta = kaiser_beta_global(load_all_sweeps(DATA_DIR))["beta"]
    for k, (name, stem) in enumerate(jcis_figures(kaiser_beta)):
        sr = load_sweep(DATA_DIR / name / "variables_lyapunov.npz")
        opts: _PanelOptions = {**JCIS_FIG, "legend": k == 0}
        fig = plot_classification_interleaved(sr, **opts)
        _save(fig, out_dir / f"{stem}.svg")


GENERATORS = {
    "henon": fig_henon_signals,
    "classification": fig_classification,
    "kaiser": fig_kaiser_beta,
    "density": fig_chaotic_density_norm,
}


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc paper figures``."""
    parser = subparsers.add_parser(
        "figures",
        help="Generate the JCIS figures that other commands do not produce.",
        description="Generate the JCIS figures that other commands do not produce.",
    )
    parser.add_argument(
        "--output-dir",
        default="articles/jcis/Figures",
        type=Path,
        help="Output directory for the SVGs (default: articles/jcis/Figures).",
    )
    parser.add_argument(
        "--only",
        choices=["all", *GENERATORS],
        default="all",
        help="Generate only one figure group.",
    )
    parser.set_defaults(_run=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``chaotic-pfc paper figures``."""
    setup_rc()
    plt.rcParams["svg.hashsalt"] = SVG_SALT
    names = list(GENERATORS) if args.only == "all" else [args.only]
    for name in names:
        GENERATORS[name](args.output_dir, args)
    info(f"figures written to {args.output_dir}", args)
    return 0
