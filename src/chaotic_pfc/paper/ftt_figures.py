"""Generate the FTT figures that do not depend on the journal template.

The three figures read the seed labels produced by
:mod:`chaotic_pfc.paper.numbers` and the versioned sweeps under
``data/sweeps``.  They are written to ``articles/ftt/Figures`` as PDF and
SVG, using the viridis palette that the FTT shares with the JCIS.

Run with::

    PYTHONPATH=src python -m chaotic_pfc.paper.ftt_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import firwin, freqz

from chaotic_pfc._output import info
from chaotic_pfc.dynamics.maps import henon_generalised
from chaotic_pfc.paper.numbers import (
    FILTER_KAISER_BETAS,
    GLOBAL_KAISER_BETAS,
    counts,
    section_kaiser,
    seed_runs,
    seed_statistics,
)
from chaotic_pfc.plotting.figures import setup_rc
from chaotic_pfc.plotting.sweep import (
    make_classification_legend,
    plot_chaotic_density_norm,
    plot_classification_interleaved,
)
from chaotic_pfc.stats import load_all_sweeps
from chaotic_pfc.sweep import load_sweep

FTT_DIR = Path("articles/ftt/Figures")
FTT_WIDTH = 7.0
SVG_SALT = "chaotic-pfc-ftt"

FILTERS = ("lowpass", "highpass", "bandpass", "bandstop")
FILTER_LABELS = {
    "lowpass": "Passa-baixas",
    "highpass": "Passa-altas",
    "bandpass": "Passa-faixa",
    "bandstop": "Rejeita-faixa",
}
# Four samples of viridis, kept distinct in print and in grayscale.
FILTER_COLORS = {
    "lowpass": "#440154",
    "highpass": "#3b528b",
    "bandpass": "#21918c",
    "bandstop": "#5ec962",
}
REFERENCE_COLOR = "#3b528b"
SEED_COLOR = "#440154"
RECTANGULAR_COLOR = "#555555"


def _style() -> None:
    """Set the FTT figure typography at the printed text width."""
    setup_rc()
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.3,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: Any, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "svg"):
        if fmt == "svg":
            plt.rcParams["svg.hashsalt"] = SVG_SALT
            metadata = {"Date": None, "Creator": None}
        else:
            metadata = {"Creator": None, "CreationDate": None, "ModDate": None}
        fig.savefig(
            out_dir / f"{stem}.{fmt}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.02,
            metadata=metadata,
        )
    plt.close(fig)


def fig_henon_signals(out_dir: Path) -> None:
    """Hénon signals for the two map parameters, in viridis colours."""
    _style()
    fig, axes = plt.subplots(2, 1, figsize=(FTT_WIDTH, 3.1), sharex=True)
    n_steps = 99
    for ax, alpha, panel in ((axes[0], 1.4, "(a)"), (axes[1], 0.9, "(b)")):
        xa, _ = henon_generalised(n_steps, x0=0.0, y0=0.0, alpha=alpha, beta=0.3)
        xb, _ = henon_generalised(n_steps, x0=0.0, y0=0.001, alpha=alpha, beta=0.3)
        n = np.arange(len(xa))
        ax.plot(n, xa, color=FILTER_COLORS["lowpass"], lw=0.9, label="$x_1(0)=x_2(0)=0$")
        ax.plot(
            n,
            xb,
            color=FILTER_COLORS["bandstop"],
            lw=0.9,
            ls="--",
            label="$x_1(0)=0$, $x_2(0)=0{,}001$",
        )
        ax.set_ylabel("$x_1(n)$")
        ax.text(
            0.02, 0.92, f"{panel} $\\alpha={alpha:.1f}$".replace(".", ","), transform=ax.transAxes
        )
        ax.grid(True)
    axes[-1].set_xlabel("$n$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, out_dir, "fig_henon_signals")


def _fir_response(numtaps: int, window: Any) -> tuple[np.ndarray, np.ndarray]:
    coeffs = firwin(numtaps=numtaps, cutoff=0.4, window=window, pass_zero=True, fs=2.0)
    frequency, response = freqz(coeffs, worN=2048, fs=2.0)
    return frequency, 20.0 * np.log10(np.maximum(np.abs(response), 1e-12))


def fig_fir_responses(out_dir: Path) -> None:
    """Frequency responses of the windows used in the FTT."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(FTT_WIDTH, 3.0), sharey=True)
    panels: Any = (
        (
            "(a) janelas, $N_z=20$",
            [("rectangular", 21), ("hamming", 21), ("blackmanharris", 21), (("kaiser", 17.0), 21)],
            ("Retangular", "Hamming", "Blackman-Harris", r"Kaiser, $\beta_K=17$"),
        ),
        (
            "(b) Hamming, ordens",
            [("hamming", 5), ("hamming", 9), ("hamming", 21), ("hamming", 41)],
            (r"$N_z=4$", r"$N_z=8$", r"$N_z=20$", r"$N_z=40$"),
        ),
    )
    styles = ("-", "--", "-.", ":")
    colors = (
        FILTER_COLORS["lowpass"],
        FILTER_COLORS["highpass"],
        FILTER_COLORS["bandpass"],
        FILTER_COLORS["bandstop"],
    )
    for ax, (title, curves, labels) in zip(axes, panels, strict=True):
        for index, ((window, taps), name) in enumerate(zip(curves, labels, strict=True)):
            frequency, magnitude = _fir_response(taps, window)
            ax.plot(
                frequency,
                magnitude,
                color=colors[index],
                ls=styles[index],
                lw=1.0,
                label=name,
            )
        ax.axvline(0.4, color="#777777", lw=0.6, ls=":")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-160.0, 5.0)
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel(r"$\omega/\pi$")
        ax.grid(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    axes[0].set_ylabel(r"$|H(e^{j\omega})|$ (dB)")
    fig.tight_layout()
    _save(fig, out_dir, "fig_fir_respostas")


def fig_classification_maps(sweep_dir: Path, out_dir: Path) -> None:
    """Classification maps of the per-filter best Kaiser and the rectangular bandstop."""
    _style()
    maps = (
        ("kaiser/lowpass/beta_17.00", "kaiser_b17p0_lowpass_classification_interleaved"),
        ("kaiser/highpass/beta_15.50", "kaiser_b15p5_highpass_classification_interleaved"),
        ("kaiser/bandpass/beta_15.50", "kaiser_b15p5_bandpass_classification_interleaved"),
        ("Rectangular (bandstop)", "rectangular_bandstop_classification_interleaved"),
    )
    for name, stem in maps:
        sweep = load_sweep(sweep_dir / name / "variables_lyapunov.npz")
        fig = plot_classification_interleaved(
            sweep,
            lang="pt",
            figsize=(3.45, 2.25),
            label_fontsize=9.0,
            tick_fontsize=8.0,
            legend=False,
            ytick_step=0.2,
            xtick_step=10,
        )
        _save(fig, out_dir, stem)
    legend = make_classification_legend(lang="pt", figsize=(FTT_WIDTH, 0.55), fontsize=8.5, ncol=3)
    _save(legend, out_dir, "legenda_classificacao")


def fig_density(sweep_dir: Path, out_dir: Path) -> None:
    """Aggregate chaotic density in viridis."""
    _style()
    fig = plot_chaotic_density_norm(
        sweep_dir,
        lang="pt",
        figsize=(4.9, 2.8),
        label_fontsize=9.0,
        tick_fontsize=8.0,
        cbar_fontsize=8.0,
        show_title=False,
        ytick_step=0.2,
        xtick_step=10,
        strict=True,
    )
    _save(fig, out_dir, "fig_chaotic_density_norm")


def _labels(sweep_dir: Path) -> dict[str, str]:
    """Return the reference and seed labels needed by the figures."""
    sweeps = load_all_sweeps(sweep_dir)
    recs = list(sweeps.values())
    labels: dict[str, str] = {}
    section_kaiser(recs, labels)
    seeds = seed_runs(sweep_dir, recs)
    labels.update(seed_statistics(seeds))
    return labels


def _kaiser_curves(
    sweeps: dict[tuple[str, str], Any], filter_type: str
) -> list[tuple[float, float, int]]:
    rows: list[tuple[float, float, int]] = []
    for (ft, _window), sweep in sweeps.items():
        if ft != filter_type or sweep.window != "kaiser":
            continue
        beta = float(sweep.metadata["kaiser_beta"])
        k = counts(sweep)
        rows.append((beta, 100.0 * k["nc"] / k["n"], k["n"]))
    rows.sort()
    return rows


def _global_curve(sweeps: dict[tuple[str, str], Any]) -> list[tuple[float, float]]:
    by_beta: dict[float, list[int]] = {}
    for sweep in sweeps.values():
        if sweep.window != "kaiser":
            continue
        beta = float(sweep.metadata["kaiser_beta"])
        k = counts(sweep)
        values = by_beta.setdefault(beta, [0, 0])
        values[0] += k["nc"]
        values[1] += k["n"]
    return sorted((beta, 100.0 * nc / n) for beta, (nc, n) in by_beta.items())


def fig_kaiser_curves(sweep_dir: Path, out_dir: Path, labels: dict[str, str]) -> None:
    """Fig. 3: chaotic fraction against beta_K for the four filters."""
    sweeps = load_all_sweeps(sweep_dir)
    _style()
    fig, ax = plt.subplots(figsize=(FTT_WIDTH, 3.25))
    for ft in FILTERS:
        rows = _kaiser_curves(sweeps, ft)
        betas = np.array([row[0] for row in rows])
        coverage = np.array([row[1] for row in rows])
        n_grid = rows[0][2]
        color = FILTER_COLORS[ft]
        ax.plot(betas, coverage, color=color, lw=1.0, label=FILTER_LABELS[ft])
        for beta in FILTER_KAISER_BETAS[ft]:
            mean = float(labels[f"SEED.{ft}.{beta:.1f}.mean"])
            sd = float(labels[f"SEED.{ft}.{beta:.1f}.std"])
            ax.errorbar(
                beta,
                100.0 * mean / n_grid,
                yerr=100.0 * sd / n_grid,
                fmt="o",
                ms=2.6,
                mfc="white",
                mec=color,
                ecolor=color,
                elinewidth=0.7,
                capsize=2.0,
                label="_nolegend_",
            )
    for ft in FILTERS:
        rect = sweeps[(ft, "boxcar")]
        rect_counts = counts(rect)
        rect_pct = 100.0 * rect_counts["nc"] / rect_counts["n"]
        ax.plot(
            0.0,
            rect_pct,
            marker="s",
            ms=4.0,
            mfc="none",
            mec=RECTANGULAR_COLOR,
            linestyle="none",
            label="Retangular ($\\beta_K=0$)" if ft == "lowpass" else "_nolegend_",
        )
        if ft == "bandstop" and "SEED.bandstop.rectangular.mean" in labels:
            mean = float(labels["SEED.bandstop.rectangular.mean"])
            sd = float(labels["SEED.bandstop.rectangular.std"])
            ax.errorbar(
                0.0,
                100.0 * mean / rect_counts["n"],
                yerr=100.0 * sd / rect_counts["n"],
                fmt="s",
                ms=4.0,
                mfc="none",
                mec=FILTER_COLORS[ft],
                ecolor=FILTER_COLORS[ft],
                elinewidth=0.7,
                capsize=2.0,
                label="_nolegend_",
            )
    ax.set_xlabel(r"$\beta_K$")
    ax.set_ylabel("cobertura caótica (%)")
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(0.0, 18.0)
    ax.set_xticks((0, 5, 10, 15, 20))
    ax.grid(True)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, out_dir, "fig3_kaiser_curves")


def fig_global_plateau(sweep_dir: Path, out_dir: Path, labels: dict[str, str]) -> None:
    """Fig. 5: global chaotic fraction and the seed plateau."""
    sweeps = load_all_sweeps(sweep_dir)
    curve = _global_curve(sweeps)
    betas = np.array([row[0] for row in curve])
    fraction = np.array([row[1] for row in curve])
    reference = {row[0]: row[1] for row in curve}

    _style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(FTT_WIDTH, 2.95),
        gridspec_kw={"width_ratios": (1.45, 1.0)},
    )
    for ax, xlim, ylim in (
        (axes[0], (0.5, 20.5), (0.0, 10.0)),
        (axes[1], (14.5, 17.0), (8.8, 9.15)),
    ):
        ax.plot(betas, fraction, color=REFERENCE_COLOR, lw=1.0, label="Referência")
        plateau_betas = [beta for beta in GLOBAL_KAISER_BETAS if beta in reference]
        ax.plot(
            plateau_betas,
            [reference[beta] for beta in plateau_betas],
            linestyle="none",
            marker="s",
            ms=3.6,
            mfc="white",
            mec=REFERENCE_COLOR,
            label="_nolegend_",
        )
        for beta in plateau_betas:
            mean = float(labels[f"SEED.global.{beta:.1f}.mean_pct"])
            sd = float(labels[f"SEED.global.{beta:.1f}.std_pct"])
            ax.errorbar(
                beta,
                mean,
                yerr=sd,
                fmt="o",
                ms=3.0,
                mfc=SEED_COLOR,
                mec=SEED_COLOR,
                ecolor=SEED_COLOR,
                elinewidth=0.7,
                capsize=2.0,
                label="Sementes (média $\\pm$ 1 desvio)"
                if beta == plateau_betas[0]
                else "_nolegend_",
            )
        ax.axvline(16.0, color="#999999", lw=0.6, ls="--")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True)
    axes[0].set_xlabel(r"$\beta_K$")
    axes[1].set_xlabel(r"$\beta_K$")
    axes[0].set_ylabel("fração global (%)")
    axes[1].set_ylabel("fração global (%)")
    axes[0].set_xticks((1, 5, 10, 15, 20))
    axes[1].set_xticks((14.5, 15.0, 15.5, 16.0, 16.5, 17.0))
    axes[0].text(0.97, 0.94, "(a)", transform=axes[0].transAxes, ha="right", va="top")
    axes[1].text(0.06, 0.94, "(b)", transform=axes[1].transAxes, ha="left", va="top")
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, out_dir, "fig5_global_plateau")


def fig_bandstop_b0p5(sweep_dir: Path, out_dir: Path) -> None:
    """Classification map of the Kaiser beta_K = 0.5 bandstop filter."""
    sweep = load_sweep(sweep_dir / "kaiser" / "bandstop" / "beta_0.50" / "variables_lyapunov.npz")
    _style()
    fig = plot_classification_interleaved(
        sweep,
        lang="pt",
        figsize=(3.55, 2.35),
        label_fontsize=9.0,
        tick_fontsize=8.0,
        legend_fontsize=7.5,
        legend=True,
        ytick_step=0.2,
        xtick_step=10,
    )
    _save(fig, out_dir, "kaiser_b0p5_bandstop_classification_interleaved")


def run(sweep_dir: Path, out_dir: Path) -> None:
    """Generate the three FTT figures under *out_dir*."""
    labels = _labels(sweep_dir)
    fig_henon_signals(out_dir)
    fig_fir_responses(out_dir)
    fig_classification_maps(sweep_dir, out_dir)
    fig_density(sweep_dir, out_dir)
    fig_kaiser_curves(sweep_dir, out_dir, labels)
    fig_global_plateau(sweep_dir, out_dir, labels)
    fig_bandstop_b0p5(sweep_dir, out_dir)


def main() -> int:
    """Parse the command line and generate the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("data/sweeps"))
    parser.add_argument("--output-dir", type=Path, default=FTT_DIR)
    args = parser.parse_args()
    run(args.sweep_dir, args.output_dir)
    info(f"figures written to {args.output_dir}", args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
