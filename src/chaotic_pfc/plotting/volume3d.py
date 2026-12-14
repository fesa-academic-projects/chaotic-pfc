"""Plotly-based 3-D visualisation of a stack of Kaiser β-sweeps.

Aggregates a directory of per-β ``.npz`` checkpoints (produced by
``chaotic-pfc run sweep beta-sweep``) into a single 3-D volume
``λ_max(N_z, ω_c, β)`` and renders it as an interactive surface stack.

Plotly is an *optional* dependency declared under the ``viz3d`` extra:
install with ``pip install -e .[viz3d]``. Importing this module without
Plotly installed will raise an actionable :class:`ImportError`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..sweep import load_sweep


def _get_go() -> Any:
    """Lazy-import plotly; raises a helpful error if not installed."""
    try:
        import plotly.graph_objects as go

        return go
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for 3-D sweep plotting. "
            "Install the optional dependency: pip install -e '.[viz3d]'"
        ) from exc


def aggregate_beta_sweeps(
    sweep_dir: str | Path,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Load every per-β sweep under ``sweep_dir`` into a single volume.

    Parameters
    ----------
    sweep_dir
        Root directory containing one sub-directory per β, each with a
        ``variables_lyapunov.npz`` file (matches the layout produced by
        ``run sweep beta-sweep``).

    Returns
    -------
    lambda_volume : ndarray, shape (Nbeta, Ncoef, Ncut)
        λ_max indexed by (β, order, cutoff).
    betas : ndarray, shape (Nbeta,)
        β values, sorted ascending.
    num_taps_grid : ndarray
    cutoff_grid : ndarray

    Notes
    -----
    Sweeps with incompatible grids (e.g. bandstop vs lowpass, which use
    different order ranges) are grouped separately. The function returns
    the largest group and logs a warning when sweeps are skipped.
    """
    import warnings

    sweep_dir = Path(sweep_dir)
    npz_paths = sorted(sweep_dir.rglob("variables_lyapunov.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No variables_lyapunov.npz files under {sweep_dir}")

    groups: dict[str, dict[float, NDArray[Any]]] = {}
    grid_meta: dict[str, tuple[NDArray[Any], NDArray[Any]]] = {}
    ft_labels: dict[str, str] = {}

    for path in npz_paths:
        result = load_sweep(path)
        beta = float(result.metadata.get("kaiser_beta", float("nan")))
        if np.isnan(beta):
            continue

        key = f"{result.filter_type}_{len(result.num_taps_grid)}"
        if key not in groups:
            groups[key] = {}
            grid_meta[key] = (result.num_taps_grid, result.cutoff_grid)
            ft_labels[key] = result.filter_type
        groups[key][beta] = result.lambda_max

    if not groups:
        raise ValueError(f"No Kaiser sweeps with kaiser_beta in metadata under {sweep_dir}")

    # Pick the largest group (most β values)
    best_key = max(groups, key=lambda k: len(groups[k]))
    by_beta = groups[best_key]
    orders_ref, cutoffs_ref = grid_meta[best_key]

    skipped = sum(len(g) for k, g in groups.items() if k != best_key)
    if skipped:
        others = sorted({ft_labels[k] for k in groups if k != best_key})
        warnings.warn(
            f"Skipped {skipped} β-sweep(s) with incompatible grids "
            f"(filter types: {others}). "
            f"Keeping {len(by_beta)} sweeps of type '{ft_labels[best_key]}' "
            f"({len(orders_ref)} num_taps_grid × {len(cutoffs_ref)} cutoff_grid).",
            stacklevel=2,
        )

    betas = np.array(sorted(by_beta), dtype=np.float64)
    lambda_volume = np.stack([by_beta[b] for b in betas], axis=0)
    return lambda_volume, betas, orders_ref, cutoffs_ref


def plot_3d_beta_volume(
    lambda_volume: NDArray[Any],
    betas: NDArray[Any],
    num_taps_grid: NDArray[Any],
    cutoff_grid: NDArray[Any],
    save_path: str | Path | None = None,
) -> Any:  # plotly Figure (optional dep; see _get_go)
    """Render a stack of λ_max surfaces, one per β.

    Each β contributes a 2-D heat-coloured surface placed at altitude
    ``z = β`` over the (N_z, ω_c) plane. The user can rotate, zoom and
    pick the slice they want in the browser.

    Parameters
    ----------
    lambda_volume
        Output of :func:`aggregate_beta_sweeps`, shape ``(Nbeta, Ncoef, Ncut)``.
    betas, num_taps_grid, cutoff_grid
        Coordinate arrays.
    save_path
        Optional ``.html`` path. If given, the figure is also written
        to disk via ``write_html``.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    go = _get_go()
    Nz = np.asarray(num_taps_grid) - 1
    fig = go.Figure()

    # Use the same λ scale across all surfaces so colours are comparable.
    finite = lambda_volume[np.isfinite(lambda_volume)]
    cmin = float(finite.min()) if finite.size else -1.0
    cmax = float(finite.max()) if finite.size else 1.0

    for k, beta in enumerate(betas):
        # surface needs Z(y, x); we orient so x = N_z, y = ω_c.
        z_plane = np.full((len(cutoff_grid), len(Nz)), float(beta))
        surfacecolor = lambda_volume[k].T  # shape (Ncut, Ncoef)
        fig.add_trace(
            go.Surface(
                x=Nz,
                y=cutoff_grid,
                z=z_plane,
                surfacecolor=surfacecolor,
                cmin=cmin,
                cmax=cmax,
                colorscale="RdBu_r",
                showscale=(k == 0),
                colorbar=dict(title="λ_max") if k == 0 else None,
                name=f"β={beta:.2f}",
                opacity=0.85,
            )
        )

    fig.update_layout(
        title="Kaiser β: λ_max(N_z, ω_c, β)",
        scene=dict(
            xaxis_title="N_z",
            yaxis_title="ω_c / π",
            zaxis_title="β",
        ),
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
    return fig
