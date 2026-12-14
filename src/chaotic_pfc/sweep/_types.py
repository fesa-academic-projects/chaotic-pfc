"""Sweep data types, constants, and catalogue of supported configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

# ───────────────────────────────────────────────────────────────────────────
# Catalogue of supported FIR windows and filter types
# ───────────────────────────────────────────────────────────────────────────

#: Supported FIR window keys (lower-case).
WINDOWS: tuple[str, ...] = (
    "hamming",
    "hann",
    "blackman",
    "kaiser",
    "blackmanharris",
    "boxcar",
    "bartlett",
)

#: Supported filter (pass-zero) configurations.
FILTER_TYPES: tuple[str, ...] = ("lowpass", "highpass", "bandpass", "bandstop")

#: Human-readable display names for each :data:`WINDOWS` key.
WINDOW_DISPLAY_NAMES: dict[str, str] = {
    "hamming": "Hamming",
    "hann": "Hann",
    "blackman": "Blackman",
    "kaiser": "Kaiser",
    "blackmanharris": "Blackman-Harris",
    "boxcar": "Rectangular",
    "bartlett": "Bartlett",
}

#: Highest sidelobe level (in dB, Harris 1978) for each fixed FIR window.
#: Includes ``"rectangular"`` as an alias of ``"boxcar"``.
WINDOW_SIDELOBE_DB: dict[str, int] = {
    "boxcar": 13,
    "rectangular": 13,
    "bartlett": 27,
    "hann": 32,
    "hamming": 43,
    "blackman": 58,
    "blackmanharris": 92,
}

# Kaiser window needs a beta parameter (attenuation trade-off).
# beta = 5.0 gives ~50 dB stop-band attenuation, a common default.
_KAISER_BETA: float = 5.0

# Adaptive Lyapunov: how often to evaluate the convergence criterion.
# Each "checkpoint" computes lambda_max from the running lyap_sum, compares it
# to the previous checkpoint, and stops if the difference is below ``tol``
# for ``_ADAPTIVE_STREAK`` consecutive checkpoints. 100 is a sweet spot:
# small enough that early-stop fires close to the true convergence point,
# large enough that the eval overhead is negligible (~Ns ops per check vs
# Ns^3 in the inner MGS loop).
_ADAPTIVE_CHECKPOINT_EVERY: int = 100
_ADAPTIVE_STREAK: int = 2

# Benettin block reorthonormalisation period. MGS runs once every K map
# iterations instead of every iteration. Must divide
# _ADAPTIVE_CHECKPOINT_EVERY so that convergence checkpoints land on
# orthonormalisation ticks (lyap_sum/n_done is only meaningful there).
# Safety: inter-vector collapse grows ~e^((l1-l2)*K); with gap ~2 and
# K=10 this is ~5e8, well within float64. Norm growth per block
# ~e^(l1*K) ~= 55, no overflow risk.
_BENETTIN_K: int = 10
if _ADAPTIVE_CHECKPOINT_EVERY % _BENETTIN_K:
    raise ValueError(
        f"_BENETTIN_K={_BENETTIN_K} must divide "
        f"_ADAPTIVE_CHECKPOINT_EVERY={_ADAPTIVE_CHECKPOINT_EVERY}"
    )

# Chaos boundary. A bounded orbit is classified as chaotic when the largest
# Lyapunov exponent exceeds this value, and as non-chaotic otherwise. The same
# constant centres the hybrid fallback band below, so the estimator guards the
# classification boundary rather than an arbitrary zero.
LAMBDA_CHAOS_THRESHOLD: float = 5e-3

# Half-width of the hybrid fallback band. Cells whose single-vector mean
# satisfies |lambda - LAMBDA_CHAOS_THRESHOLD| < _VONLY_MARGIN are recomputed
# with the full-spectrum kernel (fallback_mode 1 or 2). The margin is a
# heuristic guard against the finite-horizon difference between the two
# estimators (see _lyap_online_core_v). It is not a bound: it does not
# guarantee that the sign of the mean difference is preserved.
_VONLY_MARGIN: float = 5e-3


@dataclass
class SweepResult:
    """Result of a single (window, filter) sweep.

    Parameters
    ----------
    lambda_max : ndarray, shape (Ncoef, Ncut)
        Mean of lambda_max across ``n_initial`` random ICs, per grid point.
        NaN where the trajectory diverged for all ICs.
    lambda_std : ndarray, shape (Ncoef, Ncut)
        Standard deviation of lambda_max samples at each grid point.
    num_taps_grid : ndarray, shape (Ncoef,)
        Number of FIR coefficients (taps) N_s actually swept.
    cutoff_grid : ndarray, shape (Ncut,)
        Normalised cutoff frequencies omega_c in (0, 1) swept.
    window : str
        FIR window used (lower-case, e.g. ``"hamming"``).
    filter_type : {"lowpass", "highpass", "bandpass", "bandstop"}
        Filter pass-zero configuration.
    n_iters_used : ndarray, shape (Ncoef, Ncut), optional
        Average number of Lyapunov iterations actually used per grid
        point (across non-divergent ICs). In non-adaptive sweeps every
        finite cell equals ``n_map``; in adaptive sweeps it ranges from
        ``n_map_min`` to ``n_map``, providing a "difficulty map" of the
        parameter space. ``None`` when loaded from a legacy ``.npz``
        without this field.
    v_mean : ndarray, shape (Ncoef, Ncut), optional
        Single-vector ensemble mean before the hybrid fallback. Used to
        reconstruct which cells triggered the fallback without re-running the
        sweep. ``None`` when not recorded.
    ic_lambda : ndarray, shape (Ncoef, Ncut, Nic), optional
        Largest Lyapunov exponent of each initial condition after the per-IC
        fallback. ``NaN`` marks a divergent condition. Only populated by
        ``run_sweep(per_ic=True)``.
    ic_class : ndarray, shape (Ncoef, Ncut, Nic), optional
        Class of each initial condition: ``0`` non-chaotic, ``1`` chaotic,
        ``2`` divergent. Only populated by ``run_sweep(per_ic=True)``.
    ic_fallback : ndarray, shape (Ncoef, Ncut, Nic), optional
        ``1`` where the condition was recomputed with the full-spectrum
        fallback, ``0`` otherwise. Only populated by ``run_sweep(per_ic=True)``.
    metadata : dict[str, Any]
        Free-form metadata (simulation parameters, timing, etc.).
    """

    lambda_max: NDArray[np.float64]
    lambda_std: NDArray[np.float64]
    num_taps_grid: NDArray[np.int64]
    cutoff_grid: NDArray[np.float64]
    window: str
    filter_type: str
    n_iters_used: NDArray[np.float64] | None = None
    v_mean: NDArray[np.float64] | None = None
    ic_lambda: NDArray[np.float64] | None = None
    ic_class: NDArray[np.int8] | None = None
    ic_fallback: NDArray[np.int8] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        """Human-readable name used for output directories."""
        pretty = WINDOW_DISPLAY_NAMES.get(self.window, self.window.capitalize())
        return f"{pretty} ({self.filter_type})"
