"""Lyapunov exponent computation for the Hénon and pole-filtered maps.

4-D system:
    x₁[n+1] = α − x₃[n]² + β·x₂[n]
    x₂[n+1] = x₁[n]
    x₃[n+1] = b₀·(α − x₃[n]² + β·x₂[n]) + a₁·x₃[n] + a₂·x₄[n]
    x₄[n+1] = x₃[n]

where b = [b₀, 0, 0] and a = −[1, −2r·cos(w₀), r²]  (pole-filter coeffs).

2-D system:
    x₁[n+1] = α − x₁[n]² + β·x₂[n]
    x₂[n+1] = x₁[n]

Two flavours of computation are provided:

* ``lyapunov_max`` / ``lyapunov_henon2d``: single perturbed initial
  condition, returning one estimate of the spectrum.
* ``lyapunov_max_ensemble`` / ``lyapunov_henon2d_ensemble``: full
  experimental protocol: sample N_ci initial conditions uniformly
  around the fixed point (±``perturbation``), compute the spectrum for
  each, and aggregate statistics. Results can be exported to CSV via
  :meth:`EnsembleResult.to_csv`.

Implementation note
-------------------
The 2-D and 4-D variants share the same QR/Gram-Schmidt loop; the only
differences are the iterate function, the Jacobian, and the dimension.
Both single-IC and ensemble entry points delegate to the generic
helpers ``_lyapunov_spectrum`` and ``_run_ensemble``.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from chaotic_pfc._validate import (
    DivergencePolicy,
    handle_divergence,
    require_1d_nonempty,
    require_divergence_policy,
    require_finite,
    require_in_range,
    require_positive_int,
    require_seed,
)
from chaotic_pfc.errors import InvalidParameterError


class FixedPointInfo(TypedDict):
    """Result of :func:`fixed_point_stability`: fixed point, eigenvalues, stability."""

    fixed_point: NDArray[np.float64]
    eigenvalues: NDArray[Any]  # real or complex, see np.linalg.eigvals
    stable: bool


# ── Fixed-point computation ─────────────────────────────────────────────────


def _pole_filter_coeffs(
    dc_gain: float, pole_radius: float, w0: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build the (b, a) vectors for the 4-D pole-filtered Hénon map."""
    b = dc_gain * np.array([1.0, 0.0, 0.0])
    a = -np.array([1.0, -2.0 * pole_radius * np.cos(w0), pole_radius**2])
    return b, a


def _fixed_point(
    alpha: float, beta: float, b: NDArray[np.float64], a: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute the stable fixed point of the 4-D pole-filtered Hénon map."""
    H = np.sum(a[1:])  # sum of a coeffs (excluding a[0])
    G = np.sum(b)  # sum of b coeffs

    if abs(1.0 - H) < 1e-12:
        raise InvalidParameterError(
            f"degenerate filter: 1 - sum(a[1:]) ≈ 0 (got {1.0 - H:.3e}); "
            f"pole on unit circle or near-DC integrator"
        )
    if abs(G) < 1e-12:
        raise InvalidParameterError(
            f"degenerate gain: sum(b) ≈ 0 (got {G:.3e}); the filter output is identically zero"
        )

    ratio = G / (1.0 - H)
    # Pure-NumPy form kept on purpose (not ``_formulas.fixed_point_positive``):
    # the Numba-compiled version differs by ~1 ULP, which the chaotic map
    # amplifies and would move the published single-seed validation value.  It
    # is the reference for the validation wrappers, pinned by
    # ``tests/test_lyapunov_regression.py``; the sweeps use the compiled form.
    denom = ratio**2

    disc = (1.0 - beta) ** 2 + 4.0 * alpha * denom
    if not np.isfinite(disc) or disc < 0.0:
        raise InvalidParameterError(
            f"no real fixed point: discriminant={disc} for alpha={alpha}, beta={beta}"
        )
    denom_xf = (1.0 - beta) + np.sqrt(disc)
    if abs(denom_xf) < 1e-300:
        raise InvalidParameterError(
            f"degenerate fixed point denominator for alpha={alpha}, beta={beta}"
        )
    xf = 2.0 * alpha / denom_xf

    vf = G * xf / (1.0 - H)
    if not (np.isfinite(xf) and np.isfinite(vf)):
        raise InvalidParameterError(
            f"non-finite fixed point for alpha={alpha}, beta={beta}, dc_gain={G}"
        )
    return np.array([xf, xf, vf, vf])


# ── Jacobian ────────────────────────────────────────────────────────────────


def _jacobian(
    beta: float, b: NDArray[np.float64], a: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Jacobian of the 4-D pole-filtered Hénon map at state x."""
    return np.array(
        [
            [0.0, beta, -2.0 * x[2], 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, b[0] * beta, -2.0 * b[0] * x[2] + a[1], a[2]],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )


# ── Map iteration ──────────────────────────────────────────────────────────


def _iterate(
    alpha: float,
    beta: float,
    b: NDArray[np.float64],
    a: NDArray[np.float64],
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Single iteration of the 4-D pole-filtered Hénon map."""
    x1 = alpha - x[2] ** 2 + beta * x[1]
    x2 = x[0]
    x3 = b[0] * (alpha - x[2] ** 2 + beta * x[1]) + a[1] * x[2] + a[2] * x[3]
    x4 = x[2]
    return np.array([x1, x2, x3, x4])


# ── Gram-Schmidt orthogonalisation ─────────────────────────────────────────


def _gram_schmidt(Z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthonormalise the columns of ``Z`` by modified Gram-Schmidt.

    NumPy variant used by the validation wrappers
    (:func:`lyapunov_henon2d`, :func:`lyapunov_max_pole_filtered`). The sweep
    kernel uses its own scalar variant, ``_kernel._mgs_accumulate``, which is
    the bit-exact reference for the versioned checkpoints. The two are kept
    separate on purpose: NumPy's ``dot``/``norm`` may reassociate the partial
    sums differently from the scalar loop, so unifying them would risk the
    bit-for-bit reproduction of the sweeps.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The orthonormal columns ``Q`` and the column norms before normalising.
    """
    _d, n = Z.shape
    Q = np.zeros_like(Z)
    norms = np.zeros(n)

    for i in range(n):
        v = Z[:, i].copy()
        for j in range(i):
            v -= np.dot(Q[:, j], v) * Q[:, j]
        norms[i] = np.linalg.norm(v)
        if norms[i] > 0:
            Q[:, i] = v / norms[i]
    return Q, norms


# ═══════════════════════════════════════════════════════════════════════════
# 4-D pole-filtered Henon map
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class LyapunovResult:
    """Result of a single-IC Lyapunov exponent computation (2-D or 4-D).

    Parameters
    ----------
    lyapunov_max
        Largest Lyapunov exponent.
    all_exponents
        Full Lyapunov spectrum.
    fixed_point
        Fixed point of the 4-D pole-filtered map, when computed.
    eigenvalues
        Eigenvalues of the Jacobian at ``fixed_point``, when computed.
    stable
        Whether every eigenvalue at ``fixed_point`` has modulus below one.
    fixed_point_p, fixed_point_n
        Positive and negative fixed points of the 2-D map, when computed.
    eigenvalues_p, eigenvalues_n
        Jacobians at the positive and negative fixed points, when computed.
    stable_p, stable_n
        Stability of the positive and negative fixed points, when computed.
    """

    lyapunov_max: float
    all_exponents: NDArray[np.float64]
    fixed_point: NDArray[np.float64] | None = None
    eigenvalues: NDArray[Any] | None = None  # real or complex
    stable: bool | None = None
    fixed_point_p: NDArray[np.float64] | None = None
    fixed_point_n: NDArray[np.float64] | None = None
    eigenvalues_p: NDArray[Any] | None = None  # real or complex
    eigenvalues_n: NDArray[Any] | None = None  # real or complex
    stable_p: bool | None = None
    stable_n: bool | None = None


def _all_finite(values: NDArray[np.float64]) -> bool:
    """Return whether every element is finite, without a NumPy allocation."""
    return all(isfinite(value) for value in values.flat)


def _lyapunov_spectrum(
    x: NDArray[np.float64],
    iterate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    jacobian: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    n_iter: int,
    n_discard: int,
) -> NDArray[np.float64]:
    """Run the QR/Gram-Schmidt Lyapunov estimator from a single IC.

    Parameters
    ----------
    x
        Initial condition, shape ``(dim,)``.
    iterate
        ``x_next = iterate(x)``.
    jacobian
        ``J = jacobian(x)`` of shape ``(dim, dim)``.
    n_iter, n_discard
        Number of QR iterations (post-transient) and burn-in steps.

    Returns
    -------
    exponents : ndarray, shape (dim,)
        Estimated Lyapunov spectrum.
    """
    dim = x.size
    x = x.copy()

    with np.errstate(over="ignore", invalid="ignore"):
        if not _all_finite(x):
            return np.full(dim, np.nan)

        for _ in range(n_discard):
            x = iterate(x)
            if not _all_finite(x):
                return np.full(dim, np.nan)

        W = np.eye(dim)
        log_r = np.zeros((dim, n_iter))

        for i in range(n_iter):
            Z = jacobian(x) @ W
            if not _all_finite(Z):
                return np.full(dim, np.nan)
            W, norms = _gram_schmidt(Z)
            for k in range(dim):
                log_r[k, i] = np.log(max(norms[k], 1e-300))
            x = iterate(x)
            if not _all_finite(x):
                return np.full(dim, np.nan)

    return np.array([np.mean(log_r[k, :]) for k in range(dim)])


def lyapunov_spectrum(
    iterate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    jacobian: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: NDArray[np.float64],
    *,
    n_iter: int = 2000,
    n_discard: int = 1000,
    on_divergence: DivergencePolicy = "nan",
) -> NDArray[np.float64]:
    """Estimate the full Lyapunov spectrum of an arbitrary discrete-time map.

    The estimator is generic: give it the map ``x -> iterate(x)`` and its
    Jacobian ``x -> jacobian(x)`` and it returns the ``dim`` exponents from the
    QR (modified Gram--Schmidt) algorithm, the same core the Hénon wrappers use.

    Parameters
    ----------
    iterate
        ``x_next = iterate(x)`` for a state vector ``x`` of shape ``(dim,)``.
    jacobian
        ``J = jacobian(x)`` of shape ``(dim, dim)``.
    x0
        Initial condition, shape ``(dim,)``.
    n_iter
        Number of QR iterations used to accumulate the log-norms.
    n_discard
        Number of burn-in iterations discarded before the QR loop.


    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    ndarray, shape (dim,)
        Estimated Lyapunov exponents in the order of the QR columns
        (typically decreasing, though not guaranteed at finite horizon).
        Returns an array of ``NaN`` if the state or the tangent product
        ``J @ W`` becomes non-finite during the burn-in or the QR loop.

    Raises
    ------
    InvalidParameterError
        If ``iterate``/``jacobian`` is not callable, ``x0`` is not a
        non-empty finite 1-D array, ``jacobian(x0)`` does not have shape
        ``(dim, dim)``, or ``n_iter``/``n_discard`` is out of range.
    DivergenceError
        If the trajectory diverges and ``on_divergence='raise'``.

    See Also
    --------
    lyapunov_max : The largest exponent only.
    lyapunov_henon2d : Hénon wrapper using this estimator.

    Examples
    --------
    The standard Hénon map, ``x1' = 1.4 - x1**2 + 0.3*x2``, ``x2' = x1``, has a
    largest exponent of about 0.419.

    >>> import numpy as np
    >>> from chaotic_pfc import lyapunov_spectrum
    >>> spectrum = lyapunov_spectrum(
    ...     iterate=lambda x: np.array([1.4 - x[0] ** 2 + 0.3 * x[1], x[0]]),
    ...     jacobian=lambda x: np.array([[-2.0 * x[0], 0.3], [1.0, 0.0]]),
    ...     x0=np.array([0.1, 0.1]),
    ... )
    >>> bool(spectrum[0] > 0.40)
    True
    """
    if not callable(iterate):
        raise InvalidParameterError(f"iterate must be callable, got {iterate!r}")
    if not callable(jacobian):
        raise InvalidParameterError(f"jacobian must be callable, got {jacobian!r}")
    x0_arr = require_1d_nonempty("x0", x0)
    n_iter = require_positive_int("n_iter", n_iter, min_value=1)
    n_discard = require_positive_int("n_discard", n_discard, min_value=0)
    policy = require_divergence_policy(on_divergence)
    dim = x0_arr.size
    try:
        j0 = np.asarray(jacobian(x0_arr.copy()), dtype=np.float64)
    except Exception as exc:
        raise InvalidParameterError(f"jacobian(x0) evaluation failed: {exc}") from exc
    if j0.shape != (dim, dim):
        raise InvalidParameterError(f"jacobian(x0) must have shape ({dim}, {dim}), got {j0.shape}")
    exps = _lyapunov_spectrum(x0_arr, iterate, jacobian, n_iter=n_iter, n_discard=n_discard)
    if policy != "nan" and not np.all(np.isfinite(exps)):
        handle_divergence(
            policy,
            f"lyapunov_spectrum(dim={dim}, n_iter={n_iter}, n_discard={n_discard}) diverged",
        )
    return exps


def lyapunov_max(
    iterate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    jacobian: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: NDArray[np.float64],
    *,
    n_iter: int = 2000,
    n_discard: int = 1000,
    on_divergence: DivergencePolicy = "nan",
) -> float:
    """
    Largest Lyapunov exponent of an arbitrary map (see :func:`lyapunov_spectrum`).

    Parameters
    ----------
    iterate, jacobian
        Map and its Jacobian, both callables over a one-dimensional state array.
    x0
        Initial state.
    n_iter
        Number of QR iterations after the transient.
    n_discard
        Number of transient iterations discarded before accumulation.
    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    float
        Largest Lyapunov exponent, or ``NaN`` when the state or the tangent
        product becomes non-finite during the burn-in or the QR loop.

    Raises
    ------
    InvalidParameterError
        If any argument violates the :func:`lyapunov_spectrum` contract.
    DivergenceError
        If the trajectory diverges and ``on_divergence='raise'``.

    Examples
    --------
    >>> import numpy as np
    >>> from chaotic_pfc import lyapunov_max
    >>> bool(lyapunov_max(
    ...     iterate=lambda x: np.array([1.4 - x[0] ** 2 + 0.3 * x[1], x[0]]),
    ...     jacobian=lambda x: np.array([[-2.0 * x[0], 0.3], [1.0, 0.0]]),
    ...     x0=np.array([0.1, 0.1]),
    ... ) > 0.40)
    True
    """
    exponents = lyapunov_spectrum(
        iterate,
        jacobian,
        x0,
        n_iter=n_iter,
        n_discard=n_discard,
        on_divergence=on_divergence,
    )
    return float(np.max(exponents))


def lyapunov_max_pole_filtered(
    alpha: float = 1.4,
    beta: float = 0.3,
    dc_gain: float = 1.0,
    pole_radius: float = 0.975,
    w0: float = 0.0,
    n_iter: int = 2000,
    n_discard: int = 1000,
    perturbation: float = 0.1,
    seed: int = 42,
    *,
    on_divergence: DivergencePolicy = "nan",
) -> LyapunovResult:
    r"""
    Compute the maximum Lyapunov exponent of the 4-D pole-filtered Hénon map.

    Parameters
    ----------
    alpha
        Hénon :math:`\\alpha` parameter.
    beta
        Hénon :math:`\\beta` parameter.
    dc_gain
        Pole-filter input gain. Governs the filter's DC gain and the
        fixed-point location.
    pole_radius
        Radius ``r`` of the pole in the ``z``-domain. Must satisfy
        ``0 ≤ r < 1`` for a stable filter.
    w0
        Angular frequency ``ω₀`` of the pole in radians/sample.
        ``w0 = 0`` places both poles on the real axis.
    n_iter
        Number of QR iterations (post-transient) over which the log-norm
        is accumulated.
    n_discard
        Number of burn-in iterations discarded before the QR loop starts.
    perturbation
        Half-width of the uniform sampling box around the fixed point,
        used to generate the initial condition.  ``IC = xf · (1 + p · U)``
        with ``U ∈ [-1, 1]`` per component.
    seed
        RNG seed for the initial-condition perturbation.


    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    LyapunovResult
        With fields: lyapunov_max, all_exponents, fixed_point, eigenvalues, stable.

    Raises
    ------
    InvalidParameterError
        If any parameter is non-finite or out of its valid domain.

    See Also
    --------
    lyapunov_henon2d : Standard 2‑D Hénon (no filter).
    :doc:`/source/algorithms/lyapunov` : Algorithm overview and validation.
    """
    dim = 4
    alpha = require_finite("alpha", alpha)
    beta = require_finite("beta", beta)
    dc_gain = require_finite("dc_gain", dc_gain)
    pole_radius = require_in_range("pole_radius", pole_radius, 0.0, 1.0, closed="left")
    w0 = require_finite("w0", w0)
    n_iter = require_positive_int("n_iter", n_iter, min_value=1)
    n_discard = require_positive_int("n_discard", n_discard, min_value=0)
    perturbation = require_finite("perturbation", perturbation)
    if perturbation <= 0:
        raise InvalidParameterError(f"perturbation must be > 0, got {perturbation}")
    seed_val = require_seed("seed", seed)
    policy = require_divergence_policy(on_divergence)

    b, a = _pole_filter_coeffs(dc_gain, pole_radius, w0)

    xf = _fixed_point(alpha, beta, b, a)
    J_fp = _jacobian(beta, b, a, xf)
    eigs = np.linalg.eigvals(J_fp)
    stable = bool(np.all(np.abs(eigs) < 1.0))

    # Perturbed initial condition
    rng = np.random.default_rng(seed_val)
    x = xf * (1.0 + perturbation * (2.0 * rng.random(dim) - 1.0))

    exponents = _lyapunov_spectrum(
        x,
        iterate=lambda y: _iterate(alpha, beta, b, a, y),
        jacobian=lambda y: _jacobian(beta, b, a, y),
        n_iter=n_iter,
        n_discard=n_discard,
    )
    if policy != "nan" and not np.all(np.isfinite(exponents)):
        handle_divergence(
            policy,
            f"lyapunov_max_pole_filtered(alpha={alpha}, beta={beta}, pole_radius={pole_radius}) diverged",
        )

    return LyapunovResult(
        lyapunov_max=float(np.max(exponents)),
        all_exponents=exponents,
        fixed_point=xf,
        eigenvalues=eigs,
        stable=stable,
    )


def fixed_point_stability(
    alpha: float = 1.4,
    beta: float = 0.3,
    dc_gain: float = 1.0,
    pole_radius: float = 0.975,
    w0: float = 0.0,
) -> FixedPointInfo:
    r"""Quick check: fixed point, eigenvalues, stability (4-D filtered).

    Parameters
    ----------
    alpha
        Hénon :math:`\\alpha` parameter.
    beta
        Hénon :math:`\\beta` parameter.
    dc_gain
        Pole-filter input gain.
    pole_radius
        Pole radius ``r``.  Must satisfy ``0 ≤ r < 1``.
    w0
        Pole angular frequency ``ω₀`` in radians/sample.

    Returns
    -------
    FixedPointInfo
        A dict with keys ``"fixed_point"``, ``"eigenvalues"``,
        ``"stable"``.

    Raises
    ------
    InvalidParameterError
        If any parameter is non-finite or out of its valid domain.
    """
    alpha = require_finite("alpha", alpha)
    beta = require_finite("beta", beta)
    dc_gain = require_finite("dc_gain", dc_gain)
    pole_radius = require_in_range("pole_radius", pole_radius, 0.0, 1.0, closed="left")
    w0 = require_finite("w0", w0)
    b, a = _pole_filter_coeffs(dc_gain, pole_radius, w0)
    xf = _fixed_point(alpha, beta, b, a)
    J_fp = _jacobian(beta, b, a, xf)
    eigs = np.linalg.eigvals(J_fp)
    return {
        "fixed_point": xf,
        "eigenvalues": eigs,
        "stable": bool(np.all(np.abs(eigs) < 1.0)),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Pure 2-D Hénon map (no filter)
# ═══════════════════════════════════════════════════════════════════════════
#
#   x₁[n+1] = α − x₁[n]² + β·x₂[n]
#   x₂[n+1] = x₁[n]
#
# Fixed points: x* = α − x*² + β·x*  ⟹  x*² + (1−β)·x* − α = 0


def _henon2d_fixed_points(
    alpha: float, beta: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Both fixed points of the 2-D Hénon map (positive and negative roots).

    The positive root uses the pure-NumPy form on purpose (see
    :func:`_fixed_point`): the shared, Numba-compiled
    ``_formulas.fixed_point_positive`` differs by ~1 ULP, which the chaotic map
    amplifies and would move the published single-seed validation value.
    """
    disc = (1.0 - beta) ** 2 + 4.0 * alpha
    if not np.isfinite(disc) or disc < 0.0:
        raise InvalidParameterError(
            f"no real fixed point: discriminant={disc} for alpha={alpha}, beta={beta}"
        )
    denom_p = (1.0 - beta) + np.sqrt(disc)
    if abs(denom_p) < 1e-300:
        raise InvalidParameterError(
            f"degenerate fixed point denominator for alpha={alpha}, beta={beta}"
        )
    x_p = 2.0 * alpha / denom_p
    x_n = ((beta - 1.0) - np.sqrt(disc)) / 2.0
    return np.array([x_p, x_p]), np.array([x_n, x_n])


def _henon2d_jacobian(beta: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Jacobian of the 2-D Hénon map at state x."""
    return np.array(
        [
            [-2.0 * x[0], beta],
            [1.0, 0.0],
        ]
    )


def _henon2d_iterate(alpha: float, beta: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Single iteration of the 2-D Hénon map.

    Kept as a pure-NumPy expression (rather than the shared, Numba-compiled
    ``_formulas.henon2d_step``) so the single-seed validation wrappers stay
    bit-compatible with the published reference values; the sweep kernel uses
    the compiled ``_formulas`` version.  The two differ by ~1 ULP, which the
    chaotic map amplifies (see ``tests/test_lyapunov_regression.py``).
    """
    return np.array(
        [
            alpha - x[0] ** 2 + beta * x[1],
            x[0],
        ]
    )


def lyapunov_henon2d(
    alpha: float = 1.4,
    beta: float = 0.3,
    n_iter: int = 2000,
    n_discard: int = 1000,
    perturbation: float = 0.1,
    seed: int = 42,
    *,
    on_divergence: DivergencePolicy = "nan",
) -> LyapunovResult:
    r"""Compute Lyapunov exponents for the standard 2-D Hénon map.

    Parameters
    ----------
    alpha
        Hénon :math:`\\alpha` parameter.
    beta
        Hénon :math:`\\beta` parameter.
    n_iter
        Number of QR iterations (post-transient).
    n_discard
        Number of burn-in iterations discarded before the QR loop.
    perturbation
        Half-width of the uniform box around the positive fixed point
        used to generate the initial condition.
    seed
        RNG seed for the IC perturbation.


    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    LyapunovResult
        With fields: lyapunov_max, all_exponents, fixed_point_p,
        fixed_point_n, eigenvalues_p, eigenvalues_n, stable_p, stable_n.

    Raises
    ------
    InvalidParameterError
        If any parameter is non-finite or out of its valid domain.

    See Also
    --------
    lyapunov_henon2d_ensemble : Multi-IC protocol.
    lyapunov_max : 4‑D pole‑filtered variant.
    :doc:`/source/algorithms/lyapunov` : Algorithm overview and validation.

    Validated against published values from Wolf et al. [Wolf85]_ and
    Sprott [Sprott03]_ (see :doc:`/validation`).

    References
    ----------
    .. [Wolf85] A. Wolf, J. B. Swift, H. L. Swinney, and J. A. Vastano.
       "Determining Lyapunov exponents from a time series."
       Physica D, vol. 16, pp. 285-317, 1985.
    .. [Sprott03] J. C. Sprott. "Chaos and Time-Series Analysis."
       Oxford University Press, 2003.
    """
    dim = 2
    alpha = require_finite("alpha", alpha)
    beta = require_finite("beta", beta)
    n_iter = require_positive_int("n_iter", n_iter, min_value=1)
    n_discard = require_positive_int("n_discard", n_discard, min_value=0)
    perturbation = require_finite("perturbation", perturbation)
    if perturbation <= 0:
        raise InvalidParameterError(f"perturbation must be > 0, got {perturbation}")
    seed_val = require_seed("seed", seed)
    policy = require_divergence_policy(on_divergence)

    xf_p, xf_n = _henon2d_fixed_points(alpha, beta)

    J_p = _henon2d_jacobian(beta, xf_p)
    eigs_p = np.linalg.eigvals(J_p)
    stable_p = bool(np.all(np.abs(eigs_p) < 1.0))

    J_n = _henon2d_jacobian(beta, xf_n)
    eigs_n = np.linalg.eigvals(J_n)
    stable_n = bool(np.all(np.abs(eigs_n) < 1.0))

    # IC perturbed around the positive fixed point
    rng = np.random.default_rng(seed_val)
    x = xf_p * (1.0 + perturbation * (2.0 * rng.random(dim) - 1.0))

    exponents = _lyapunov_spectrum(
        x,
        iterate=lambda y: _henon2d_iterate(alpha, beta, y),
        jacobian=lambda y: _henon2d_jacobian(beta, y),
        n_iter=n_iter,
        n_discard=n_discard,
    )
    if policy != "nan" and not np.all(np.isfinite(exponents)):
        handle_divergence(
            policy,
            f"lyapunov_henon2d(alpha={alpha}, beta={beta}) diverged",
        )

    return LyapunovResult(
        lyapunov_max=float(np.max(exponents)),
        all_exponents=exponents,
        fixed_point_p=xf_p,
        fixed_point_n=xf_n,
        eigenvalues_p=eigs_p,
        eigenvalues_n=eigs_n,
        stable_p=stable_p,
        stable_n=stable_n,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Ensemble protocol: multiple ICs sampled around the fixed point
# ═══════════════════════════════════════════════════════════════════════════
#
# Experimental protocol:
#   1. Compute the analytic fixed point x_f.
#   2. Draw N_ci initial conditions uniformly in [x_f·(1−p), x_f·(1+p)],
#      independently per component.
#   3. For each IC, discard a transient of length n_discard and then run
#      the Lyapunov estimator over n_iter iterations.
#   4. Report per-IC exponents + λ_max, plus aggregated statistics.
#
# The 2-D variant uses the positive fixed point x_f^+ as the centre of
# the sampling box (matching the convention used in the codebase scripts).


@dataclass
class EnsembleResult:
    """Outcome of the ensemble Lyapunov protocol.

    Parameters
    ----------
    fixed_point : ndarray, shape (dim,)
        Fixed point used as the sampling centre.
    eigenvalues : ndarray, shape (dim,)
        Eigenvalues of the Jacobian at ``fixed_point``.
    stable : bool
        ``True`` iff ``all(|eigenvalues| < 1)``.
    initial_conditions : ndarray, shape ``(n_initial, dim)``
        Initial conditions drawn for each run.
    exponents_per_ci : ndarray, shape ``(n_initial, dim)``
        Full Lyapunov spectrum for each IC.
    lmax_per_ci : ndarray, shape ``(n_initial,)``
        Largest Lyapunov exponent for each IC.
    mean_exponents : ndarray, shape (dim,)
        Per-component mean of ``exponents_per_ci``.
    mean_lmax, max_lmax : float
        Aggregates of ``lmax_per_ci``.
    n_chaotic, n_stable : int
        Counts of ICs with ``λ_max > 0`` and ``λ_max ≤ 0``.
    metadata : dict[str, Any]
        Free-form metadata (parameters used for the run).
    """

    fixed_point: NDArray[np.float64]
    eigenvalues: NDArray[Any]  # real or complex, see np.linalg.eigvals
    stable: bool
    initial_conditions: NDArray[np.float64]
    exponents_per_ci: NDArray[np.float64]
    lmax_per_ci: NDArray[np.float64]
    mean_exponents: NDArray[np.float64]
    mean_lmax: float
    max_lmax: float
    n_chaotic: int
    n_stable: int
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── CSV export ─────────────────────────────────────────────────────

    def to_csv(self, path: str | Path) -> Path:
        """Write the per-IC table to CSV.

        Columns: ``ci, x0_0, x0_1, ..., lambda_1, lambda_2, ..., lmax, status``.
        Parent directories are created automatically.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        dim = self.initial_conditions.shape[1]
        header = (
            ["ci"]
            + [f"x0_{k}" for k in range(dim)]
            + [f"lambda_{k + 1}" for k in range(dim)]
            + ["lmax", "status"]
        )

        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in range(len(self.lmax_per_ci)):
                status = "chaotic" if self.lmax_per_ci[i] > 0 else "stable"
                row = (
                    [i + 1]
                    + [f"{v:.10g}" for v in self.initial_conditions[i]]
                    + [f"{v:.10g}" for v in self.exponents_per_ci[i]]
                    + [f"{self.lmax_per_ci[i]:.10g}", status]
                )
                w.writerow(row)

            # Trailing blank line + aggregate summary block.
            w.writerow([])
            w.writerow(["# mean_exponents"] + [f"{v:.10g}" for v in self.mean_exponents])
            w.writerow(["# mean_lmax", f"{self.mean_lmax:.10g}"])
            w.writerow(["# max_lmax", f"{self.max_lmax:.10g}"])
            w.writerow(["# n_chaotic", self.n_chaotic])
            w.writerow(["# n_stable", self.n_stable])
        return path


# ── Sampling helper (shared between 2-D and 4-D variants) ──────────────────


def _sample_ics(
    fixed_point: NDArray[np.float64],
    perturbation: float,
    n_initial: int,
    seed: int | None,
) -> NDArray[np.float64]:
    """Draw ``n_initial`` ICs uniformly in ``[fp·(1−p), fp·(1+p)]``.

    Uses ``np.random.default_rng(seed)`` so that results are
    deterministic and reproducible without mutating the global NumPy
    RNG state.
    """
    rng = np.random.default_rng(seed)
    low = fixed_point * (1.0 - perturbation)
    high = fixed_point * (1.0 + perturbation)
    lo = np.minimum(low, high)
    hi = np.maximum(low, high)
    return rng.uniform(low=lo, high=hi, size=(n_initial, len(fixed_point)))


# ── Generic ensemble runner ────────────────────────────────────────────────


def _run_ensemble(
    fixed_point: NDArray[np.float64],
    eigenvalues: NDArray[Any],  # real or complex
    stable: bool,
    iterate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    jacobian: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    n_iter: int,
    n_discard: int,
    perturbation: float,
    n_initial: int,
    seed: int | None,
    metadata: dict[str, Any],
) -> EnsembleResult:
    """Run the ensemble Lyapunov protocol around ``fixed_point``.

    Generic implementation shared by the 2-D and 4-D entry points. The
    caller supplies the fixed point, Jacobian eigenvalues at that point
    (for the metadata), and the iterate/jacobian callbacks. Sampling and
    aggregation are handled here.
    """
    dim = fixed_point.size
    ics = _sample_ics(fixed_point, perturbation, n_initial, seed)

    exponents_per_ci = np.empty((n_initial, dim))
    lmax_per_ci = np.empty(n_initial)

    for i in range(n_initial):
        exps = _lyapunov_spectrum(ics[i], iterate, jacobian, n_iter=n_iter, n_discard=n_discard)
        exponents_per_ci[i] = exps
        lmax_per_ci[i] = float(np.max(exps))

    return EnsembleResult(
        fixed_point=fixed_point,
        eigenvalues=eigenvalues,
        stable=stable,
        initial_conditions=ics,
        exponents_per_ci=exponents_per_ci,
        lmax_per_ci=lmax_per_ci,
        mean_exponents=exponents_per_ci.mean(axis=0),
        mean_lmax=float(lmax_per_ci.mean()),
        max_lmax=float(lmax_per_ci.max()),
        n_chaotic=int(np.sum(lmax_per_ci > 0)),
        n_stable=int(np.sum(lmax_per_ci <= 0)),
        metadata=metadata,
    )


# ── 4-D pole-filtered ensemble ─────────────────────────────────────────────


def lyapunov_max_ensemble(
    alpha: float = 1.4,
    beta: float = 0.3,
    dc_gain: float = 1.0,
    pole_radius: float = 0.975,
    w0: float = 0.0,
    n_iter: int = 2000,
    n_discard: int = 1000,
    perturbation: float = 0.1,
    n_initial: int = 20,
    seed: int | None = 42,
    *,
    on_divergence: DivergencePolicy = "nan",
) -> EnsembleResult:
    r"""Ensemble Lyapunov protocol for the 4-D pole-filtered Hénon map.

    Parameters
    ----------
    alpha
        Hénon :math:`\\alpha` parameter.
    beta
        Hénon :math:`\\beta` parameter.
    dc_gain
        Pole-filter input gain.
    pole_radius
        Pole radius ``r``.  Must satisfy ``0 ≤ r < 1``.
    w0
        Pole angular frequency ``ω₀`` in radians/sample.
    n_iter
        Number of QR iterations per initial condition.
    n_discard
        Number of burn-in iterations discarded per IC.
    perturbation
        Half-width of the uniform box around the fixed point from which
        initial conditions are drawn.
    n_initial
        Number of independent initial conditions to sample.
    seed
        RNG seed for IC sampling.  ``None`` uses the global unseeded RNG.


    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    EnsembleResult

    Raises
    ------
    InvalidParameterError
        If any parameter is non-finite or out of its valid domain.
    """
    alpha = require_finite("alpha", alpha)
    beta = require_finite("beta", beta)
    dc_gain = require_finite("dc_gain", dc_gain)
    pole_radius = require_in_range("pole_radius", pole_radius, 0.0, 1.0, closed="left")
    w0 = require_finite("w0", w0)
    n_iter = require_positive_int("n_iter", n_iter, min_value=1)
    n_discard = require_positive_int("n_discard", n_discard, min_value=0)
    perturbation = require_finite("perturbation", perturbation)
    if perturbation <= 0:
        raise InvalidParameterError(f"perturbation must be > 0, got {perturbation}")
    n_initial = require_positive_int("n_initial", n_initial, min_value=1)
    seed_val = require_seed("seed", seed)
    policy = require_divergence_policy(on_divergence)

    b, a = _pole_filter_coeffs(dc_gain, pole_radius, w0)

    xf = _fixed_point(alpha, beta, b, a)
    J_fp = _jacobian(beta, b, a, xf)
    eigs = np.linalg.eigvals(J_fp)
    stable = bool(np.all(np.abs(eigs) < 1.0))

    res = _run_ensemble(
        fixed_point=xf,
        eigenvalues=eigs,
        stable=stable,
        iterate=lambda y: _iterate(alpha, beta, b, a, y),
        jacobian=lambda y: _jacobian(beta, b, a, y),
        n_iter=n_iter,
        n_discard=n_discard,
        perturbation=perturbation,
        n_initial=n_initial,
        seed=seed_val,
        metadata={
            "system": "henon4d_pole_filtered",
            "alpha": alpha,
            "beta": beta,
            "dc_gain": dc_gain,
            "pole_radius": pole_radius,
            "w0": w0,
            "n_iter": n_iter,
            "n_discard": n_discard,
            "perturbation": perturbation,
            "n_initial": n_initial,
            "seed": seed_val,
        },
    )
    if policy != "nan":
        n_div = int(np.sum(~np.isfinite(res.lmax_per_ci)))
        if n_div > 0:
            handle_divergence(
                policy,
                f"lyapunov_max_ensemble(alpha={alpha}, beta={beta}) had {n_div}/{n_initial} divergent ICs",
            )
    return res


# ── 2-D ensemble (positive fixed point) ──


def lyapunov_henon2d_ensemble(
    alpha: float = 1.4,
    beta: float = 0.3,
    n_iter: int = 2000,
    n_discard: int = 1000,
    perturbation: float = 0.1,
    n_initial: int = 20,
    seed: int | None = 42,
    *,
    on_divergence: DivergencePolicy = "nan",
) -> EnsembleResult:
    r"""Ensemble Lyapunov protocol for the standard 2-D Hénon map.

    Parameters
    ----------
    alpha
        Hénon :math:`\\alpha` parameter.
    beta
        Hénon :math:`\\beta` parameter.
    n_iter
        Number of QR iterations per initial condition.
    n_discard
        Number of burn-in iterations discarded per IC.
    perturbation
        Half-width of the uniform box around the positive fixed point
        from which initial conditions are drawn.
    n_initial
        Number of independent initial conditions to sample.
    seed
        RNG seed for IC sampling.  ``None`` uses the global unseeded RNG.


    on_divergence : {"nan", "warn", "raise"}
        Policy when the trajectory diverges: ``"nan"`` returns NaN,
        ``"warn"`` emits :class:`~chaotic_pfc.errors.DivergenceWarning`, and
        ``"raise"`` raises :class:`~chaotic_pfc.errors.DivergenceError`.

    Returns
    -------
    EnsembleResult

    Raises
    ------
    InvalidParameterError
        If any parameter is non-finite or out of its valid domain.

    See Also
    --------
    lyapunov_henon2d : Single‑IC version.
    :doc:`/source/algorithms/lyapunov` : Algorithm overview and ensemble motivation.
    """
    alpha = require_finite("alpha", alpha)
    beta = require_finite("beta", beta)
    n_iter = require_positive_int("n_iter", n_iter, min_value=1)
    n_discard = require_positive_int("n_discard", n_discard, min_value=0)
    perturbation = require_finite("perturbation", perturbation)
    if perturbation <= 0:
        raise InvalidParameterError(f"perturbation must be > 0, got {perturbation}")
    n_initial = require_positive_int("n_initial", n_initial, min_value=1)
    seed_val = require_seed("seed", seed)
    policy = require_divergence_policy(on_divergence)

    xf_p, xf_n = _henon2d_fixed_points(alpha, beta)

    J_p = _henon2d_jacobian(beta, xf_p)
    eigs_p = np.linalg.eigvals(J_p)
    stable_p = bool(np.all(np.abs(eigs_p) < 1.0))

    res = _run_ensemble(
        fixed_point=xf_p,
        eigenvalues=eigs_p,
        stable=stable_p,
        iterate=lambda y: _henon2d_iterate(alpha, beta, y),
        jacobian=lambda y: _henon2d_jacobian(beta, y),
        n_iter=n_iter,
        n_discard=n_discard,
        perturbation=perturbation,
        n_initial=n_initial,
        seed=seed_val,
        metadata={
            "system": "henon2d_standard",
            "alpha": alpha,
            "beta": beta,
            "n_iter": n_iter,
            "n_discard": n_discard,
            "perturbation": perturbation,
            "n_initial": n_initial,
            "seed": seed_val,
            "fixed_point_n": xf_n.tolist(),  # negative fp, for reference
        },
    )
    if policy != "nan":
        n_div = int(np.sum(~np.isfinite(res.lmax_per_ci)))
        if n_div > 0:
            handle_divergence(
                policy,
                f"lyapunov_henon2d_ensemble(alpha={alpha}, beta={beta}) had {n_div}/{n_initial} divergent ICs",
            )
    return res
