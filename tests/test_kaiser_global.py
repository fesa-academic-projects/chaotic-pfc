"""Tests for the global Kaiser beta selection and the representative set."""

from __future__ import annotations

import numpy as np
import pytest

from chaotic_pfc.errors import InvalidParameterError
from chaotic_pfc.plotting.sweep import chaotic_density_norm_table
from chaotic_pfc.stats import (
    consolidate_kaiser,
    kaiser_beta_global,
)
from chaotic_pfc.sweep import LAMBDA_CHAOS_THRESHOLD, SweepResult, save_sweep

FILTERS = ("lowpass", "highpass", "bandpass", "bandstop")


def _sweep(
    filter_type: str,
    beta: float,
    lambda_max: np.ndarray,
    *,
    window: str = "kaiser",
) -> SweepResult:
    lambda_max = np.asarray(lambda_max, dtype=np.float64)
    metadata = {"kaiser_beta": beta} if window == "kaiser" else {}
    return SweepResult(
        lambda_max=lambda_max,
        lambda_std=np.zeros_like(lambda_max),
        num_taps_grid=np.arange(2, 2 + lambda_max.shape[0], dtype=np.int64),
        cutoff_grid=np.linspace(0.1, 0.9, lambda_max.shape[1]),
        window=window,
        filter_type=filter_type,
        metadata=metadata,
    )


def _kaiser_map(values: dict[float, np.ndarray]) -> dict[tuple[str, str], SweepResult]:
    out = {}
    for filter_type in FILTERS:
        for beta, h in values.items():
            out[(filter_type, f"kaiser_{beta:.2f}")] = _sweep(filter_type, beta, h)
    return out


def _with_fixed(sweeps: dict[tuple[str, str], SweepResult]) -> dict[tuple[str, str], SweepResult]:
    out = dict(sweeps)
    for filter_type in FILTERS:
        out[(filter_type, "hamming")] = _sweep(
            filter_type, 0.0, np.array([[-0.1, -0.2], [-0.3, -0.4]]), window="hamming"
        )
    return out


def test_global_beta_sums_the_four_grids() -> None:
    one = np.array([[-0.1, 0.01], [-0.2, -0.3]])
    two = np.array([[0.01, 0.02], [-0.2, -0.3]])
    result = kaiser_beta_global(_kaiser_map({0.5: one, 1.0: two}))

    assert result["beta"] == 1.0
    assert result["n_chaotic"] == 8
    assert result["n_total"] == 16
    assert result["pct_chaotic"] == 50.0
    assert result["per_filter"]["lowpass"]["beta"] == 1.0


def test_global_beta_tie_uses_lower_beta() -> None:
    h = np.array([[0.01, 0.02], [-0.2, -0.3]])
    result = kaiser_beta_global(_kaiser_map({1.0: h, 0.5: h}))

    assert result["beta"] == 0.5
    assert result["n_chaotic"] == 8


def test_global_beta_honours_the_threshold() -> None:
    h = np.array([[0.004, 0.006], [-0.1, -0.2]])
    sweeps = _kaiser_map({0.5: h})

    default = kaiser_beta_global(sweeps)
    zero = kaiser_beta_global(sweeps, chaos_threshold=0.0)

    assert default["n_chaotic"] == 4
    assert zero["n_chaotic"] == 8


def test_global_beta_rejects_a_missing_kaiser() -> None:
    sweeps = _with_fixed({})
    with pytest.raises(InvalidParameterError):
        kaiser_beta_global(sweeps)


def test_global_beta_rejects_a_non_finite_threshold() -> None:
    sweeps = _kaiser_map({0.5: np.array([[0.01]])})
    with pytest.raises(InvalidParameterError):
        kaiser_beta_global(sweeps, chaos_threshold=float("nan"))


def test_consolidate_kaiser_with_a_chosen_beta() -> None:
    h = np.array([[0.01, -0.1], [-0.2, -0.3]])
    sweeps = _with_fixed(_kaiser_map({0.5: h, 1.0: h}))

    selected = consolidate_kaiser(sweeps, kaiser_beta=1.0)

    assert len(selected) == 8
    for filter_type in FILTERS:
        kaiser = [
            result
            for (ft, _window), result in selected.items()
            if ft == filter_type and result.window == "kaiser"
        ]
        assert len(kaiser) == 1
        assert kaiser[0].metadata["kaiser_beta"] == 1.0


def test_consolidate_kaiser_default_matches_the_previous_best_per_filter() -> None:
    h = np.array([[0.01, -0.1], [-0.2, -0.3]])
    sweeps = _with_fixed(_kaiser_map({0.5: h, 1.0: np.array([[0.01, 0.02], [-0.2, -0.3]])}))

    expected: dict[tuple[str, str], SweepResult] = {}
    best: dict[str, tuple[str, int]] = {}
    for (ft, window), result in sweeps.items():
        if result.window == "kaiser":
            n_chaotic = int(
                np.count_nonzero(
                    np.isfinite(result.lambda_max) & (result.lambda_max > LAMBDA_CHAOS_THRESHOLD)
                )
            )
            if ft not in best or n_chaotic > best[ft][1]:
                best[ft] = (window, n_chaotic)
        else:
            expected[(ft, window)] = result
    for ft, (window, _count) in best.items():
        expected[(ft, window)] = sweeps[(ft, window)]

    observed = consolidate_kaiser(sweeps)

    assert set(observed) == set(expected)
    for key in expected:
        assert observed[key] is expected[key]


def test_consolidate_kaiser_default_is_unchanged() -> None:
    h = np.array([[0.01, -0.1], [-0.2, -0.3]])
    sweeps = _with_fixed(_kaiser_map({0.5: h, 1.0: np.array([[0.01, 0.02], [-0.2, -0.3]])}))

    implicit = consolidate_kaiser(sweeps)
    explicit = consolidate_kaiser(sweeps, kaiser_beta=None)

    assert set(implicit) == set(explicit)
    for key in implicit:
        assert implicit[key] is explicit[key]


def test_consolidate_kaiser_rejects_a_missing_beta() -> None:
    h = np.array([[0.01]])
    sweeps = _kaiser_map({0.5: h})
    del sweeps[("bandstop", "kaiser_0.50")]

    with pytest.raises(InvalidParameterError):
        consolidate_kaiser(sweeps, kaiser_beta=0.5)


def test_density_table_accepts_preloaded_sweeps(tmp_path) -> None:
    first = _sweep("lowpass", 0.0, np.array([[0.01, -0.1], [np.nan, -0.2]]), window="hamming")
    second = _sweep("lowpass", 0.0, np.array([[-0.1, 0.01], [0.02, -0.3]]), window="hann")
    save_sweep(first, tmp_path / "Hamming (lowpass)" / "variables_lyapunov.npz")
    save_sweep(second, tmp_path / "Hann (lowpass)" / "variables_lyapunov.npz")

    default = chaotic_density_norm_table(tmp_path)
    explicit = chaotic_density_norm_table(tmp_path, sweeps=[first, second])
    subset = chaotic_density_norm_table(tmp_path, sweeps=[first])

    for expected, observed in zip(default, explicit, strict=True):
        np.testing.assert_array_equal(expected, observed)
    np.testing.assert_array_equal(subset[3], np.ones_like(subset[3]))
    assert subset[2][0, 0] == 100.0
    assert subset[2][1, 0] == 0.0


def test_density_table_rejects_an_empty_sweep_list(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        chaotic_density_norm_table(tmp_path, sweeps=[])
