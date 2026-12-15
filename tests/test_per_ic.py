"""Per-initial-condition sweep mode and its plurality aggregation.

The default mode averages the 25 exponents of a grid point and classifies the
mean.  ``run_sweep(per_ic=True)`` keeps every exponent, applies the hybrid
fallback to each condition, and lets a divergent condition coexist with the
others.  These tests pin the two properties the manuscript relies on: the
default mode is untouched, and the aggregation is a strict plurality with an
explicit indeterminate class.
"""

from __future__ import annotations

import numpy as np
import pytest

from chaotic_pfc.sweep import (
    CELL_INDETERMINATE,
    aggregate_ic_classes,
    load_sweep,
    run_sweep,
    save_sweep,
)

SMALL = dict(
    window="hamming",
    filter_type="lowpass",
    num_taps_grid=[3, 5, 9],
    cutoff_grid=np.array([0.1, 0.3, 0.5]),
    n_discard=100,
    n_map=500,
    n_initial=25,
    adaptive=False,
    seed=42,
    warmup=False,
    fallback_mode=1,
)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact equality with NaN treated as equal."""
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(
        a[~np.isnan(a)], b[~np.isnan(b)]
    )


def test_per_ic_keeps_the_default_mean_outside_the_fallback() -> None:
    default = run_sweep(**SMALL)
    per_ic = run_sweep(**SMALL, per_ic=True)

    fallback_cells = np.any(per_ic.ic_fallback, axis=2)
    comparable = np.isfinite(default.lambda_max) & ~fallback_cells
    assert comparable.any(), "the fixture must have cells without the fallback"
    assert _same(default.lambda_max[comparable], per_ic.lambda_max[comparable])
    assert _same(default.lambda_std[comparable], per_ic.lambda_std[comparable])
    assert _same(default.n_iters_used[comparable], per_ic.n_iters_used[comparable])


def test_per_ic_arrays_have_one_entry_per_condition() -> None:
    result = run_sweep(**SMALL, per_ic=True)
    assert result.ic_lambda is not None
    assert result.ic_class is not None
    assert result.ic_fallback is not None
    shape = (3, 3, 25)
    assert result.ic_lambda.shape == shape
    assert result.ic_class.shape == shape
    assert result.ic_fallback.shape == shape
    assert set(np.unique(result.ic_class)).issubset({0, 1, 2})


def test_plurality_and_ties() -> None:
    # 13 chaotic, 12 non-chaotic: strict majority.
    majority = np.array([[[1] * 13 + [0] * 12]], dtype=np.int8)
    cell, counts = aggregate_ic_classes(majority)
    assert cell[0, 0] == 1
    assert counts[0, 0].tolist() == [12, 13, 0]

    # 12 chaotic, 12 non-chaotic, 1 divergent: tie at the maximum.
    tie = np.array([[[1] * 12 + [0] * 12 + [2]]], dtype=np.int8)
    cell, counts = aggregate_ic_classes(tie)
    assert cell[0, 0] == CELL_INDETERMINATE
    assert counts[0, 0].tolist() == [12, 12, 1]

    # All divergent: strict majority.
    divergent = np.full((1, 1, 25), 2, dtype=np.int8)
    cell, _ = aggregate_ic_classes(divergent)
    assert cell[0, 0] == 2


def test_aggregation_rejects_invalid_input() -> None:
    from chaotic_pfc.errors import InvalidParameterError

    with pytest.raises(InvalidParameterError):
        aggregate_ic_classes(np.zeros((2, 3), dtype=np.int8))
    with pytest.raises(InvalidParameterError):
        aggregate_ic_classes(np.full((2, 3, 4), 3, dtype=np.int8))


def test_per_ic_round_trip_without_exponents(tmp_path) -> None:
    result = run_sweep(**SMALL, per_ic=True)
    path = save_sweep(result, tmp_path / "per_ic.npz", store_ic_lambda=False)
    loaded = load_sweep(path)
    assert loaded.ic_lambda is None
    assert loaded.ic_class is not None
    assert loaded.ic_fallback is not None
    assert _same(loaded.lambda_max, result.lambda_max)
    assert np.array_equal(loaded.ic_class, result.ic_class)
