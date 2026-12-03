"""Aggregation of per-initial-condition sweep results.

The default sweep keeps only the mean exponent of each grid point.  With
``run_sweep(per_ic=True)`` the kernel keeps the exponent and the class of
every initial condition, and this module combines them.

Class codes for one condition are ``0`` (non-chaotic), ``1`` (chaotic) and
``2`` (divergent).  A grid point takes the class with the strict majority of
its conditions.  A tie at the maximum becomes ``3`` (indeterminate) and is
counted separately; it is never resolved by the mean-based classification.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from chaotic_pfc.errors import InvalidParameterError

#: Cell class when no condition reaches a strict majority.
CELL_INDETERMINATE = 3


def aggregate_ic_classes(
    ic_class: NDArray[Any],
) -> tuple[NDArray[np.int8], NDArray[np.int64]]:
    """Aggregate per-condition classes by plurality.

    Parameters
    ----------
    ic_class
        Array of shape ``(Ncoef, Ncut, n_initial)`` with values ``0``
        (non-chaotic), ``1`` (chaotic) or ``2`` (divergent).

    Returns
    -------
    cell_class
        Array of shape ``(Ncoef, Ncut)``: ``0`` non-chaotic, ``1`` chaotic,
        ``2`` divergent, ``3`` indeterminate.
    counts
        Array of shape ``(Ncoef, Ncut, 3)`` with the number of conditions in
        each class, ordered non-chaotic, chaotic, divergent.

    Raises
    ------
    InvalidParameterError
        If ``ic_class`` is not 3-D or contains values outside ``{0, 1, 2}``.
    """
    ic = np.asarray(ic_class)
    if ic.ndim != 3:
        raise InvalidParameterError(f"ic_class must be 3-D, got shape {ic.shape}")
    if np.any((ic < 0) | (ic > 2)):
        raise InvalidParameterError("ic_class values must be 0, 1 or 2")
    counts = np.zeros((*ic.shape[:2], 3), dtype=np.int64)
    for k in range(3):
        counts[..., k] = np.count_nonzero(ic == k, axis=2)
    non_chaotic = counts[..., 0]
    chaotic = counts[..., 1]
    divergent = counts[..., 2]
    cell_class = np.full(ic.shape[:2], CELL_INDETERMINATE, dtype=np.int8)
    cell_class[(chaotic > non_chaotic) & (chaotic > divergent)] = 1
    cell_class[(non_chaotic > chaotic) & (non_chaotic > divergent)] = 0
    cell_class[(divergent > chaotic) & (divergent > non_chaotic)] = 2
    return cell_class, counts
