"""Sweep I/O: save, load, and result helpers.

Checkpoints never use pickle: ``metadata`` is stored as a JSON string, and
every archive is opened with ``allow_pickle=False``. A file that stores a
pickled object array is rejected with ``ValueError`` and is never
deserialised. Files written before 0.9 must be opened with ``chaotic-pfc
0.8`` and saved again with :func:`save_sweep`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc.errors import InvalidParameterError

from ._per_ic import aggregate_ic_classes
from ._types import SweepResult

# On-disk metadata keeps the 0.8 names used by the 368 versioned checkpoints.
_METADATA_PERSISTED = {
    "n_discard": "Nitera",
    "n_map": "Nmap",
    "n_map_min": "Nmap_min",
}
_METADATA_MEMORY = {
    "Nitera": "n_discard",
    "Ndiscard": "n_discard",
    "Nmap": "n_map",
    "Nmap_min": "n_map_min",
}


def save_sweep(result: SweepResult, path: str | Path, *, store_ic_lambda: bool = True) -> Path:
    """Save a :class:`~chaotic_pfc.sweep.SweepResult` to a compressed ``.npz``.

    ``metadata`` is stored as a JSON string (``dtype='<U'``) so the resulting
    archive can be loaded with ``allow_pickle=False``.

    With ``per_ic=True`` results the archive also carries ``ic_class`` and
    ``ic_fallback`` (one value per initial condition) and the aggregated
    ``class`` and ``counts``.  ``store_ic_lambda=False`` omits the
    ``(Ncoef, Ncut, n_initial)`` float64 exponents, which dominate the file
    size; the classes and counts are enough to reproduce the aggregation.

    Parameters
    ----------
    result
        Sweep result to serialise.
    path
        Destination ``.npz`` path; parent directories are created.
    store_ic_lambda
        When ``False`` and the result has per-condition data, omit the
        ``(Ncoef, Ncut, n_initial)`` float64 exponents. The classes and
        counts are still stored.

    Raises
    ------
    InvalidParameterError
        If *result* is not a :class:`SweepResult` or *path* is empty.
    """
    if not isinstance(result, SweepResult):
        raise InvalidParameterError(f"result must be a SweepResult, got {type(result).__name__}")
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise InvalidParameterError("path must be a non-empty path")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "h": result.lambda_max,
        "h_desvio": result.lambda_std,
        "cutoff_grid": result.cutoff_grid,
        "num_taps_grid": result.num_taps_grid,
        "window": result.window,
        "filter_type": result.filter_type,
        "metadata": np.array(
            json.dumps(
                {_METADATA_PERSISTED.get(key, key): value for key, value in result.metadata.items()}
            ),
            dtype=str,
        ),
    }
    if result.n_iters_used is not None:
        payload["n_iters_used"] = result.n_iters_used
    if result.v_mean is not None:
        payload["v_mean"] = result.v_mean
    if result.ic_lambda is not None and store_ic_lambda:
        payload["ic_lambda"] = result.ic_lambda
    if result.ic_class is not None:
        payload["ic_class"] = result.ic_class
        cell_class, counts = aggregate_ic_classes(result.ic_class)
        payload["class"] = cell_class
        payload["counts"] = counts
    if result.ic_fallback is not None:
        payload["ic_fallback"] = result.ic_fallback
    np.savez(path, **payload)  # type: ignore[arg-type]  # kwargs are arrays/scalars by construction
    return path


def load_sweep(path: str | Path) -> SweepResult:
    """Load a sweep from ``.npz`` produced by :func:`save_sweep`.

    The archive is always opened with ``allow_pickle=False``. A checkpoint
    that stores a pickled object array is rejected with ``ValueError`` and is
    never deserialised; open it with ``chaotic-pfc 0.8`` and save it again.

    Parameters
    ----------
    path
        Path to the ``.npz`` checkpoint.

    Raises
    ------
    InvalidParameterError
        If *path* is not a non-empty path.
    ValueError
        If the archive is unreadable, stores a pickled object array, or is
        missing a required entry.

    Examples
    --------
    A save/load round-trip preserves the ``lambda_max`` grid exactly:

    >>> import os, tempfile
    >>> res = run_sweep(
    ...     "hamming", "lowpass",
    ...     num_taps_grid=np.array([3]),
    ...     cutoff_grid=np.array([0.25]),
    ...     n_map=300, n_initial=2, warmup=False,
    ... )
    >>> with tempfile.TemporaryDirectory() as d:
    ...     again = load_sweep(save_sweep(res, os.path.join(d, "demo.npz")))
    ...     np.array_equal(again.lambda_max, res.lambda_max)
    True
    """
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise InvalidParameterError("path must be a non-empty path")
    path = Path(path)
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:  # unreadable or not an .npz archive
        raise ValueError(
            f"invalid or corrupted checkpoint: {path} "
            f"(regenerate it with `chaotic-pfc checkpoints regenerate`): {exc}"
        ) from exc

    with data:
        files = data.files
        try:
            window = str(data["window"])
            filter_type = str(data["filter_type"])
            n_iters_used = data["n_iters_used"] if "n_iters_used" in files else None
            v_mean = data["v_mean"] if "v_mean" in files else None
            ic_lambda = data["ic_lambda"] if "ic_lambda" in files else None
            ic_class = data["ic_class"] if "ic_class" in files else None
            ic_fallback = data["ic_fallback"] if "ic_fallback" in files else None
            num_taps_grid = data["num_taps_grid"]
            cutoff_grid = data["cutoff_grid"]
            lambda_max = data["h"]
            lambda_std = data["h_desvio"]
            raw_meta = data["metadata"] if "metadata" in files else None
        except KeyError as exc:
            raise ValueError(
                f"invalid or corrupted checkpoint: {path} "
                f"(regenerate it with `chaotic-pfc checkpoints regenerate`): "
                f"missing required entry {exc}"
            ) from exc
        except ValueError as exc:
            if "allow_pickle=False" in str(exc):
                raise ValueError(
                    f"invalid or corrupted checkpoint: {path} "
                    f"(regenerate it with `chaotic-pfc checkpoints regenerate`): "
                    "the archive stores a pickled object array; open it with "
                    "chaotic-pfc 0.8 and save it again with save_sweep()"
                ) from exc
            raise

    metadata: dict[str, Any] = {}
    if raw_meta is not None:
        try:
            if raw_meta.ndim == 0:
                parsed = json.loads(str(raw_meta.item()))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON metadata is not an object")
                metadata = parsed
            else:
                metadata = dict(raw_meta.tolist())
        except (TypeError, ValueError, json.JSONDecodeError):
            warnings.warn(
                f"corrupted metadata in {path}, using empty dict",
                RuntimeWarning,
                stacklevel=2,
            )

    metadata = {_METADATA_MEMORY.get(key, key): value for key, value in metadata.items()}

    return SweepResult(
        lambda_max=lambda_max,
        lambda_std=lambda_std,
        num_taps_grid=num_taps_grid,
        cutoff_grid=cutoff_grid,
        window=window,
        filter_type=filter_type,
        n_iters_used=n_iters_used,
        v_mean=v_mean,
        ic_lambda=ic_lambda,
        ic_class=ic_class,
        ic_fallback=ic_fallback,
        metadata=metadata,
    )
