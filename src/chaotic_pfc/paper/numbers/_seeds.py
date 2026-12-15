"""Manuscript numbers: seeds."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chaotic_pfc._rounding import pct as pct
from chaotic_pfc.sweep import (
    LAMBDA_CHAOS_THRESHOLD,
    SweepResult,
)
from chaotic_pfc.sweep._types import WINDOW_DISPLAY_NAMES

from ._records import (
    BANDWIDTH,
    FILTER_KAISER_BETAS,
    GLOBAL_KAISER_BETAS,
    GLOBAL_KAISER_CELLS,
    SEED_LIST,
    TYPES,
    best_kaiser,
    counts,
    fixed_of,
    fmt,
    is_kaiser,
    kaiser_at_beta,
    kaiser_label,
)


def _sweep_source_path(root: Path, sr: SweepResult) -> Path | None:
    """Return the canonical ``.npz`` path of *sr* under *root*, if present."""
    if sr.window == "kaiser":
        beta = float(sr.metadata.get("kaiser_beta", 0.0))
        path = root / "kaiser" / sr.filter_type / f"beta_{beta:.2f}" / "variables_lyapunov.npz"
    else:
        name = WINDOW_DISPLAY_NAMES.get(sr.window, sr.window)
        path = root / f"{name} ({sr.filter_type})" / "variables_lyapunov.npz"
    return path if path.is_file() else None


def _sweep_content_sha256(sr: SweepResult) -> str:
    """Hash the in-memory sweep when no canonical file can be located."""
    digest = hashlib.sha256()
    for label, value in (
        ("window", sr.window),
        ("filter_type", sr.filter_type),
        ("metadata", json.dumps(sr.metadata, sort_keys=True, default=str)),
    ):
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    for label, array in (
        ("lambda_max", sr.lambda_max),
        ("lambda_std", sr.lambda_std),
        ("num_taps_grid", sr.num_taps_grid),
        ("cutoff_grid", sr.cutoff_grid),
        ("n_iters_used", sr.n_iters_used),
        ("v_mean", sr.v_mean),
    ):
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        if array is None:
            digest.update(b"none")
        else:
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.dtype).encode("utf-8"))
            digest.update(str(contiguous.shape).encode("utf-8"))
            digest.update(contiguous.tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _seed_cache_identity(root: Path, sr: SweepResult) -> tuple[str, str, Path | None]:
    """Return the provenance-keyed cache stem, digest and source path."""
    source = _sweep_source_path(root, sr)
    if source is not None:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        digest = _sweep_content_sha256(sr)
    beta = float(sr.metadata.get("kaiser_beta", 0.0))
    stem = f"{sr.filter_type}.{sr.window}.{beta:g}.{digest}"
    return stem, digest, source


def _base_seed_rows(
    recs: Sequence[SweepResult], ft: str, fx: dict[str, SweepResult]
) -> list[dict[str, Any]]:
    """Build the best-Kaiser, best-fixed and special-case rows for one filter."""
    fixed_best = max(fx.values(), key=lambda r: counts(r)["nc"])
    kb = best_kaiser(recs, ft)
    rows: list[dict[str, Any]] = [
        {"role": "best_kaiser", "name": kaiser_label(kb), "sr": kb},
        {
            "role": "best_fixed",
            "name": WINDOW_DISPLAY_NAMES.get(fixed_best.window, fixed_best.window),
            "sr": fixed_best,
        },
    ]
    if ft == "bandstop" and fixed_best.window != "hamming":
        rows.append(
            {
                "role": "bandstop_hamming",
                "name": WINDOW_DISPLAY_NAMES.get("hamming", "Hamming"),
                "sr": fx["hamming"],
            }
        )
    if ft == "lowpass":
        beta16 = [
            r
            for r in recs
            if r.filter_type == ft
            and is_kaiser(r)
            and abs(float(r.metadata["kaiser_beta"]) - 16.0) < 1e-9
        ]
        if beta16:
            rows.append(
                {
                    "role": "lowpass_beta16",
                    "name": kaiser_label(beta16[0]),
                    "sr": beta16[0],
                }
            )
    return rows


def _add_kaiser_candidates(
    recs: Sequence[SweepResult],
    ft: str,
    rows: list[dict[str, Any]],
    betas: Sequence[float],
    role: str,
) -> None:
    """Append the requested Kaiser betas that are not already in *rows*."""
    present = {
        round(float(row["sr"].metadata["kaiser_beta"]), 6) for row in rows if is_kaiser(row["sr"])
    }
    for beta in betas:
        if round(beta, 6) in present:
            continue
        try:
            sr_beta = kaiser_at_beta(recs, ft, beta)
        except ValueError:
            continue
        rows.append({"role": role, "name": kaiser_label(sr_beta), "sr": sr_beta})
        present.add(round(beta, 6))


def _seed_configs(recs: Sequence[SweepResult]) -> dict[str, list[dict[str, Any]]]:
    """Build the protocol-D configuration rows for every filter type."""
    configs: dict[str, list[dict[str, Any]]] = {}
    for ft in TYPES:
        rows = _base_seed_rows(recs, ft, fixed_of(recs, ft))
        _add_kaiser_candidates(recs, ft, rows, GLOBAL_KAISER_BETAS, "global_beta")
        _add_kaiser_candidates(recs, ft, rows, FILTER_KAISER_BETAS[ft], "filter_beta")
        configs[ft] = rows
    return configs


def _seed_one(
    sr: SweepResult,
    seed: int,
    cache: Path,
    cache_stem: str,
    digest: str,
    source: Path | None,
    run_sweep: Any,
) -> int:
    """Return ``nc`` for one configuration and seed, using the JSON cache."""
    f = cache / f"{cache_stem}.seed{seed}.json"
    if f.exists():
        return int(json.loads(f.read_text())["nc"])
    m = sr.metadata
    res = run_sweep(
        window=sr.window,
        filter_type=sr.filter_type,
        kaiser_beta=float(m["kaiser_beta"]),
        num_taps_grid=sr.num_taps_grid,
        cutoff_grid=sr.cutoff_grid,
        bandwidth=float(m.get("bandwidth", BANDWIDTH)),
        n_discard=int(m["n_discard"]),
        n_map=int(m["n_map"]),
        n_initial=int(m["n_initial"]),
        alpha=float(m["alpha"]),
        beta=float(m["beta"]),
        seed=seed,
        adaptive=bool(m["adaptive"]),
        n_map_min=int(m["n_map_min"]),
        tol=float(m["tol"]),
        fallback_mode=1,
        warmup=True,
    )
    nc = int(np.count_nonzero(np.asarray(res.lambda_max) > LAMBDA_CHAOS_THRESHOLD))
    payload: dict[str, Any] = {"nc": nc, "seed": seed, "sha256": digest}
    if source is not None:
        payload["source"] = str(source)
    f.write_text(json.dumps(payload))
    return nc


def _seed_ncs_for_row(
    root: Path,
    ft: str,
    row: dict[str, Any],
    cache: Path,
    run_sweep: Any,
) -> tuple[str, dict[str, Any]]:
    """Compute the cache key and per-seed counts for one configuration row."""
    sr = row["sr"]
    key = f"{ft}.{sr.window}.{float(sr.metadata.get('kaiser_beta', 0)):g}"
    cache_stem, digest, source = _seed_cache_identity(root, sr)
    ncs = {
        seed: _seed_one(sr, seed, cache, cache_stem, digest, source, run_sweep)
        for seed in SEED_LIST
    }
    result = {
        "ft": ft,
        "role": row["role"],
        "label": row["name"],
        "ncs": ncs,
        "kaiser": is_kaiser(sr),
        "beta": float(sr.metadata["kaiser_beta"]) if is_kaiser(sr) else None,
        "sha256": digest,
    }
    return key, result


def seed_runs(root: Path, recs: Sequence[SweepResult]) -> dict[str, Any]:
    """Fill the ``SEED.*`` labels with protocol D.

    Protocol D repeats, for every filter type, the best Kaiser configuration
    and the best fixed-window configuration by ``Nc``; the bandstop type also
    repeats Hamming.  It also repeats the four global-β candidates of
    Section IV-E.  The ten seeds are 1 to 9 and 42.
    """
    from chaotic_pfc.paper import numbers as _numbers
    from chaotic_pfc.sweep import run_sweep

    cache = _numbers.CACHE / "seeds"
    cache.mkdir(parents=True, exist_ok=True)
    configs = _seed_configs(recs)
    results: dict[str, Any] = {}
    for ft, rows in configs.items():
        for row in rows:
            key, result = _seed_ncs_for_row(root, ft, row, cache, run_sweep)
            results[key] = result
    return results


def seed_statistics(seeds: dict[str, Any]) -> dict[str, str]:
    """Return the seed labels for the global-β comparison of Section IV-E."""
    by_filter_beta = {
        (info["ft"], round(float(info["beta"]), 6)): info
        for info in seeds.values()
        if info.get("beta") is not None
    }
    out: dict[str, str] = {}
    emitted: set[tuple[str, float]] = set()
    for beta in GLOBAL_KAISER_BETAS:
        rows: list[dict[str, Any]] = []
        for ft in TYPES:
            info = by_filter_beta.get((ft, round(beta, 6)))
            if info is None:
                rows = []
                break
            rows.append(info)
        if not rows:
            continue
        for ft, info in zip(TYPES, rows, strict=True):
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out[f"SEED.{ft}.{beta:.1f}.mean"] = fmt(np.mean(values), 2)
            out[f"SEED.{ft}.{beta:.1f}.std"] = fmt(np.std(values, ddof=1), 2)
            emitted.add((ft, round(beta, 6)))
        totals = [sum(info["ncs"][seed] for info in rows) for seed in SEED_LIST]
        out[f"SEED.global.{beta:.1f}.mean_cells"] = fmt(np.mean(totals), 2)
        out[f"SEED.global.{beta:.1f}.std_cells"] = fmt(np.std(totals, ddof=1), 2)
        out[f"SEED.global.{beta:.1f}.mean_pct"] = fmt(
            100.0 * np.mean(totals) / GLOBAL_KAISER_CELLS, 4
        )
        out[f"SEED.global.{beta:.1f}.std_pct"] = fmt(
            100.0 * np.std(totals, ddof=1) / GLOBAL_KAISER_CELLS, 4
        )
    for ft, betas in FILTER_KAISER_BETAS.items():
        for beta in betas:
            key = (ft, round(beta, 6))
            if key in emitted:
                continue
            info = by_filter_beta.get(key)
            if info is None:
                continue
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out[f"SEED.{ft}.{beta:.1f}.mean"] = fmt(np.mean(values), 2)
            out[f"SEED.{ft}.{beta:.1f}.std"] = fmt(np.std(values, ddof=1), 2)
            emitted.add(key)
    for info in seeds.values():
        if info["ft"] == "bandstop" and info["role"] == "best_fixed":
            values = [info["ncs"][seed] for seed in SEED_LIST]
            out["SEED.bandstop.rectangular.mean"] = fmt(np.mean(values), 2)
            out["SEED.bandstop.rectangular.std"] = fmt(np.std(values, ddof=1), 2)
            break
    return out
