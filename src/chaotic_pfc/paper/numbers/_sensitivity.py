"""Manuscript numbers: sensitivity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from chaotic_pfc._rounding import pct as pct
from chaotic_pfc.sweep import (
    SweepResult,
)

from ._records import (
    SENS_THRESHOLDS,
    TYPES,
    candidates_at,
)
from ._sections import spearman_exact


def sensitivity_report(recs: Sequence[SweepResult]) -> str:
    """Return the threshold sensitivity report as text."""
    per: dict[float, Any] = {}
    for thr in SENS_THRESHOLDS:
        allrows: list[Any] = []
        t2 = {}
        sp = {}
        for ft in TYPES:
            rows = candidates_at(recs, ft, thr)
            t2[ft] = sorted(rows, key=lambda r: (-r["nc"], r["name"]))[:2]
            allrows.extend((ft, r) for r in rows)
            fixed = [r for r in rows if r["db"] is not None]
            db = np.array([r["db"] for r in fixed], dtype=np.float64)
            nc = np.array([r["nc"] for r in fixed], dtype=np.float64)
            rs, p = spearman_exact(db, nc)
            sp[ft] = (rs, p)
        order = sorted(allrows, key=lambda q: (-q[1]["nc"], q[0], q[1]["name"]))
        per[thr] = {"order": order, "t2": t2, "sp": sp}

    def tag(ft: Any, r: Any) -> str:
        return f"{ft} {r['name']}"

    base = per[0.0]
    lines = ["(a) Table III order (28 rows), Nc = count(h > thr)", ""]
    header = f"{'rank':>4} | {'thr=0':<52} {'Nc':>5} | {'thr=1e-3':<52} {'Nc':>5} | {'thr=5e-3':<52} {'Nc':>5}"
    lines.append(header)
    changed = {thr: 0 for thr in SENS_THRESHOLDS}
    for k in range(28):
        cells = []
        for thr in SENS_THRESHOLDS:
            ft, r = per[thr]["order"][k]
            cells.append((tag(ft, r), r["nc"]))
            if (ft, r["name"]) != (base["order"][k][0], base["order"][k][1]["name"]):
                changed[thr] += 1
        mark = "" if all(c[0] == cells[0][0] for c in cells) else " *"
        lines.append(
            f"{k + 1:>4} | {cells[0][0]:<52} {cells[0][1]:>5} | {cells[1][0]:<52} {cells[1][1]:>5} | {cells[2][0]:<52} {cells[2][1]:>5}{mark}"
        )
    lines.append("")
    lines.append(
        "rows whose position differs from thr=0: "
        + ", ".join(f"thr={thr:g}: {changed[thr]}" for thr in SENS_THRESHOLDS[1:])
    )
    lines += ["", "(b) Table II: the two lines of each type (by Nc, ties by name)", ""]
    for ft in TYPES:
        for thr in SENS_THRESHOLDS:
            top = per[thr]["t2"][ft]
            desc = " ; ".join(f"{r['name']} Nc={r['nc']}" for r in top)
            lines.append(f"{ft:<9} thr={thr:<6g} {desc}")
        lines.append("")
    lines += ["(c) Spearman r_s and exact p per type (6 fixed windows)", ""]
    for ft in TYPES:
        sp_cells = [
            f"thr={thr:g}: r_s={per[thr]['sp'][ft][0]:+.3f} p={per[thr]['sp'][ft][1]:.4f}"
            for thr in SENS_THRESHOLDS
        ]
        lines.append(f"{ft:<9} " + " | ".join(sp_cells))
    return "\n".join(lines)
