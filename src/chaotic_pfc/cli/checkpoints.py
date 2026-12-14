"""``chaotic-pfc checkpoints``: maintenance for the versioned sweep checkpoints.

Three actions are provided:

* ``regenerate``: recompute the versioned ``data/sweeps`` checkpoints with
  the current kernel and rewrite the ``SHA256SUMS`` manifest
  (``chaotic_pfc.checkpoints.regenerate``).
* ``compare``: compare two sweep directories file by file
  (``chaotic_pfc.checkpoints.compare``).
* ``per-ic``: recompute the sweeps keeping every initial condition
  (``chaotic_pfc.checkpoints.per_ic``).
* ``stats``: per-configuration statistics read from the ``.npz`` checkpoints
  (``chaotic_pfc.checkpoints.report``).
"""

from __future__ import annotations

import argparse
from typing import Any

from chaotic_pfc.checkpoints import compare, per_ic, regenerate, report


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register the top-level ``sweeps`` group and its actions."""
    parser = subparsers.add_parser(
        "checkpoints",
        help="Checkpoint maintenance (regenerate, compare, report).",
        description="Maintenance tooling for the versioned sweep checkpoints.",
    )
    actions = parser.add_subparsers(
        dest="checkpoints_action",
        title="actions",
        metavar="<action>",
        required=True,
    )
    regenerate.add_parser(actions)
    per_ic.add_parser(actions)
    compare.add_parser(actions)
    report.add_parser(actions)
