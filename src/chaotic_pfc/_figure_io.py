"""Shared figure-writing helper.

Lives in the top-level package so that ``analysis`` and ``plotting`` can both
use it without ``analysis`` importing a private name from ``plotting``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt

SVG_HASHSALT = "chaotic-pfc-figures"


def save_figure(fig: Any, path: str | Path | None, **savefig_kwargs: Any) -> None:
    """Write ``fig`` to ``path`` if not ``None``, creating parent directories.

    Extra keyword arguments are forwarded to ``fig.savefig()``.  SVG output is
    made reproducible by fixing ``svg.hashsalt`` and suppressing the automatic
    date and creator metadata.  A ``hashsalt`` keyword or a ``metadata``
    mapping supplied by the caller takes precedence.
    """
    if path is None:
        return

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt = str(savefig_kwargs.get("format") or target.suffix.lstrip(".")).lower()
    if fmt == "svg":
        hashsalt = (
            savefig_kwargs.pop("hashsalt", None) or plt.rcParams.get("svg.hashsalt") or SVG_HASHSALT
        )
        savefig_kwargs.setdefault("metadata", {"Date": None, "Creator": None})
        with plt.rc_context({"svg.hashsalt": hashsalt}):
            fig.savefig(target, **savefig_kwargs)
        return

    fig.savefig(target, **savefig_kwargs)
