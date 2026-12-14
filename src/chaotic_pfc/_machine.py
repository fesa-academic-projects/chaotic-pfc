"""Private machine-description helpers shared by the CLI and benchmark tools."""

from __future__ import annotations

import platform
import re
from pathlib import Path


def cpu_model() -> str:
    """Return the CPU model name, with a portable fallback."""
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return platform.processor() or "unknown"
    for line in text.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def cpu_slug() -> str:
    """Return a short filesystem-safe slug of the CPU model."""
    model = cpu_model()
    if "Core(TM) " in model:
        model = model.split("Core(TM) ", 1)[1]
    model = model.split(" CPU", 1)[0].split("@", 1)[0].strip()
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


__all__ = ["cpu_model", "cpu_slug"]
