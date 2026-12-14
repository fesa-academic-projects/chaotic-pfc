"""Check the public NumPy-style docstrings against the public signatures."""

from __future__ import annotations

import inspect
import re
import unittest
from collections.abc import Iterator
from typing import Any

import chaotic_pfc
from chaotic_pfc import comms, dynamics, plotting, stats, sweep

SECTION_ORDER = (
    "Parameters",
    "Returns",
    "Yields",
    "Raises",
    "Warns",
    "See Also",
    "Notes",
    "References",
    "Examples",
)

#: Other recognised section headers that do not take part in the ordering check.
_OTHER_SECTIONS = frozenset({"Attributes", "Methods", "Warnings"})

_SUBPACKAGES = (dynamics, comms, sweep, stats, plotting)


def _public_objects() -> Iterator[tuple[str, Any]]:
    """Yield each public function or class once, with a stable display name."""
    seen: set[int] = set()
    modules = (chaotic_pfc, *_SUBPACKAGES)
    for module in modules:
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name, None)
            if obj is None or not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            yield f"{module.__name__}.{name}", obj


def _section_names(doc: str) -> list[str]:
    """Return the recognised section headers of *doc*, in source order."""
    names = []
    for line in doc.splitlines():
        title = line.strip()
        if title in SECTION_ORDER or title in _OTHER_SECTIONS:
            names.append(title)
    return names


def _documented_parameters(doc: str) -> list[str]:
    """Return the parameter names listed under ``Parameters`` in *doc*."""
    lines = doc.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "Parameters")
    except StopIteration:
        return []
    names: list[str] = []
    for line in lines[start + 1 :]:
        title = line.strip()
        if title in SECTION_ORDER or title in _OTHER_SECTIONS:
            break
        if not line or line[0].isspace():
            continue
        match = re.match(
            r"^(\*{0,2}[A-Za-z_][A-Za-z0-9_]*"
            r"(?:\s*,\s*\*{0,2}[A-Za-z_][A-Za-z0-9_]*)*)",
            line,
        )
        if match is None:
            continue
        names.extend(part.strip().lstrip("*") for part in match.group(1).split(","))
    return names


def _signature_parameters(obj: Any) -> list[str]:
    """Return the public parameter names of *obj*."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return []
    names = []
    for parameter in signature.parameters.values():
        if parameter.name in {"self", "cls"}:
            continue
        if parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
            continue
        names.append(parameter.name)
    return names


class TestPublicDocstrings(unittest.TestCase):
    """The public API follows the NumPy docstring conventions."""

    def test_sections_follow_the_numpydoc_order(self) -> None:
        failures = []
        for display_name, obj in _public_objects():
            sections = _section_names(inspect.getdoc(obj) or "")
            expected = [name for name in SECTION_ORDER if name in sections]
            actual = [name for name in sections if name in SECTION_ORDER]
            if actual != expected:
                failures.append(f"{display_name}: {actual} (expected {expected})")
        self.assertFalse(failures, "sections out of order:\n" + "\n".join(failures))

    def test_every_signature_parameter_is_documented(self) -> None:
        failures = []
        for display_name, obj in _public_objects():
            documented = _documented_parameters(inspect.getdoc(obj) or "")
            expected = _signature_parameters(obj)
            missing = [name for name in expected if name not in documented]
            extra = [name for name in documented if name not in expected]
            if missing or extra:
                failures.append(f"{display_name}: missing={missing}, extra={extra}")
        self.assertFalse(
            failures,
            "Parameters section does not match the signature:\n" + "\n".join(failures),
        )


if __name__ == "__main__":
    unittest.main()
