#!/usr/bin/env python3
r"""Check that every float (figure, table and quadro) is cited in the text.

Each ``\\label`` of a ``figura``, ``tabela`` or ``quadro`` must be referenced by
at least one ``\\ref`` somewhere in the body, outside the float that owns the
label.  A float whose label is never referenced renders with a caption but no
mention in the prose, which the template forbids.

Usage::

    python articles/pfc/tools/check_pfc_elements.py --tex articles/pfc/artigo.tex
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_LABEL = re.compile(r"\\label\{(?P<key>(?:fig|quadro|tab):[^}]+)\}")
_REF = re.compile(r"\\(?:ref|eqref)\{(?P<key>(?:fig|quadro|tab):[^}]+)\}")


def _float_spans(text: str) -> list[tuple[int, int]]:
    """Return the [start, end) spans of every float environment."""
    spans: list[tuple[int, int]] = []
    stack: list[int] = []
    token = re.compile(r"\\begin\{(?:figura|tabela|quadro)\}|\\end\{(?:figura|tabela|quadro)\}")
    for match in token.finditer(text):
        if match.group(0).startswith(r"\begin"):
            stack.append(match.start())
        elif stack:
            spans.append((stack.pop(), match.end()))
    return spans


def _owns_float(spans: list[tuple[int, int]], position: int) -> tuple[int, int] | None:
    """Return the span that contains ``position``, or None."""
    for start, end in spans:
        if start < position < end:
            return (start, end)
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the float-citation cross-check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=Path("articles/pfc/artigo.tex"))
    args = parser.parse_args(argv)

    text = args.tex.read_text(encoding="utf-8")
    spans = _float_spans(text)
    labels = list(_LABEL.finditer(text))
    refs = list(_REF.finditer(text))

    problems: list[str] = []
    for label in labels:
        key = label.group("key")
        owner = _owns_float(spans, label.start())
        cited = any(
            ref.group("key") == key and (owner is None or not (owner[0] < ref.start() < owner[1]))
            for ref in refs
        )
        if not cited:
            problems.append(f"float {key!r} is never referenced in the text")

    print(f"floats: {len(labels)}")
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print("every figure, table and quadro is referenced in the text")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
