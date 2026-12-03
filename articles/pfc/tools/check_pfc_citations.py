#!/usr/bin/env python3
r"""Check that every citation key resolves and every bibliography entry is cited.

The resumo and abstract carry no ``\\cite``; the body must not cite a key that is
missing from ``referencias.bib``, and no entry may be left uncited (a sign that a
reference was dropped from the text during an edit).

Usage::

    python articles/pfc/tools/check_pfc_citations.py \
        --tex articles/pfc/artigo.tex --bib articles/pfc/referencias.bib
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_CITE = re.compile(
    r"\\(?:cite|Cite|textcite|Textcite|citeonline|parencite|autocite|"
    r"citeauthor|citeyear|footcite)\*?(?:\[[^\]]*\])?\{([^}]*)\}"
)
_ENTRY = re.compile(r"^@\w+\{([^,]+),", re.MULTILINE)


def main(argv: list[str] | None = None) -> int:
    """Run the citation cross-check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=Path("articles/pfc/artigo.tex"))
    parser.add_argument("--bib", type=Path, default=Path("articles/pfc/referencias.bib"))
    args = parser.parse_args(argv)

    tex = args.tex.read_text(encoding="utf-8")
    bib = args.bib.read_text(encoding="utf-8")

    cited: set[str] = set()
    for match in _CITE.finditer(tex):
        for key in match.group(1).split(","):
            key = key.strip()
            if key:
                cited.add(key)
    entries = set(_ENTRY.findall(bib))

    problems: list[str] = [
        f"citation {key!r} has no bibliography entry" for key in sorted(cited - entries)
    ]
    problems.extend(f"bibliography entry {key!r} is never cited" for key in sorted(entries - cited))

    print(f"cited keys: {len(cited)}")
    print(f"bibliography entries: {len(entries)}")
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print("every citation resolves and every entry is cited")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
