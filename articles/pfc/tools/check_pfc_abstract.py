#!/usr/bin/env python3
"""Check that the PFC abstract is not truncated relative to the resumo.

The abstract and the resumo must say the same things in the two languages.  A
single unescaped ``%`` in the abstract silently comments out the rest of the
line, truncating the abstract while LaTeX still compiles.  This check extracts
both blocks from the PDF text and fails when the abstract does not end with the
TRL sentence or when the two blocks do not have the same number of sentences.

Usage::

    python articles/pfc/tools/check_pfc_abstract.py --pdf articles/pfc/artigo.pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

_END = r"laboratory validation\.\s*$"
_SENTENCE_END = re.compile(r"[.!?]\s+[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ]")


def _pdf_text(pdf: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        raise SystemExit("pdftotext not found")
    result = subprocess.run(  # noqa: S603
        [pdftotext, "-layout", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


_FOOTER = re.compile(
    r"^(?:\s*\d+\s*|"
    r"\s*Faculdade Engenheiro Salvador Arena.*|"
    r"\s*Bernardo do Campo - SP.*|"
    r"\s*Curso Superior de Bacharelado.*|"
    r"\s*1º a 4 de dezembro de 2026\s*|"
    r"\s*V-05\s*)$"
)


def _clean(text: str) -> str:
    """Drop the running page footer that may fall inside a block."""
    lines = [line for line in text.splitlines() if not _FOOTER.match(line)]
    return "\n".join(lines)


def _block(text: str, start: str, stop: str) -> str:
    """Return the text between the ``start`` heading and the ``stop`` heading."""
    begin = text.find(start)
    if begin == -1:
        raise SystemExit(f"heading {start!r} not found in the PDF")
    end = text.find(stop, begin + len(start))
    if end == -1:
        raise SystemExit(f"heading {stop!r} not found after {start!r}")
    return _clean(text[begin + len(start) : end])


def _sentences(text: str) -> int:
    """Count sentences by the number of sentence-ending punctuation marks.

    Decimal separators and thousands separators never follow a period with
    whitespace and an uppercase letter, so counting ``. `` boundaries that open a
    capitalised word, plus one for the final sentence, matches the real sentence
    count of the resumo and the abstract.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    return len(_SENTENCE_END.findall(flat)) + 1


def main(argv: list[str] | None = None) -> int:
    """Run the abstract check against the resumo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("articles/pfc/artigo.pdf"))
    args = parser.parse_args(argv)

    text = _pdf_text(args.pdf)
    resumo = _block(text, "Resumo", "Palavras-chave")
    abstract = _block(text, "Abstract", "Keywords:")

    abstract_end = re.sub(r"\s+", " ", abstract).strip()
    problems: list[str] = []
    if not re.search(_END, abstract_end, flags=re.IGNORECASE):
        problems.append(
            "the abstract does not end with the TRL sentence "
            f"(last 80 chars: {abstract_end[-80:]!r})"
        )

    resumo_n = _sentences(resumo)
    abstract_n = _sentences(abstract)
    if resumo_n != abstract_n:
        problems.append(
            f"sentence count mismatch: resumo has {resumo_n}, abstract has {abstract_n}"
        )

    print(f"resumo sentences: {resumo_n}")
    print(f"abstract sentences: {abstract_n}")
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print("abstract ends with the TRL sentence and matches the resumo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
