"""Minimal FTT number audit: only C8, with Portuguese decimal commas.

The full JCIS audit assumes English section titles, English figure text and
JCIS table labels.  The FTT uses Portuguese and ABNT, so this module keeps
only the check that matters for the central results: every number cited in
the text must match a value produced by :mod:`chaotic_pfc.paper.numbers`.

Numbers may use a comma as the decimal separator and a dot as the thousands
separator: ``9,075`` matches ``9.075`` and ``12.000`` matches ``12000``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

from chaotic_pfc._rounding import round_decimal
from chaotic_pfc.paper.audit import _paper_number_values, _strip_comments
from chaotic_pfc.paper.numbers import compute

DEFAULT_SECTIONS = ("Resultados e discussão", "Considerações finais")
_SECTION_COMMAND = r"\\(?:section|subsection)\{"
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:\.\d{3})+|\d+(?:\.\d+)?)(?:,\d+)?")
_IGNORES = {
    "10.5281": "DOI prefix of the archived dataset",
    "22740317": "DOI suffix of the archived dataset",
    "2026": "year in the figure or table source note",
}


def _parse_number(raw: str) -> Decimal:
    """Parse a Portuguese number, with comma decimal and dot thousands."""
    negative = raw.startswith("-")
    text = raw.lstrip("-")
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    value = Decimal(text)
    return -value if negative else value


def _decimal_places(raw: str) -> int:
    """Return the number of decimal places written in *raw*."""
    text = raw.lstrip("-")
    if "," in text:
        return len(text.split(",")[1])
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        return 0
    return len(text.split(".")[1]) if "." in text else 0


def _matches(raw: str, values: list[Decimal]) -> bool:
    target = _parse_number(raw)
    places = _decimal_places(raw)
    return any(Decimal(round_decimal(value, places)) == target for value in values)


def _strip_commands(body: str) -> str:
    body = re.sub(
        r"\\(?:cite|textcite|parencite|autocite|footcite)(?:\[[^\]]*\])?\{[^}]*\}",
        " ",
        body,
    )
    body = re.sub(r"\\(?:ref|eqref|label)(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\b10\.\d{4,9}/\S+", " ", body)
    body = body.replace("\\pm", " ")
    return body.replace("{,}", ",").replace("\\,", "").replace("~", " ")


def _section_body(clean: str, title: str, *, section: bool) -> tuple[int, str]:
    command = "section" if section else "subsection"
    match = re.search(r"\\" + command + r"\{" + re.escape(title) + r"\}", clean)
    if match is None:
        return -1, ""
    start = match.end()
    following_pattern = r"\\section\{" if section else _SECTION_COMMAND
    following = re.search(following_pattern, clean[start:])
    end = start + following.start() if following is not None else len(clean)
    return start, clean[start:end]


def check_text_numbers_ftt(
    tex_text: str,
    numbers: dict[str, Any],
    *,
    sections: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return the unmatched numbers, with section, line and token."""
    clean = _strip_comments(tex_text)
    known = _paper_number_values(numbers)
    bodies: list[tuple[str, int, str]] = []
    if sections is None:
        for title in DEFAULT_SECTIONS:
            start, body = _section_body(clean, title, section=True)
            if start >= 0:
                bodies.append((title, start, body))
    else:
        for title in sections:
            start, body = _section_body(clean, title, section=False)
            if start >= 0:
                bodies.append((title, start, body))

    findings: list[dict[str, Any]] = []
    for title, start, body in bodies:
        text = _strip_commands(body)
        for match in _NUMBER_RE.finditer(text):
            raw = match.group(0)
            if _matches(raw, known) or raw in _IGNORES:
                continue
            line = clean.count("\n", 0, start + match.start()) + 1
            findings.append({"section": title, "line": line, "number": raw})
    return findings


def _load_numbers(args: argparse.Namespace) -> dict[str, Any]:
    if args.numbers_json is not None:
        return cast(dict[str, Any], json.loads(Path(args.numbers_json).read_text(encoding="utf-8")))
    return compute(Path(args.sweep_dir), extras=True)


def main() -> int:
    """Run the minimal FTT number check and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=Path("articles/ftt/artigo.tex"))
    parser.add_argument("--sweep-dir", type=Path, default=Path("data/sweeps"))
    parser.add_argument("--numbers-json", type=Path, default=None)
    parser.add_argument(
        "--sections",
        default=None,
        help="Comma-separated subsection titles; default scans Results and Conclusions.",
    )
    args = parser.parse_args()
    sections = tuple(part.strip() for part in args.sections.split(",")) if args.sections else None
    numbers = _load_numbers(args)
    findings = check_text_numbers_ftt(
        Path(args.tex).read_text(encoding="utf-8"), numbers, sections=sections
    )
    scanned = ", ".join(sections) if sections else ", ".join(DEFAULT_SECTIONS)
    print(f"[C8-FTT] text numbers versus paper labels: {scanned}")
    print(f"  coverage: {len(findings)} unmatched")
    for finding in findings:
        print(
            f"  ERROR: line {finding['line']} [{finding['section']}] "
            f"number {finding['number']} matches no label"
        )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
