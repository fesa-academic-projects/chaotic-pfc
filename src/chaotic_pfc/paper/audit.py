#!/usr/bin/env python3
"""Deterministic consistency audit for the JCIS manuscript.

The audit cross-checks the manuscript sources against the artefacts that back
them. It never edits the paper and never guesses: every finding is the result
of an explicit assertion in the code below.

Usage::

    chaotic-pfc paper audit \
        --tex articles/jcis/article.tex \
        --bib articles/jcis/references.bib \
        --figures figures/ \
        [--log articles/jcis/JCIS.log] [--blg articles/jcis/JCIS.blg] [--json out.json]

Only the Python standard library is used, plus the project's own
``chaotic_pfc.config`` for check C7 and the shared rounding helper ``pct`` from
:mod:`chaotic_pfc.paper.numbers` (check C6). The process exits with status 1
when at least one ERROR is reported and with status 0 otherwise; WARN never
fails the build.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import traceback
import unicodedata
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction
from importlib import resources
from pathlib import Path
from typing import Any

from chaotic_pfc._rounding import pct, round_decimal

# ``pct`` (the shared rounding rule) is imported from
# :mod:`chaotic_pfc.paper.numbers` above, so the article, the audit and the
# numbers tool agree on the half-way cases (e.g. 434/4000 = 10.85% -> 10.9%).

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Portuguese terms that must not appear in figures submitted to JCIS, which
# requires English artwork. Comparison is accent-insensitive, see
# _normalise_text().
PORTUGUESE_TERMS = (
    "Órbita",
    "Densidade",
    "Número",
    "caótica",
    "periódica",
    "limitada",
    "Configurações",
    "Caos",
    "Concordância",
)

# Entries listed here are exempt from the "every reference needs a DOI" rule
# (check C2). The list ships as package data (``paper/doi_whitelist.txt``) and
# is read with :mod:`importlib.resources` (see :func:`_load_whitelist`).

CHECK_ORDER = ("IN", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")

CHECK_TITLES = {
    "IN": "input files",
    "C1": "citation keys",
    "C2": "DOI in references",
    "C3": "document structure",
    "C4": "compilation log",
    "C5": "figure language",
    "C6": "table identities",
    "C7": "article constants versus config",
    "C8": "text numbers versus paper numbers",
    "C9": "methodology and final remarks numbers",
}

# LaTeX log lines treated as fatal.
_LOG_ERROR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Citation [`'\"](?P<key>[^'\"]+)['\"][^\n]*?undefined"), "undefined citation"),
    (re.compile(r"Reference [`'\"](?P<key>[^'\"]+)['\"][^\n]*?undefined"), "undefined reference"),
    (re.compile(r"Undefined control sequence"), "undefined control sequence"),
    (re.compile(r"I couldn't open database file"), "missing bibliography database"),
    (re.compile(r"Missing \$ inserted"), "missing math shift"),
    (re.compile(r"Missing [{}] inserted"), "missing brace"),
    (re.compile(r"I was expecting a `,' or a `}'"), "malformed bib entry"),
)

# LaTeX log lines treated as warnings.
_LOG_WARN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Missing character"), "missing character"),
    (re.compile(r"^Missing\b"), "missing material"),
    (re.compile(r"Repeated entry"), "repeated bib entry"),
)

_LOG_OVERFULL_RE = re.compile(r"^(?P<kind>Overfull|Underfull) \\[hv]box \((?P<amount>[0-9.]+)pt")

_BIB_ENTRY_RE = re.compile(r"@(?P<type>[A-Za-z]+)\s*(?P<open>[{(])")
_BIB_FIELD_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_SKIPPED_BIB_TYPES = frozenset({"comment", "preamble", "string"})

_CITE_RE = re.compile(r"\\(?P<cmd>[Cc]ite[A-Za-z]*)\*?\s*(?:\[[^\]]*\]\s*)*\{(?P<keys>[^}]*)\}")
_LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
_REF_RE = re.compile(r"\\(?:eqref|ref|subref)\s*\{([^}]*)\}")
_GRAPHICS_RE = re.compile(r"\\includegraphics\s*\*?(?:\s*\[[^\]]*\])*\s*\{([^}]*)\}")
_INCLUDESVG_RE = re.compile(r"\\includesvg\s*\*?(?:\s*\[[^\]]*\])*\s*\{([^}]*)\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]*)\}")
_BIBLIOGRAPHY_RE = re.compile(r"\\bibliography\s*\{([^}]*)\}")

_GRAPHICS_SUFFIXES = (".png", ".pdf", ".jpg", ".jpeg", ".svg")


@dataclass
class Finding:
    """A single audit result."""

    level: str
    check: str
    message: str
    line: int | None = None
    file: str | None = None


@dataclass
class CheckResult:
    """The findings of one check, a coverage line, and non-finding details."""

    findings: list[Finding]
    coverage: str
    details: list[str] = field(default_factory=list)


@dataclass
class BibEntry:
    """One parsed bibliography entry."""

    type: str
    key: str
    fields: dict[str, str]
    line: int


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    r"""Blank out LaTeX/BibTeX percent comments while preserving offsets.

    An escaped percent (``\\%``) is kept. Newlines are preserved so that
    character offsets still map to line numbers.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        char = text[i]
        if char == "\\" and i + 1 < n:
            out.append(char)
            out.append(text[i + 1])
            i += 2
            continue
        if char == "%":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _read_braced(text: str, start: int) -> tuple[str, int]:
    """Return the content of the ``{...}`` group at *start* and its end index."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return text[start + 1 :], n


def _find_braced_commands(text: str, command: str) -> list[tuple[str, int]]:
    r"""Find every ``\\command{...}`` and return (content, position) pairs.

    An optional ``[...]`` argument between the command and the mandatory
    braces is skipped, so ``\\title[short]{Long}`` yields ``Long``.
    """
    results: list[tuple[str, int]] = []
    pattern = re.compile(
        r"\\" + re.escape(command) + r"(?![A-Za-z])\s*(?:\*)?\s*(?:\[[^\]]*\]\s*)*"
    )
    for match in pattern.finditer(text):
        j = match.end()
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        if j < len(text) and text[j] == "{":
            content, _ = _read_braced(text, j)
            results.append((content, match.start()))
    return results


def _normalise_text(text: str) -> str:
    """Lowercase *text* and strip XML entities and combining accents."""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.lower()


def _extract_path_commands(text: str) -> list[tuple[str, str, int]]:
    r"""Return (kind, raw_path, line) for every path-loading command.

    Kinds are ``includegraphics``, ``includesvg``, ``input`` (for
    ``\\input``/``\\include``) and ``bibliography``.
    """
    clean = _strip_comments(text)
    commands: list[tuple[str, str, int]] = []
    for kind, pattern in (
        ("includegraphics", _GRAPHICS_RE),
        ("includesvg", _INCLUDESVG_RE),
        ("input", _INPUT_RE),
        ("bibliography", _BIBLIOGRAPHY_RE),
    ):
        for match in pattern.finditer(clean):
            commands.append((kind, match.group(1).strip(), _line_of(clean, match.start())))
    return commands


def _resolve_path(tex_dir: Path, raw: str, suffixes: tuple[str, ...]) -> Path | None:
    """Resolve *raw* relative to *tex_dir*, trying *suffixes* when missing."""
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = tex_dir / candidate
    if candidate.suffix:
        return candidate if candidate.is_file() else None
    for suffix in suffixes:
        trial = Path(str(candidate) + suffix)
        if trial.is_file():
            return trial
    return None


# ---------------------------------------------------------------------------
# Bibliography parsing
# ---------------------------------------------------------------------------


def _read_bib_value(text: str, i: int) -> tuple[str, int]:
    n = len(text)
    if i < n and text[i] == "{":
        depth = 0
        j = i
        while j < n:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i + 1 : j].strip(), j + 1
            j += 1
        return text[i + 1 :].strip(), n
    if i < n and text[i] == '"':
        j = i + 1
        while j < n and text[j] != '"':
            j += 1
        return text[i + 1 : j].strip(), min(j + 1, n)
    j = i
    while j < n and text[j] != ",":
        j += 1
    return text[i:j].strip(), j


def _iter_bib_fields(text: str) -> Iterator[tuple[str, str]]:
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        match = _BIB_FIELD_NAME_RE.match(text, i)
        if match is None:
            i += 1
            continue
        name = match.group(0)
        i = match.end()
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n or text[i] != "=":
            continue
        i += 1
        while i < n and text[i] in " \t\r\n":
            i += 1
        value, i = _read_bib_value(text, i)
        yield name, value


def _parse_bib_entries(text: str) -> list[BibEntry]:
    entries: list[BibEntry] = []
    i = 0
    n = len(text)
    while True:
        match = _BIB_ENTRY_RE.search(text, i)
        if match is None:
            break
        etype = match.group("type").lower()
        opener = match.group("open")
        closer = "}" if opener == "{" else ")"
        depth = 1
        j = match.end()
        while j < n and depth > 0:
            if text[j] == opener:
                depth += 1
            elif text[j] == closer:
                depth -= 1
            j += 1
        body = text[match.end() : j - 1] if depth == 0 else text[match.end() :]
        i = j
        if etype in _SKIPPED_BIB_TYPES:
            continue
        key_match = re.match(r"\s*([^,\s]+)\s*,?", body)
        if key_match is None:
            continue
        fields = {name.lower(): value for name, value in _iter_bib_fields(body[key_match.end() :])}
        entries.append(BibEntry(etype, key_match.group(1), fields, _line_of(text, match.start())))
    return entries


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_citation_keys(tex_text: str, bib_text: str) -> CheckResult:
    """C1: cited keys must exist, defined keys must be cited, keys must be unique."""
    findings: list[Finding] = []
    clean_tex = _strip_comments(tex_text)
    entries = _parse_bib_entries(_strip_comments(bib_text))
    defined: set[str] = set()
    seen: set[str] = set()

    for entry in entries:
        if entry.key in seen:
            findings.append(
                Finding("WARN", "C1", f"duplicate bibliography key '{entry.key}'", entry.line)
            )
        seen.add(entry.key)
        defined.add(entry.key)

    cited: dict[str, int] = {}
    cite_sites = 0
    for match in _CITE_RE.finditer(clean_tex):
        cite_sites += 1
        line = _line_of(clean_tex, match.start())
        for raw_key in match.group("keys").split(","):
            key = raw_key.strip()
            if key:
                cited.setdefault(key, line)

    for key, line in cited.items():
        if key not in defined:
            findings.append(
                Finding(
                    "ERROR", "C1", f"\\cite key '{key}' is not defined in the bibliography", line
                )
            )
    for entry in entries:
        if entry.key not in cited:
            findings.append(
                Finding("WARN", "C1", f"bibliography key '{entry.key}' is never cited", entry.line)
            )
    coverage = f"parsed {len(entries)} bib entries, found {cite_sites} cite sites"
    return CheckResult(findings, coverage)


def check_dois(bib_text: str, whitelist: frozenset[str]) -> CheckResult:
    """C2: every bibliography entry needs a non-empty DOI unless whitelisted."""
    findings: list[Finding] = []
    entries = _parse_bib_entries(_strip_comments(bib_text))
    for entry in entries:
        if entry.fields.get("doi", "").strip() or entry.key in whitelist:
            continue
        findings.append(
            Finding("ERROR", "C2", f"entry '{entry.key}' has no 'doi' field", entry.line)
        )
    coverage = f"checked {len(entries)} entries, {len(whitelist)} whitelisted"
    return CheckResult(findings, coverage)


def _check_one_title(clean: str, findings: list[Finding]) -> int:
    """Check that the manuscript has exactly one non-empty title."""
    maketitle = clean.find("\\maketitle")
    title_region = clean[:maketitle] if maketitle != -1 else clean
    titles = [
        content for content, _ in _find_braced_commands(title_region, "title") if content.strip()
    ]
    if len(titles) != 1:
        findings.append(
            Finding("ERROR", "C3", f"expected exactly one non-empty \\title, found {len(titles)}")
        )
    return len(titles)


def _check_labels_and_refs(clean: str, findings: list[Finding]) -> tuple[int, int]:
    """Check undefined references and unreferenced labels."""
    labels = {m.group(1).strip() for m in _LABEL_RE.finditer(clean) if m.group(1).strip()}
    refs: dict[str, int] = {}
    for match in _REF_RE.finditer(clean):
        key = match.group(1).strip()
        if key:
            refs.setdefault(key, _line_of(clean, match.start()))
    for key, line in refs.items():
        if key not in labels:
            findings.append(Finding("ERROR", "C3", f"\\ref to undefined label '{key}'", line))
    for label in sorted(labels):
        if label not in refs:
            findings.append(Finding("WARN", "C3", f"label '{label}' is never referenced"))
    return len(labels), len(refs)


def _collect_path_targets(tex_text: str) -> list[tuple[str, str, int]]:
    """Expand path commands into ``(kind, name, line)`` targets."""
    targets: list[tuple[str, str, int]] = []
    for kind, raw, line in _extract_path_commands(tex_text):
        if kind == "bibliography":
            names = [name.strip() for name in raw.split(",") if name.strip()]
        else:
            names = [raw] if raw else []
        for name in names:
            targets.append((kind, name, line))
    return targets


def _path_suffixes(kind: str) -> tuple[str, ...]:
    """Return the accepted file suffixes for a path command kind."""
    if kind in ("includegraphics", "includesvg"):
        return _GRAPHICS_SUFFIXES
    if kind == "bibliography":
        return (".bib",)
    return (".tex",)


def _check_paths(
    tex_dir: Path, targets: list[tuple[str, str, int]], findings: list[Finding]
) -> int:
    """Resolve every path target and report the ones that do not resolve."""
    resolved = 0
    for kind, name, line in targets:
        if _resolve_path(tex_dir, name, _path_suffixes(kind)) is not None:
            resolved += 1
        else:
            findings.append(
                Finding("ERROR", "C3", f"\\{kind} path '{name}' does not resolve", line)
            )
    return resolved


def check_structure(tex_text: str, tex_dir: Path) -> CheckResult:
    """C3: title count, undefined references, unused labels, resolvable paths."""
    findings: list[Finding] = []
    clean = _strip_comments(tex_text)
    titles = _check_one_title(clean, findings)
    labels, refs = _check_labels_and_refs(clean, findings)
    targets = _collect_path_targets(tex_text)
    resolved = _check_paths(tex_dir, targets, findings)
    coverage = (
        f"{titles} titles, {labels} labels, {refs} refs, {resolved}/{len(targets)} paths resolved"
    )
    return CheckResult(findings, coverage)


def check_log(log_texts: list[tuple[str, str]]) -> CheckResult:
    """C4: scan LaTeX and BibTeX logs for undefined names and box warnings."""
    findings: list[Finding] = []
    box_warnings: list[tuple[float, str, str, str]] = []
    lines_seen = 0
    for name, text in log_texts:
        for lineno, line in enumerate(text.splitlines(), start=1):
            lines_seen += 1
            handled = False
            for pattern, description in _LOG_ERROR_PATTERNS:
                match = pattern.search(line)
                if match:
                    key = match.groupdict().get("key")
                    suffix = f": '{key}'" if key else ""
                    findings.append(
                        Finding("ERROR", "C4", f"{description}{suffix} in {name}:{lineno}")
                    )
                    handled = True
                    break
            if handled:
                continue
            overfull = _LOG_OVERFULL_RE.search(line)
            if overfull:
                box_warnings.append(
                    (
                        float(overfull.group("amount")),
                        overfull.group("kind"),
                        f"{name}:{lineno}",
                        line.strip(),
                    )
                )
                continue
            for pattern, description in _LOG_WARN_PATTERNS:
                if pattern.search(line):
                    findings.append(Finding("WARN", "C4", f"{description} in {name}:{lineno}"))
                    break
    if box_warnings:
        counts: dict[str, int] = {}
        for _, kind, _, _ in box_warnings:
            counts[kind] = counts.get(kind, 0) + 1
        summary = ", ".join(f"{counts[kind]} {kind.lower()}" for kind in sorted(counts))
        findings.append(Finding("WARN", "C4", f"box warnings: {summary}"))
        for amount, kind, where, raw in sorted(box_warnings, key=lambda item: -item[0])[:3]:
            findings.append(
                Finding("WARN", "C4", f"worst {kind.lower()} ({amount}pt) at {where}: {raw[:120]}")
            )
    coverage = f"scanned {lines_seen} log lines from {len(log_texts)} file(s)"
    return CheckResult(findings, coverage)


def _scan_terms(path: Path) -> list[str]:
    """Return the Portuguese terms present in *path* (accent-insensitive)."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    haystack = _normalise_text(content)
    return [term for term in PORTUGUESE_TERMS if _normalise_text(term) in haystack]


def check_figure_language(
    tex_text: str,
    tex_dir: Path,
    figures_dir: Path,
    *,
    all_figures: bool,
) -> CheckResult:
    r"""C5: Portuguese terms in the figures the manuscript inserts.

    Both ``\\includegraphics`` and ``\\includesvg`` inclusions are checked.
    Raster inclusions are verified through a sibling vector source
    when one exists, otherwise reported as not automatically verifiable.
    ``all_figures`` additionally scans every SVG under ``figures_dir``.
    """
    findings: list[Finding] = []
    verified = 0
    unverifiable = 0

    for kind, raw, line in _extract_path_commands(tex_text):
        if kind not in ("includegraphics", "includesvg"):
            continue
        target = _resolve_path(tex_dir, raw, _GRAPHICS_SUFFIXES)
        if target is None:
            continue  # already reported by C3
        if target.suffix.lower() == ".svg":
            source: Path | None = target
        else:
            sibling = target.with_suffix(".svg")
            source = sibling if sibling.is_file() else None
        if source is None:
            unverifiable += 1
            findings.append(
                Finding(
                    "WARN",
                    "C5",
                    f"language not automatically verifiable for '{raw}' (raster, no vector source)",
                    line,
                )
            )
            continue
        verified += 1
        matched = _scan_terms(source)
        if matched:
            findings.append(
                Finding(
                    "ERROR",
                    "C5",
                    f"Portuguese terms found: {', '.join(matched)}",
                    file=str(source),
                )
            )

    coverage = f"verified {verified} vector sources, {unverifiable} raster without source"
    if all_figures:
        if not figures_dir.is_dir():
            findings.append(Finding("WARN", "C5", f"figures directory not found: {figures_dir}"))
            coverage += f", {figures_dir} not found"
        else:
            scanned = 0
            flagged = 0
            for svg in sorted(figures_dir.rglob("*.svg")):
                scanned += 1
                matched = _scan_terms(svg)
                if matched:
                    flagged += 1
                    findings.append(
                        Finding(
                            "ERROR",
                            "C5",
                            f"Portuguese terms found: {', '.join(matched)}",
                            file=str(svg),
                        )
                    )
            coverage += f", scanned {scanned} SVGs under {figures_dir} ({flagged} flagged)"
    return CheckResult(findings, coverage)


# ---------------------------------------------------------------------------
# C6: identities inside the result tables
# ---------------------------------------------------------------------------

# Grid size per filter type, from subsection sub:grid (4000 for lowpass and
# bandpass, 2000 for highpass and bandstop).
_GRID_SIZE = {"lowpass": 4000, "bandpass": 4000, "highpass": 2000, "bandstop": 2000}
_TABLE_RULES_RE = re.compile(
    r"\\(?:top|mid|bottom)rule\b|\\hline\b|\\cmidrule(?:\[[^\]]*\])?\{[^}]*\}"
)


def _extract_tabular(clean_tex: str, label: str) -> str | None:
    """Return the ``tabular`` body of the float carrying *label*."""
    anchor = clean_tex.find("\\label{" + label + "}")
    if anchor == -1:
        return None
    start = clean_tex.find("\\begin{tabular}", anchor)
    if start == -1:
        return None
    end = clean_tex.find("\\end{tabular}", start)
    if end == -1:
        return None
    return clean_tex[start + len("\\begin{tabular}") : end]


def _clean_cell(cell: str) -> str:
    text = cell.strip()
    text = text.replace("\\,", " ").replace("\\;", " ")
    text = text.replace("\\%", "%").replace("~", " ")
    text = text.replace("$", "").replace("{", "").replace("}", "")
    text = text.replace("--", "-").replace("\\", "")
    return " ".join(text.split())


def _first_float(cell: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", cell)
    return float(match.group(0)) if match else None


def _parse_ci(cell: str) -> tuple[float, float] | None:
    numbers = re.findall(r"-?\d+\.\d+", cell)
    if len(numbers) < 2:
        return None
    return float(numbers[0]), float(numbers[1])


def _data_chunks(tabular: str) -> list[str]:
    cleaned = _TABLE_RULES_RE.sub("", tabular)
    return [chunk.strip() for chunk in cleaned.split(r"\\") if chunk.strip()]


def _parse_best_rows(tabular: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Legacy parser kept for the sweep report, which still reads old tables."""
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    current_filter = ""
    for chunk in _data_chunks(tabular):
        cells = [_clean_cell(cell) for cell in chunk.split("&")]
        if len(cells) != 8:
            continue
        nc = _first_float(cells[2])
        if nc is None:
            continue  # header row
        current_filter = cells[0] or current_filter
        ci = _parse_ci(cells[7])
        rho_fin = _first_float(cells[3].replace("%", ""))
        rho_abs = _first_float(cells[4].replace("%", ""))
        lam = _first_float(cells[5])
        sigma = _first_float(cells[6])
        if None in (rho_fin, rho_abs, lam, sigma, ci) or not current_filter:
            warnings.append(f"unparsed tab:best row: {' '.join(chunk.split())[:90]}")
            continue
        rows.append(
            {
                "filter": current_filter.lower(),
                "window": cells[1],
                "nc": int(nc),
                "rho_cond": rho_fin,
                "rho_abs": rho_abs,
                "lambda": lam,
                "sigma": sigma,
                "ci": ci,
            }
        )
    return rows, warnings


def _parse_ranking_rows(tabular: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse the eight columns of the current Table II."""
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for chunk in _data_chunks(tabular):
        cells = [_clean_cell(cell) for cell in chunk.split("&")]
        if len(cells) != 8:
            continue
        rank = _first_float(cells[0])
        if rank is None:
            continue  # header row
        nc = _first_float(cells[3])
        rho_abs = _first_float(cells[4].replace("%", ""))
        rho_cond = _first_float(cells[5].replace("%", ""))
        mean = _first_float(cells[6])
        sigma = _first_float(cells[7])
        if nc is None or rho_abs is None or rho_cond is None or mean is None or sigma is None:
            warnings.append(f"unparsed tab:ranking row: {' '.join(chunk.split())[:90]}")
            continue
        rows.append(
            {
                "rank": int(rank),
                "filter": cells[1],
                "filter_key": cells[1].lower(),
                "window": cells[2],
                "nc": int(nc),
                "rho_abs": rho_abs,
                "rho_cond": rho_cond,
                "mean": mean,
                "sigma": sigma,
            }
        )
    return rows, warnings


def check_tables(tex_text: str) -> CheckResult:
    """C6: Table II rho_abs identity and rank ordering.

    R2 was removed because the current table prints rho_cond but not N_b or
    the implied divergence bounds. R3 and R4 were removed because the
    bootstrap CI and the separate tab:best table left the article.
    """
    clean = _strip_comments(tex_text)
    rank_tab = _extract_tabular(clean, "tab:ranking")
    if rank_tab is None:
        return CheckResult([Finding("WARN", "C6", "table(s) not found: tab:ranking")], "not found")

    rows, parse_warnings = _parse_ranking_rows(rank_tab)
    findings: list[Finding] = [Finding("WARN", "C6", warning) for warning in parse_warnings]
    details: list[str] = []

    # R1: rho_abs = N_c / N_grid, rounded to 0.1% with the shared rule.
    for row in rows:
        grid = _GRID_SIZE.get(row["filter_key"])
        if grid is None:
            findings.append(Finding("WARN", "C6", f"R1 unknown filter type '{row['filter_key']}'"))
            continue
        expected = float(pct(row["nc"], grid, 1))
        if abs(expected - row["rho_abs"]) > 1e-9:
            findings.append(
                Finding(
                    "ERROR",
                    "C6",
                    f"R1 {row['filter']}/{row['window']}: rho_abs printed "
                    f"{row['rho_abs']}%, computed {expected}%",
                )
            )

    # Rank order: rho_abs descending, then display filter, then display window.
    # This is the tie-break used by tools/review/paper_numbers.py.
    ranks = [row["rank"] for row in rows]
    if ranks != list(range(1, len(rows) + 1)):
        findings.append(
            Finding(
                "ERROR",
                "C6",
                f"rank column is not 1..{len(rows)}: {ranks}",
            )
        )
    if all(row["filter_key"] in _GRID_SIZE for row in rows):
        ordered = sorted(
            rows,
            key=lambda row: (
                -Fraction(row["nc"], _GRID_SIZE[row["filter_key"]]),
                row["filter"],
                row["window"],
            ),
        )
        for position, row in enumerate(ordered, start=1):
            if row["rank"] != position:
                findings.append(
                    Finding(
                        "ERROR",
                        "C6",
                        f"rank order mismatch at position {position}: rank {row['rank']} "
                        f"({row['filter']}/{row['window']}, rho_abs={row['rho_abs']}%)",
                    )
                )
    else:
        details.append("rank order skipped because a filter type is unknown")

    details.append(
        f"checked R1 and rank order for {len(rows)} rows; tie-break: rho_abs desc, filter, window"
    )
    coverage = f"parsed {len(rows)} rows from tab:ranking"
    return CheckResult(findings, coverage, details)


# ---------------------------------------------------------------------------
# C7: constants asserted in the article versus the package configuration
# ---------------------------------------------------------------------------

# (subsection, quantity, article value, config path, searched names).
# config path None means: no constant with an obvious name, emit WARN and say
# which names were searched. Values come from sub:grid, sub:ensemble, sub:stats.
CONFIG_EXPECTATIONS: tuple[tuple[str, str, float, tuple[str, ...] | None, tuple[str, ...]], ...] = (
    ("sub:grid", "Hénon alpha", 1.4, ("comm", "henon", "alpha"), ()),
    ("sub:grid", "Hénon beta", 0.3, ("comm", "henon", "beta"), ()),
    ("sub:ensemble", "burn-in iterations", 500.0, ("sweep", "n_discard"), ()),
    ("sub:ensemble", "accumulation iterations", 3000.0, ("sweep", "n_map"), ()),
    ("sub:ensemble", "initial conditions per point", 25.0, ("sweep", "n_initial"), ()),
    ("sub:grid", "normalised cutoff_grid", 100.0, ("sweep", "n_cutoffs"), ()),
    (
        "sub:grid",
        "maximum filter order N_z",
        40.0,
        ("sweep", "n_z_max"),
        (),
    ),
    ("sub:grid", "bandwidth Delta omega", 0.05, ("sweep", "bandwidth"), ()),
    ("sub:ensemble", "seed", 42.0, ("seed",), ()),
    # The article no longer asserts a divergence threshold: the sweep kernel
    # flags a cell as divergent on non-finite state detection (NaN/Inf), so
    # there is no X_max constant to locate and the check is omitted here.
    ("sub:ensemble", "initial-condition cube edge", 0.1, ("lyapunov", "perturbation"), ()),
    ("sub:stats", "bootstrap resamples", 1000.0, ("sweep", "n_bootstrap"), ()),
)

# Constants that live in ``chaotic_pfc.paper.numbers`` rather than in the
# experiment config: result-analysis thresholds, review-sample sizes and
# derived grid counts.
CONSTANT_EXPECTATIONS: tuple[tuple[str, str, float, str], ...] = (
    ("sub:grid", "reference sphere radius", 0.01, "REFERENCE_SPHERE_RADIUS"),
    ("sub:maps", "DC-gain threshold", 0.1, "LOW_GAIN"),
    ("sub:stats", "long-horizon points per type", 400.0, "REVIEW_N_PER_TYPE"),
    ("sub:stats", "locality points", 200.0, "REVIEW_N_POINTS"),
    ("sub:stats", "locality range", 1.5, "REVIEW_RANGE"),
    ("sub:grid", "number of sweeps", 184.0, "N_SWEEPS"),
    ("sub:grid", "odd-order sweeps", 92.0, "ODD_SWEEPS"),
    ("sub:grid", "fixed configurations", 24.0, "FIXED_CONFIGS"),
    ("sub:grid", "Kaiser configurations", 160.0, "KAISER_CONFIGS"),
    ("sub:grid", "Kaiser beta values", 40.0, "N_KAISER_BETAS"),
    ("sub:grid", "total grid points", 552000.0, "TOTAL_POINTS"),
)


def check_config() -> CheckResult:
    """C7: compare the constants asserted in the article with the config."""
    findings: list[Finding] = []
    details: list[str] = []
    try:
        import chaotic_pfc.config as config_module
    except Exception as exc:
        return CheckResult(
            [Finding("WARN", "C7", f"could not import chaotic_pfc.config: {exc}")], "import failed"
        )
    config = config_module.DEFAULT_CONFIG
    checked = 0
    for subsection, quantity, expected, path, searched in CONFIG_EXPECTATIONS:
        if path is None:
            findings.append(
                Finding(
                    "WARN",
                    "C7",
                    f"{quantity} ({subsection}): no obvious constant, searched {', '.join(searched)}",
                )
            )
            continue
        value: Any = config
        for attr in path:
            value = getattr(value, attr, None)
            if value is None:
                break
        if value is None:
            findings.append(
                Finding("WARN", "C7", f"{quantity} ({subsection}): {'.'.join(path)} not found")
            )
            continue
        checked += 1
        if abs(float(value) - expected) > 1e-12:
            findings.append(
                Finding(
                    "ERROR",
                    "C7",
                    f"{quantity} ({subsection}): article {expected} vs config {value}",
                )
            )
        else:
            details.append(f"{quantity} ({subsection}): {value} matches the article")
    numbers_module: Any = None
    try:
        from chaotic_pfc.paper import numbers as numbers_module
    except Exception as exc:
        findings.append(Finding("WARN", "C7", f"could not import paper.numbers: {exc}"))
        numbers_module = None
    if numbers_module is not None:
        for subsection, quantity, expected, attribute in CONSTANT_EXPECTATIONS:
            value = getattr(numbers_module, attribute, None)
            if value is None:
                findings.append(
                    Finding("WARN", "C7", f"{quantity} ({subsection}): {attribute} not found")
                )
                continue
            checked += 1
            if abs(float(value) - expected) > 1e-12:
                findings.append(
                    Finding(
                        "ERROR",
                        "C7",
                        f"{quantity} ({subsection}): article {expected} vs {attribute} {value}",
                    )
                )
            else:
                details.append(f"{quantity} ({subsection}): {value} matches the article")
    total = len(CONFIG_EXPECTATIONS) + len(CONSTANT_EXPECTATIONS)
    coverage = f"located {checked}/{total} constants"
    return CheckResult(findings, coverage, details)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# C8: numbers cited in the text versus the paper-numbers labels
# ---------------------------------------------------------------------------

# Sections whose prose cites manuscript results.
_TEXT_NUMBER_SECTIONS = ("Results and Discussion", "Final Remarks")

# Tokens that are deliberately not tied to a ``paper numbers`` label, with the
# reason. Everything else that does not match a label is an ERROR, so the text
# cannot drift from ``paper numbers`` silently.
_TEXT_NUMBER_IGNORES: dict[str, str] = {
    "498": "regeneration wall time (machine-specific; see data/sweeps/ENVIRONMENT.json)",
    "1.4": "Hénon parameter alpha (map constant, not a result)",
    "1.5": "figure layout length (\\vspace fraction)",
    "0.0167": "Bonferroni-adjusted Spearman p-value derived in the text",
    "0.94": "alternative Spearman coefficient discussed for the Kaiser windows",
    "957": "lower end of the seed N_c range, inside the SEED label list",
    "720": "number of permutations of the six windows (6!)",
    "8.3": "ratio between configurations, derived in the text",
    "4636": "bounded bandstop cells (TOT.bandstop.chaotic + non_chaotic)",
    "62000": "highpass grid points (sum of TOT.highpass.*)",
    "184000": "lowpass grid points (sum of TOT.lowpass.*)",
    "552000": "total grid points across the 184 sweeps (derived)",
    "12000": "cells of the four filter-type grids (4 x 3,000; design constant)",
    "10.5281": "DOI prefix of the archived dataset (bibliographic identifier)",
    "22740317": "DOI suffix of the archived dataset (bibliographic identifier)",
    "8550": "CPU model in the machine description",
}

# Context-bound exemptions. The token is ignored only in the named subsection;
# the same value elsewhere remains a normal C8 error.
_TEXT_NUMBER_SCOPED_IGNORES: dict[str, tuple[str, str]] = {
    "0.4192": (
        "Validation of the Estimator",
        "Sprott reference value for the unfiltered Hénon map",
    ),
    "0.125": (
        "Spectrum of the Generated Signals",
        "Figure 6 selection band lower edge",
    ),
    "0.875": (
        "Spectrum of the Generated Signals",
        "Figure 6 selection band upper edge",
    ),
    "0.48": (
        "Configurations With Largest Chaotic Coverage",
        "subfigure width fraction (0.48\\textwidth)",
    ),
}

# Context-bound exemptions tied to a figure label, independent of where the
# float is placed in the source. The token is ignored only inside the figure
# environment carrying the named label.
_TEXT_NUMBER_FIGURE_SCOPED_IGNORES: dict[str, tuple[str, str]] = {
    "0.125": ("fig:psd", "Figure 6 selection band lower edge"),
    "0.875": ("fig:psd", "Figure 6 selection band upper edge"),
}


def _numeric_scope(body: str, position: int) -> str:
    """Return the last section or subsection title before *position*."""
    title = ""
    for match in re.finditer(r"\\(?:section|subsection)\{([^}]*)\}", body[:position]):
        title = match.group(1)
    return title


def _figure_label_at(body: str, position: int) -> str | None:
    """Return the label of the figure environment containing *position*."""
    begin = body.rfind("\\begin{figure", 0, position)
    if begin == -1:
        return None
    end = body.find("\\end{figure", begin)
    if end == -1 or position > end:
        return None
    label = re.search(r"\\label\{([^}]*)\}", body[begin:end])
    return label.group(1) if label else None


def _paper_number_values(numbers: dict[str, Any]) -> list[Decimal]:
    """Every number that appears inside a ``paper numbers`` value."""
    values: list[Decimal] = []
    for value in numbers.values():
        text = str(value).replace("{,}", "").replace(",", "")
        for match in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
            try:
                values.append(Decimal(match))
            except ValueError:  # pragma: no cover - regex guarantees a decimal
                continue
    return values


def _round_half_up(value: Decimal, places: int) -> Decimal:
    return Decimal(round_decimal(value, places))


def _token_matches(token: str, values: list[Decimal]) -> bool:
    """Return whether the token is the half-up rounding of some label."""
    places = len(token.split(".")[1]) if "." in token else 0
    target = Decimal(token)
    return any(_round_half_up(value, places) == target for value in values)


def check_text_numbers(tex_text: str, numbers: dict[str, Any]) -> CheckResult:
    r"""Check that every cited text number maps to a ``paper numbers`` label.

    C8: the prose of the Results and the Final Remarks is scanned for numeric
    citations; a token is accepted when it equals (as a number, ignoring
    trailing zeros) one of the values inside the ``paper numbers`` mapping. A
    short, documented list of tokens that are not results (map/harness
    constants, figure-layout lengths, publication years, values derived inline)
    is exempted with a reason; anything else is an ERROR.
    """
    clean = _strip_comments(tex_text)
    start = -1
    for title in _TEXT_NUMBER_SECTIONS:
        pos = clean.find(f"\\section{{{title}}}")
        if pos != -1 and (start == -1 or pos < start):
            start = pos
    if start == -1:
        return CheckResult(
            [Finding("WARN", "C8", "Results/Final Remarks sections not found")],
            "sections not found",
        )
    end = clean.find("\\bibliographystyle", start)
    body = clean[start:] if end == -1 else clean[start:end]
    body = body.replace("{,}", "").replace("\\,", "").replace("~", " ")
    # Plain commas used as thousands separators are part of the number.
    body = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", body)
    # Citation keys such as Sprott2003 are not text numbers.
    body = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^}]*\}", " ", body)

    known = _paper_number_values(numbers)
    findings: list[Finding] = []
    matched: set[str] = set()
    ignored: dict[str, str] = {}
    for match in re.finditer(r"\d+(?:\.\d+)?", body):
        raw = match.group(0)
        token = raw
        if _token_matches(token, known):
            matched.add(token)
            continue
        reason = None
        scoped = _TEXT_NUMBER_SCOPED_IGNORES.get(token)
        if scoped is not None and _numeric_scope(body, match.start()) == scoped[0]:
            reason = scoped[1]
        if reason is None:
            figure_scoped = _TEXT_NUMBER_FIGURE_SCOPED_IGNORES.get(token)
            if (
                figure_scoped is not None
                and _figure_label_at(body, match.start()) == figure_scoped[0]
            ):
                reason = figure_scoped[1]
        if reason is None:
            reason = _TEXT_NUMBER_IGNORES.get(token)
        if reason is not None:
            ignored[token] = reason
            continue
        findings.append(
            Finding("ERROR", "C8", f"cited number {raw} matches no 'paper numbers' label")
        )
    coverage = (
        f"{len(matched)} distinct cited numbers match a label, "
        f"{len(ignored)} intentionally ignored, {len(findings)} unmatched"
    )
    details = [f"ignored {token}: {ignored[token]}" for token in sorted(ignored)]
    details.append("covered: " + " ".join(sorted(matched)))
    return CheckResult(findings, coverage, details)


_EXTENDED_SECTIONS = ("Methodology", "Final Remarks")

_EXTENDED_CONSTANTS: dict[str, str] = {
    "1.4": "comm.henon.alpha",
    "0.3": "comm.henon.beta",
    "0.05": "sweep.bandwidth",
    "0.1": "context-dependent: lyapunov.perturbation or LOW_GAIN",
    "25": "sweep.n_initial",
    "40": "sweep.n_z_max",
    "42": "seed",
    "100": "sweep.n_cutoffs",
    "500": "sweep.Nitera",
    "1000": "sweep.n_bootstrap",
}

_EXTENDED_IGNORES: dict[str, str] = {
    "1": "seed list 1 to 9",
    "3": "3 dB bandwidth unit",
    "9": "seed list 1 to 9",
    "720": "number of permutations of the six windows (6!)",
}


def _extended_body(tex_text: str) -> str:
    """Return the Methodology and Final Remarks prose with math removed."""
    clean = _strip_comments(tex_text)
    chunks: list[str] = []
    for title in _EXTENDED_SECTIONS:
        start = clean.find(f"\\section{{{title}}}")
        if start == -1:
            continue
        next_section = clean.find("\\section{", start + 1)
        end = next_section if next_section != -1 else clean.find("\\bibliographystyle", start)
        if end == -1:
            end = len(clean)
        chunk = clean[start:end]
        chunk = re.sub(
            r"\\begin\{(equation\*?|align\*?|algorithm)\}.*?\\end\{\1\}",
            " ",
            chunk,
            flags=re.DOTALL,
        )
        chunk = re.sub(r"\$[^$]*\$", " ", chunk)
        chunk = re.sub(r"\\\[.*?\\\]", " ", chunk, flags=re.DOTALL)
        chunks.append(chunk)
    body = "\n".join(chunks)
    body = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\\(?:ref|eqref|label)(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = body.replace("{,}", "").replace("\\,", "").replace("~", " ")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", body)


def check_text_numbers_extended(tex_text: str, numbers: dict[str, Any]) -> CheckResult:
    """C9: Methodology/Final Remarks numbers need a label or a constant."""
    body = _extended_body(tex_text)
    if not body:
        return CheckResult(
            [Finding("WARN", "C9", "Methodology/Final Remarks sections not found")],
            "sections not found",
        )
    known = _paper_number_values(numbers)
    findings: list[Finding] = []
    matched: set[str] = set()
    constants: set[str] = set()
    ignored: dict[str, str] = {}
    for match in re.finditer(r"\d+(?:\.\d+)?", body):
        token = match.group(0)
        if token == "0.1":  # noqa: S105
            context = body[max(0, match.start() - 80) : match.end() + 80].lower()
            if "hypercube" in context or "side" in context:
                constants.add(token)
                continue
            if "|g|" in context:
                constants.add(token)
                continue
            findings.append(Finding("ERROR", "C9", "0.1 without a cube-edge or |G| context"))
            continue
        if token in _EXTENDED_CONSTANTS:
            constants.add(token)
            continue
        if _token_matches(token, known):
            matched.add(token)
            continue
        reason = _EXTENDED_IGNORES.get(token)
        if reason is not None:
            ignored[token] = reason
            continue
        findings.append(Finding("ERROR", "C9", f"cited number {token} has no label or constant"))
    coverage = (
        f"{len(matched)} labels, {len(constants)} constants, "
        f"{len(ignored)} ignored, {len(findings)} unmatched"
    )
    details = [f"constant {token}: {_EXTENDED_CONSTANTS[token]}" for token in sorted(constants)]
    details += [f"ignored {token}: {ignored[token]}" for token in sorted(ignored)]
    return CheckResult(findings, coverage, details)


def _safe(check: str, func: Callable[[], CheckResult]) -> CheckResult:
    """Run *func* and fail closed if the check itself raises."""
    try:
        return func()
    except Exception as exc:
        trace = traceback.format_exception(type(exc), exc, exc.__traceback__, limit=3)
        summary = " | ".join(line.strip() for line in trace if line.strip())
        return CheckResult([Finding("ERROR", check, f"check aborted: {summary}")], "aborted")


def _load_whitelist() -> frozenset[str]:
    """Read the DOI whitelist shipped as package data."""
    try:
        text = (
            resources.files("chaotic_pfc.paper")
            .joinpath("doi_whitelist.txt")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError):  # pragma: no cover - packaging
        return frozenset()
    keys = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            keys.add(stripped)
    return frozenset(keys)


def _read_text(path: str, findings: list[Finding]) -> str | None:
    file = Path(path)
    if not file.is_file():
        findings.append(Finding("WARN", "IN", f"file not found: {path}"))
        return None
    try:
        return file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        findings.append(Finding("WARN", "IN", f"could not read {path}: {exc}"))
        return None


def run_checks(args: argparse.Namespace) -> dict[str, CheckResult]:
    """Run every manuscript check and return the results by code."""
    results: dict[str, CheckResult] = {}
    input_findings: list[Finding] = []
    tex = _read_text(args.tex, input_findings)
    bib = _read_text(args.bib, input_findings)
    if tex is None or bib is None:
        missing = [str(p) for p in (args.tex, args.bib) if not Path(p).is_file()]
        raise FileNotFoundError(f"missing input file(s): {', '.join(missing)}")
    results["IN"] = CheckResult(
        input_findings, f"tex={'ok' if tex else 'missing'}, bib={'ok' if bib else 'missing'}"
    )

    tex_dir = Path(args.tex).resolve().parent
    whitelist = _load_whitelist()

    results["C1"] = _safe("C1", lambda: check_citation_keys(tex, bib))
    results["C2"] = _safe("C2", lambda: check_dois(bib, whitelist))
    results["C3"] = _safe("C3", lambda: check_structure(tex, tex_dir))

    log_texts: list[tuple[str, str]] = []
    for path in (args.log, args.blg):
        if not path:
            continue
        text = _read_text(path, input_findings)
        if text is not None:
            log_texts.append((path, text))
    if log_texts:
        results["C4"] = _safe("C4", lambda: check_log(log_texts))
    else:
        results["C4"] = CheckResult([], "no log or blg provided")

    results["C5"] = _safe(
        "C5",
        lambda: check_figure_language(
            tex, tex_dir, Path(args.figures), all_figures=args.all_figures
        ),
    )
    results["C6"] = _safe("C6", lambda: check_tables(tex))

    results["C7"] = _safe("C7", check_config)

    numbers_map: dict[str, Any] | None = None
    if args.numbers_json:
        numbers_map = json.loads(Path(args.numbers_json).read_text())
    elif args.sweep_dir:
        from chaotic_pfc.paper import numbers as numbers_module

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in divide",
                category=RuntimeWarning,
            )
            numbers_map = numbers_module.compute(Path(args.sweep_dir), True, args)
    if numbers_map is None:
        results["C8"] = CheckResult(
            [Finding("WARN", "C8", "no --sweep-dir or --numbers-json given; check skipped")],
            "skipped (no paper numbers)",
        )
        results["C9"] = CheckResult(
            [Finding("WARN", "C9", "no --sweep-dir or --numbers-json given; check skipped")],
            "skipped (no paper numbers)",
        )
    else:
        results["C8"] = _safe("C8", lambda: check_text_numbers(tex, numbers_map))
        results["C9"] = _safe("C9", lambda: check_text_numbers_extended(tex, numbers_map))
    return results


def render_text(results: dict[str, CheckResult]) -> str:
    """Render the findings as grouped, human-readable text."""
    lines: list[str] = []
    all_findings: list[Finding] = []
    for check in CHECK_ORDER:
        result = results.get(check, CheckResult([], ""))
        all_findings += result.findings
        lines.append(f"[{check}] {CHECK_TITLES[check]}")
        lines.append(f"  coverage: {result.coverage}")
        if not result.findings:
            lines.append("  (no findings)")
        for finding in result.findings:
            location = f" line {finding.line}" if finding.line is not None else ""
            target = f" {finding.file}" if finding.file else ""
            lines.append(f"  {finding.level}:{location}{target} {finding.message}")
        for detail in result.details:
            lines.append(f"    {detail}")
        lines.append("")
    errors = sum(1 for finding in all_findings if finding.level == "ERROR")
    warns = sum(1 for finding in all_findings if finding.level == "WARN")
    lines.append(f"Summary: {errors} ERROR, {warns} WARN")
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register ``chaotic-pfc paper audit``."""
    parser = subparsers.add_parser(
        "audit",
        help="Deterministically cross-check the manuscript sources.",
        description="Deterministic consistency audit for the JCIS manuscript.",
    )
    parser.add_argument("--tex", required=True, help="Path to the .tex source.")
    parser.add_argument("--bib", required=True, help="Path to the .bib source.")
    parser.add_argument(
        "--figures",
        default="figures/",
        help="Root directory for --all-figures (default: figures/).",
    )
    parser.add_argument(
        "--all-figures",
        action="store_true",
        dest="all_figures",
        help="Also scan every SVG under --figures, not only the inserted figures.",
    )
    parser.add_argument("--log", help="Path to the LaTeX .log file (optional).")
    parser.add_argument("--blg", help="Path to the BibTeX .blg file (optional).")
    parser.add_argument(
        "--sweep-dir",
        type=Path,
        help="Sweep root; computes the paper numbers in-process for check C8.",
    )
    parser.add_argument(
        "--numbers-json",
        type=Path,
        dest="numbers_json",
        help="Precomputed 'paper numbers' JSON for check C8 (avoids recomputation).",
    )
    parser.add_argument("--json", dest="json_out", help="Write the findings as JSON to this path.")
    parser.set_defaults(_run=run)


def run(args: argparse.Namespace) -> int:
    """Execute ``chaotic-pfc paper audit``."""
    results = run_checks(args)
    print(render_text(results))
    if args.json_out:
        findings = [finding for check in CHECK_ORDER for finding in results[check].findings]
        payload = json.dumps(
            [asdict(finding) for finding in findings], indent=2, ensure_ascii=False
        )
        Path(args.json_out).write_text(payload + "\n", encoding="utf-8")
    all_findings = [finding for check in CHECK_ORDER for finding in results[check].findings]
    return 1 if any(finding.level == "ERROR" for finding in all_findings) else 0
