#!/usr/bin/env python3
"""Fail when a pt-BR narrative catalogue has an untranslated entry or a term
the glossary forbids.

Companion to ``tools/check_pt_br_translations.sh``.  It reads every narrative
``pt_BR`` catalogue (everything under ``locale/pt_BR/LC_MESSAGES`` except the
auto-generated ``api/generated``) and reports:

* an entry whose ``msgstr`` still equals its ``msgid`` and is **not** listed in
  ``docs/locale/pt_BR/translation-exceptions.txt`` (a genuinely identical entry:
  code, maths, tool names, bibliographic entries, bilingual glossary cells);
* a translated entry whose newline count differs from the ``msgid``, whose
  math content differs from the ``msgid`` (only the decimal comma is accepted),
  whose ``msgstr`` contains a literal backslash-n where the ``msgid`` does, or
  whose literal, role or bold markup count differs from the ``msgid``;
* a forbidden term in a translated string (the glossary lists the forms to
  avoid); the glossary page itself is exempt because it quotes them.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MESSAGES = REPO_ROOT / "docs" / "locale" / "pt_BR" / "LC_MESSAGES"
EXCEPTIONS = MESSAGES.parent / "translation-exceptions.txt"
GENERATED = "api/generated"

# Terms the glossary forbids in the translation (see docs/symbols.rst).
FORBIDDEN = (
    r"\btaps\b",  # use "coeficientes" (the multipath singular "tap" is fine)
    r"\besferas?\b",  # the sampling region is a cube
    r"\bpassa-baixa\b",  # singular; the plural "passa-baixas" is correct
    r"\bpartilh",  # pt-PT: use "compartilh"
    r"\bsecç",  # pt-PT: use "seç"
    r"\bregistad",  # pt-PT: use "registr"
    r"\bficheir",  # pt-PT: use "arquiv"
    r"\butilizador",  # pt-PT: use "usuári"
    r"\becrã",  # pt-PT: use "tela"
)
# The glossary page quotes the forbidden forms on purpose.
FORBIDDEN_EXEMPT = {"symbols.po"}

# Literals whose text is intentionally translated rather than copied verbatim.
TRANSLATABLE_LITERALS = {
    "chaotic-pfc run <experiment>": "chaotic-pfc run <experimento>",
    "(order, cutoff)": "(ordem, frequência de corte)",
    "order": "ordem",
    "data/sweeps/<display-name>/variables_lyapunov.npz": (
        "data/sweeps/<nome-de-exibição>/variables_lyapunov.npz"
    ),
}

_MATH_SPAN = re.compile(r":math:`([^`]*)`")
_LITERAL = re.compile(r"``([^`]*)``")
_ROLE = re.compile(r":(func|mod|class|ref|doc):")
_BOLD = re.compile(r"\*\*")


_PO_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}


def _decode(text: str) -> str:
    """Decode one level of PO string escapes without corrupting UTF-8."""
    return re.sub(
        r"\\(.)", lambda match: _PO_ESCAPES.get(match.group(1), "\\" + match.group(1)), text
    )


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def _norm(text: str) -> str:
    return " ".join(_unescape(text).split())


def _entries(path: Path):
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        m = re.search(
            r'(?m)^msgid\s+((?:"(?:[^"\\]|\\.)*"\s*)+)\nmsgstr\s+((?:"(?:[^"\\]|\\.)*"\s*)+)',
            block,
        )
        if not m:
            continue
        unq = lambda s: "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', s))  # noqa: E731
        yield unq(m.group(1)), unq(m.group(2))


def _canonical_math(text: str) -> str:
    return text.replace("{,}", ".")


def _math_problem(decoded_id: str, decoded_str: str) -> str | None:
    id_spans = _MATH_SPAN.findall(decoded_id)
    str_spans = _MATH_SPAN.findall(decoded_str)
    if len(id_spans) != len(str_spans):
        return "math span count"
    if any(
        _canonical_math(a) != _canonical_math(b) for a, b in zip(id_spans, str_spans, strict=True)
    ):
        return "math span content"
    if (
        "\\" in decoded_id
        and ":math:`" not in decoded_id
        and _canonical_math(decoded_id) != _canonical_math(decoded_str)
    ):
        return "math block content"
    return None


def _literals_match(id_literals: list[str], str_literals: list[str]) -> bool:
    if id_literals == str_literals:
        return True
    if len(id_literals) != len(str_literals):
        return False
    remaining_id = Counter(id_literals)
    remaining_str = Counter(str_literals)
    for literal in list(remaining_id):
        common = min(remaining_id[literal], remaining_str[literal])
        remaining_id[literal] -= common
        remaining_str[literal] -= common
        if remaining_id[literal] == 0:
            del remaining_id[literal]
        if remaining_str[literal] == 0:
            del remaining_str[literal]
    for literal, count in remaining_id.items():
        translated = TRANSLATABLE_LITERALS.get(literal)
        if translated is None or remaining_str[translated] < count:
            return False
        remaining_str[translated] -= count
        if remaining_str[translated] == 0:
            del remaining_str[translated]
    return not remaining_str


def _markup_problem(decoded_id: str, decoded_str: str) -> str | None:
    id_literals = _LITERAL.findall(decoded_id)
    str_literals = _LITERAL.findall(decoded_str)
    if len(id_literals) != len(str_literals):
        return "literal count"
    if not _literals_match(id_literals, str_literals):
        return "literal content"
    if Counter(_ROLE.findall(decoded_id)) != Counter(_ROLE.findall(decoded_str)):
        return "role count"
    if len(_BOLD.findall(decoded_id)) != len(_BOLD.findall(decoded_str)):
        return "bold count"
    return None


def main() -> int:
    exceptions = set()
    for line in EXCEPTIONS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            exceptions.add(" ".join(line.split()))

    failures = 0
    for path in sorted(MESSAGES.rglob("*.po")):
        rel = path.relative_to(MESSAGES).as_posix()
        if rel.startswith(GENERATED):
            continue
        for msgid, msgstr in _entries(path):
            if not msgid:
                continue
            normalised_id = _norm(msgid)
            if _norm(msgstr) == normalised_id and normalised_id not in exceptions:
                prose = len(normalised_id.split()) >= 8
                label = "untranslated prose" if prose else "untranslated"
                print(f"{label}: {rel}: {normalised_id[:80]}", file=sys.stderr)
                failures += 1
            if msgstr:
                decoded_id = _decode(msgid)
                decoded_str = _decode(msgstr)
                if decoded_str.count("\n") != decoded_id.count("\n"):
                    print(
                        f"newline mismatch: {rel}: {normalised_id[:80]}",
                        file=sys.stderr,
                    )
                    failures += 1
                math_problem = _math_problem(decoded_id, decoded_str)
                if math_problem:
                    print(
                        f"{math_problem}: {rel}: {normalised_id[:80]}",
                        file=sys.stderr,
                    )
                    failures += 1
                markup_problem = _markup_problem(decoded_id, decoded_str)
                if markup_problem:
                    print(
                        f"{markup_problem}: {rel}: {normalised_id[:80]}",
                        file=sys.stderr,
                    )
                    failures += 1
                if "\\n" in decoded_str and "\\n" not in decoded_id:
                    print(
                        f"literal backslash-n: {rel}: {normalised_id[:80]}",
                        file=sys.stderr,
                    )
                    failures += 1
            if rel not in FORBIDDEN_EXEMPT:
                for pattern in FORBIDDEN:
                    if re.search(pattern, msgstr, flags=re.IGNORECASE):
                        print(
                            f"forbidden term {pattern!r}: {rel}: {msgstr[:80]}",
                            file=sys.stderr,
                        )
                        failures += 1
    if failures:
        print(
            f"\n{failures} pt_BR problem(s): translate the entry or, if it is a "
            "genuine identity, add its normalised msgid to "
            "docs/locale/pt_BR/translation-exceptions.txt.",
            file=sys.stderr,
        )
        return 1
    print("pt_BR entries are translated and free of forbidden terms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
