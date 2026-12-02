"""Unit tests for the minimal FTT number checker."""

from __future__ import annotations

from chaotic_pfc.paper.ftt_audit import check_text_numbers_ftt


def _tex(body: str) -> str:
    return f"\\section{{Resultados e discussão}}\n{body}\n\\section{{Considerações finais}}\n"


def test_comma_decimal_matches_dot_label() -> None:
    tex = _tex("A fração é 9,075\\% e o total é 12.000 células.")
    numbers = {"A": "9.075", "B": "12000"}

    assert check_text_numbers_ftt(tex, numbers) == []


def test_thousands_separator_and_rounding() -> None:
    tex = _tex("O valor 116,0 ± 1,8 e a contagem 3.992.")
    numbers = {"A": "116.00", "B": "1.83", "C": "3992"}

    assert check_text_numbers_ftt(tex, numbers) == []


def test_unmatched_comma_decimal_is_reported() -> None:
    tex = _tex("A fração é 9,076\\%.")
    findings = check_text_numbers_ftt(tex, {"A": "9.075"})

    assert len(findings) == 1
    assert findings[0]["number"] == "9,076"


def test_doi_is_ignored() -> None:
    tex = _tex("DOI 10.5281/zenodo.22740317.")

    assert check_text_numbers_ftt(tex, {}) == []


def test_section_restriction() -> None:
    tex = (
        "\\section{Resultados e discussão}\n"
        "\\subsection{Curvas por filtro}\n"
        "O valor é 9,075\\%.\n"
        "\\subsection{Outra seção}\n"
        "O valor é 9,999\\%.\n"
    )
    findings = check_text_numbers_ftt(tex, {"A": "9.075"}, sections=("Curvas por filtro",))

    assert findings == []
