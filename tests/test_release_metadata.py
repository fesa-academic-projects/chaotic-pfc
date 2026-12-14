"""Guard the release metadata against drift."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _bibtex_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^\s*version\s*=\s*\{([^}]+)\}", text)
    assert match is not None, f"no BibTeX version in {path}"
    return match.group(1)


def _cff_authors(cff: dict) -> list[str]:
    return [f"{author['given-names']} {author['family-names']}" for author in cff["authors"]]


def _zenodo_authors(zenodo: dict) -> list[str]:
    authors = []
    for creator in zenodo["creators"]:
        family, given = creator["name"].split(", ", 1)
        authors.append(f"{given} {family}")
    return authors


def test_release_version_is_synchronised() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]

    version_file = (ROOT / "src/chaotic_pfc/_version.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', version_file)
    assert match is not None
    assert match.group(1) == version

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["version"] == version
    assert any(
        identifier.get("type") == "doi"
        and identifier.get("description") == f"DOI of version {version}"
        for identifier in cff["identifiers"]
    )

    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert codemeta["version"] == version

    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo["version"] == version

    for path in ("README.md", "README_pt-BR.md", "docs/citing.rst"):
        assert _bibtex_version(ROOT / path) == version


def test_release_authors_are_synchronised() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_authors = [author["name"] for author in pyproject["project"]["authors"]]

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))

    expected = _cff_authors(cff)
    assert _zenodo_authors(zenodo) == expected
    assert [
        f"{author['givenName']} {author['familyName']}" for author in codemeta["author"]
    ] == expected
    assert pyproject_authors == expected
