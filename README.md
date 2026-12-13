# chaotic-pfc

<p align="right">
  <strong><a href="./README_pt-BR.md">🇧🇷 Português (Brasil)</a></strong> |
  <strong>🇺🇸 English</strong>
</p>

[![CI](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml/badge.svg)](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/chaotic-pfc/badge/?version=latest)](https://chaotic-pfc.readthedocs.io/)
[![Documentation Status: stable](https://readthedocs.org/projects/chaotic-pfc/badge/?version=stable)](https://chaotic-pfc.readthedocs.io/en/stable/)
[![Python](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue)](https://www.python.org/)
[![codecov](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc/branch/main/graph/badge.svg)](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: checked](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22740317.svg)](https://doi.org/10.5281/zenodo.22740317)

Chaos-based digital communication system using Pecora-Carroll
synchronisation with FIR-filtered Hénon map.
Undergraduate final project (PFC).

<p align="center">
  <img src="figures/sweeps/Hamming (lowpass)/fig2_classification_interleaved.svg" width="600" alt="Lyapunov classification map: Hamming lowpass">
</p>
<p align="center">
  <em>Lyapunov exponent classification across filter orders and cutoffs: periodic (blue), chaotic (red), unbounded (grey).</em>
</p>

## Overview

This repository contains a Python implementation of a chaos-based digital
communication system. The transmitter modulates a binary message onto the
state of a Hénon map; the receiver recovers the message via chaos
synchronisation. The pipeline also includes a full numerical study of the
Lyapunov exponents of the Hénon map and of higher-order variants with
internal FIR filters, including a 2-D parameter sweep over filter order and
cutoff frequency: classifying regions of the parameter space as chaotic,
periodic, or divergent (figure above).

The project is organised as an installable Python package (`chaotic_pfc`)
with a unified CLI that reproduces each experiment. The heavy Lyapunov
sweep is JIT-compiled with Numba and parallelised over the `(order, cutoff)`
grid.

## Installation

Requires Python 3.13 or later (SPEC 0).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,fast]"   # dev tools + Numba JIT acceleration
```

To install without Numba (slower but no binary dependencies):

```bash
pip install -e ".[dev]"
```

For a byte-exact reproduction of the environment tested in CI (useful
when bisecting a regression), install from the lock file instead:

```bash
pip install --require-hashes -r requirements-lock.txt
```

Building the JCIS manuscript PDF with `make paper-pdf` additionally needs a TeX
Live distribution (pdflatex, bibtex), Inkscape and `pdflatex -shell-escape`
(the figures are SVG and are converted during the build).

## Usage

Run the full pipeline, saving every figure headlessly:

```bash
chaotic-pfc run all --no-display
```

Run a single experiment:

```bash
chaotic-pfc run attractors --save
chaotic-pfc run lyapunov --save --n-ci 20
```

Run the Lyapunov sweep. The full sweep is expensive (typically tens of
minutes; up to several hours depending on hardware and thread count); the
quick mode runs a reduced grid in seconds to smoke-test the pipeline:

```bash
# Full sweep for one (window, filter) combination
chaotic-pfc run sweep compute --window hamming --filter lowpass

# Quick smoke test (~seconds)
chaotic-pfc run sweep compute --window hamming --filter lowpass --quick

# Generate the classification figures (SVG) from the saved .npz
chaotic-pfc run sweep plot --window hamming --filter lowpass
```

The sweep checkpoints in `data/sweeps/*.npz` are versioned in the repository,
so plots can be regenerated at any time without rerunning the compute step.
Reproducing them byte for byte requires Numba (`pip install -e '.[fast]'`);
without it the exponents are statistically equivalent but not identical (no
classification changes, with |Δλ₁| ≤ 3.9×10⁻³ in the reference sweep, see
`docs/source/algorithms/sweep.rst`).

Browse all available commands with `chaotic-pfc run --help` and each
subcommand's flags with `chaotic-pfc run <name> --help`.

Tutorial: see `examples/tour.ipynb` for an end-to-end walkthrough (~1 minute).

The Lyapunov exponent computation has been validated against published
reference values from Wolf et al. (1985) and Sprott (2003) for the
Hénon map (generalised form, α=1.4, β=0.3, equivalent to the standard
Hénon under a linear change of variables), with relative
errors below 0.35%. An analytical identity
(λ₁ + λ₂ = ln|β|) confirms correctness at machine precision.
See `docs/validation.rst` for details.

## Project structure

```
chaotic-pfc/
├── pyproject.toml                 Package metadata and dependencies
├── src/chaotic_pfc/               Installable library
│   ├── dynamics/                  Henon maps, Lyapunov exponents, signals, spectral analysis
│   ├── comms/                     Transmitter, channel models, receiver
│   ├── analysis/                  Parameter sweeps, statistical post-processing, sweep plotting
│   │   └── sweep/                 Numba-JIT kernel, FIR precomputation, I/O
│   ├── plotting/                  Publication-quality figures (attractors, sensitivity, comms)
│   ├── cli/                       Unified CLI subcommand modules
│   └── config.py                  Centralised configuration
├── tests/                         Unit tests
├── data/
│   ├── lyapunov/                  CSV tables from the ensemble protocol
│   └── sweeps/                    Versioned .npz checkpoints from long sweeps
├── figures/                       Final figures (SVG)
└── benchmarks/
    └── standalone.py             Performance benchmarks for core operations
```

### Public API

The top-level `chaotic_pfc` namespace reexports 75 symbols that form the
stable public API. They are importable from `chaotic_pfc` directly:

```python
from chaotic_pfc import run_sweep, henon_standard, fir_channel, LyapunovResult
```

Internal implementation details (private modules with underscore prefix, e.g.
`chaotic_pfc.analysis.sweep._kernel`) may change without notice and should
only be imported in tests or advanced research scripts.

Optional extras follow a separate import path. For example, 3-D visualisation
requires the `viz3d` extra (`pip install -e '.[viz3d]'`) and is imported
directly from its module:

```python
from chaotic_pfc.analysis.sweep_plotting_3d import plot_3d_beta_volume
```

## Experiments

| Subcommand | Description |
|------------|-------------|
| `chaotic-pfc run attractors`         | Phase-space portraits of the three Hénon variants. |
| `chaotic-pfc run sensitivity`        | Sensitivity to initial conditions (SDIC). |
| `chaotic-pfc run comm-ideal`         | Transmitter and receiver over an ideal channel. |
| `chaotic-pfc run comm-fir`           | End-to-end system with FIR channel. |
| `chaotic-pfc run comm-order-n`       | Order-N filtered map communication. |
| `chaotic-pfc run lyapunov`           | Lyapunov spectra: single IC and N-IC ensemble for 2-D and 4-D systems. |
| `chaotic-pfc run sweep compute`      | Parallel Lyapunov sweep over `(filter order × cutoff)`. |
| `chaotic-pfc run sweep plot`         | Classification maps from saved sweep data. |
| `chaotic-pfc run sweep beta-sweep`   | Kaiser β-sweep: aggregate per-β Lyapunov results. |
| `chaotic-pfc run sweep plot-3d`      | Interactive 3-D volume of Kaiser β-sweeps via Plotly. |
| `chaotic-pfc run analysis`           | Statistical analysis of sweep results (summary, rankings, bootstrap CIs). |
| `chaotic-pfc run analysis plot-chaotic-map` | Binary union of chaotic regions across all sweeps. |
| `chaotic-pfc run analysis plot-chaotic-density` | Chaos density: agreement across configurations. |
| `chaotic-pfc run analysis export-tables` | Export bilingual LaTeX tables (top-k, rankings, sweet spots, consolidated Kaiser) for PFC/publication. |
| `chaotic-pfc run paper-figures`      | Camera-ready SIMAC and JCIS figures at final printed size. |
| `chaotic-pfc run all`                | Full pipeline, in order. |

## Tests

Run the full suite:

```bash
pytest
```

Exclude slow tests (sweep compute) during development:

```bash
pytest -m "not slow"
```

Or use the Makefile:

```bash
make test          # full suite
make test-fast     # exclude slow tests
make check-all     # lint + format + typecheck + fast tests
```

The bit-exact sweep regression is opt-in (it re-runs the kernel and compares the
versioned `.npz` files byte for byte):

```bash
CHAOTIC_PFC_RUN_BASELINE=1 pytest tests/test_sweep_regressions.py
```

## Makefile targets

| Target | Action |
|--------|--------|
| `make setup` | Create the venv, install the dev/docs extras and the pre-commit hooks |
| `make install` | Install the package with dev dependencies and Numba |
| `make test` | Run the full test suite |
| `make test-fast` | Run tests excluding slow ones |
| `make check-all` | Run all quality checks (lint + format + typecheck + fast tests) |
| `make check-paper` | Audit the JCIS manuscript sources against the repository |
| `make check-venv` | Fail with a clear message when the project virtualenv is missing |
| `make lint` | Run Ruff linter |
| `make format` | Run Ruff auto-format |
| `make format-check` | Check formatting without changing files |
| `make typecheck` | Run mypy static type checker |
| `make docs` | Build Sphinx HTML documentation (English) |
| `make docs-pt` | Build Sphinx HTML documentation (Portuguese) |
| `make docs-all` | Build Sphinx HTML documentation (both languages) |
| `make docs-strict` | Build the docs with `-W -n` and run the doctests |
| `make docs-i18n-check` | Fail when a pt-BR narrative catalogue is stale or untranslated |
| `make docs-pdf` | Build Sphinx PDF documentation (English) |
| `make docs-pdf-pt` | Build Sphinx PDF documentation (Portuguese) |
| `make docs-epub` | Build Sphinx EPUB documentation (English) |
| `make docs-epub-pt` | Build Sphinx EPUB documentation (Portuguese) |
| `make paper-pdf` | Build the JCIS manuscript PDF with a clean SVG conversion cache |
| `make paper-diff` | Build a latexdiff PDF against `BASE` (`make paper-diff BASE=<commit> NAME=<label>`); the manuscript base is the parent of the commit that imported the revised manuscript from Overleaf, found by subject with `git log --grep='from Overleaf'` |
| `make jcis-figures` | Regenerate the JCIS figures not produced by other commands |
| `make benchmark` | Run performance benchmarks |
| `make pre-commit` | Run pre-commit hooks on all files |
| `make clean` | Remove build and cache artifacts |
| `make help` | Show this help |

## Paper and analysis tooling

The manuscript and sweep tooling lives in the package and is driven from the
CLI:

| Command | Purpose |
|---------|---------|
| `chaotic-pfc paper numbers` | Recompute every number of the manuscript and emit JSON: `chaotic-pfc paper numbers --sweeps data/sweeps --json numbers.json`. |
| `chaotic-pfc paper audit` | Cross-check `articles/jcis/article.tex` against the bibliography, figures and identity tables (`make check-paper`). |
| `chaotic-pfc paper figures` | Generate the JCIS figures not produced elsewhere (`make jcis-figures`). |
| `chaotic-pfc sweeps regenerate` | Recompute the versioned `data/sweeps/` checkpoints and rewrite the `SHA256SUMS` manifest. |
| `make regen-sweeps` | Recompute `data/sweeps/` in `/tmp/chaotic-pfc-sweeps` and compare it with the canonical tree. |
| `chaotic-pfc sweeps compare` | Compare two sweep directories file by file (bit-exactness after a refactor). |
| `chaotic-pfc sweeps stats` | Per-configuration statistics read from the `.npz` checkpoints (CSV). |
| `tools/check_pt_br_translations.sh` | Verify the pt-BR narrative documentation catalogues (documentation tooling). |

`articles/jcis/article.pdf` is a derived, **versioned** artifact built
reproducibly by `make paper-pdf`, which compiles it inside the pinned TeX Live
image `texlive/texlive@sha256:acd65bd2…` (TeX Live 2026, with Inkscape installed
in the container). Its timestamp follows the last commit that touched
`articles/jcis/article.tex`, `articles/jcis/references.bib` or
`articles/jcis/Figures`, so rebuilding the same commit yields an identical PDF.
`make paper-pdf` needs Docker or Podman (checked by `make setup`); if neither is
installed it fails and points to `make paper-pdf-local`, which builds a quick
preview with the system TeX Live into `articles/jcis/build/` (gitignored, never
versioned). The CI job *Manuscript PDF reproducibility* rebuilds the PDF in the
same pinned image and requires it to be byte-identical to the versioned file.
Other TeX Live distributions are **not** byte-identical: different font packages
give the same visible output but different bytes and even a different
`pdftotext` mapping, so only the pinned image is authoritative.

The LaTeX tables written by `chaotic-pfc run analysis export-tables` (and by
`chaotic-pfc run all`) are versioned under `data/analysis_output/tables/{pt,en}/`
as the reference output of the analysis step.

### Scope

* The Lyapunov machinery is for **maps with an analytic Jacobian** (the Hénon
  family used here). For Lyapunov exponents from a time series, use a dedicated
  library such as [nolds](https://github.com/CSchoel/nolds).
* The parameter sweep covers **FIR filters only**; IIR filters are future work.
* The versioned binary artifacts (`data/sweeps/*.npz`, the manuscript PDFs and
  the SIMAC `.docx` files) are **canonical**: regenerate them with the CLI
  rather than editing them by hand.

### CLI conventions

Every command accepts the global flags `--quiet`/`-q`, `--verbose`/`-v`,
`--debug` (or `$CHAOTIC_PFC_DEBUG=1`, which shows the full traceback),
`--color {auto,always,never}` (an explicit value wins; `auto` honours
`$NO_COLOR`) and `--no-progress`. Long operations print an `index/total`
progress counter to **stderr**, only on a terminal and not with `--quiet` or
`--no-progress`. `sweeps regenerate --dry-run` lists what would be recomputed
without writing anything.

### Migrating from 0.8 to 0.9

The 0.9 API renames several parameters (e.g. `a`/`b` → `alpha`/`beta` on the map
and comms functions, `orders`/`cutoffs` → `num_taps_grid`/`cutoff_grid` on the
sweep and plotting functions, `QuickSweepParams.orders_*` →
`.num_taps_grid_*`), renames the 4-D `lyapunov_max` → `lyapunov_max_pole_filtered`
and makes `classify` return `int64` codes. The unused `SweepConfig` fields
`order_lo`, `order_hi`, `default_window`, `default_filter_type`, and `fig_fmts`
were removed; they were not read by the sweep or plotting code. The full old→new
table is in the
[CHANGELOG](https://github.com/fesa-academic-projects/chaotic-pfc/blob/main/CHANGELOG.md#unreleased).

## Documentation

Full documentation is hosted at
[chaotic-pfc.readthedocs.io](https://chaotic-pfc.readthedocs.io/)
in English and Portuguese (Brasil), with downloadable PDF, EPUB, and
HTMLZip formats available.

Build the HTML documentation locally:

```bash
pip install -e ".[docs]"
cd docs
make html
```

Then open `docs/_build/html/index.html` in a browser. Each module
auto-generates an API reference page from its NumPy-style docstrings.

## Development

Enable the pre-commit hooks so Ruff runs automatically on every
`git commit`:

```bash
pre-commit install
```

Run the full suite of hooks against every file (useful after
`pre-commit autoupdate` or before pushing):

```bash
pre-commit run --all-files
```

## Citing

If you use chaotic-pfc in your research, please cite:

```bibtex
@software{chaoticPFC2026,
  author    = {Silva, Kau\^e de Souza and Pereira, Roger Freitas and
               Soares, Marcos Felipe Correa and Santos, Guilherme Rodrigues dos and
               Borges, Vin\'icius da Silva},
  title     = {chaotic-pfc: Parametric Characterization of the Filtered
               H\'enon Map},
  year      = {2026},
  publisher = {Zenodo},
  version   = {0.8.0},
  doi       = {10.5281/zenodo.22740317},
  url       = {https://doi.org/10.5281/zenodo.22740317},
  note      = {BSD-3-Clause license}
}
```

## License

Distributed under the terms of the BSD 3-Clause License. See
[LICENSE](LICENSE) for the full text.

## Authors

Developed by students of **Engenheiro Salvador Arena College (FESA)**.
See [AUTHORS](AUTHORS) for the complete contributors list.
