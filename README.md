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
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18081/badge)](https://www.bestpractices.dev/projects/18081)

Chaos-based digital communication system using Pecora-Carroll synchronisation
with FIR-filtered Hénon map. Undergraduate final project (PFC).

<p align="center">
  <img src="figures/sweeps/Hamming (lowpass)/fig2_classification_interleaved.svg" width="600" alt="Lyapunov classification map: Hamming lowpass">
</p>

<p align="center">
  <em>Lyapunov exponent classification across filter orders and cutoffs: non-chaotic (teal), chaotic (purple), divergent (light gray).</em>
</p>

## Where to start

- **Research**: reproduce the checkpoints, numbers, and manuscripts in [Research](#research).
- **Use**: install the package and run the experiments in [Use](#use).
- **Develop**: set up the toolchain, tests, and project layout in [Develop](#develop).

## Research

**Canonical artefacts.** The versioned `data/sweeps/*.npz` checkpoints and their
`SHA256SUMS` manifest are the canonical sweep data. The LaTeX tables in
`data/analysis_output/tables/{pt,en}/` are the reference analysis output. The
article PDFs are versioned deliverables. The SIMAC PDFs are the official record;
the `.docx` files are text-searchable reconstructions, and all four SIMAC
artefacts are pinned by `articles/simac/SHA256SUMS`. Regenerate canonical
binaries with the CLI instead of editing them by hand.

**Reproduce the sweep.** The package is installable and exposes a unified CLI;
the sweep is JIT-compiled with Numba and parallelised over the filter-order and
cutoff grid. The versioned checkpoints are regenerated and compared with:

```bash
chaotic-pfc checkpoints regenerate --src data/sweeps --dst /tmp/regen
chaotic-pfc checkpoints compare --old data/sweeps --new /tmp/regen
chaotic-pfc checkpoints stats
make regen-sweeps
```

`checkpoints stats` prints the per-configuration tables; add `--csv PATH` to
also write the CSV. The `tab:best` cross-check runs only when `--tex PATH` is
given.

Reproducing the checkpoints byte for byte requires Numba
(`pip install -e '.[fast]'`); without it the exponents are statistically
equivalent but not identical, with |Δλ₁| ≤ 3.9×10⁻³ in the reference sweep (see
[the algorithm notes](https://chaotic-pfc.readthedocs.io/en/latest/source/algorithms/sweep.html)). `make regen-sweeps` recomputes `data/sweeps/`
in `/tmp/chaotic-pfc-sweeps` and compares the result with the canonical tree.

**Numbers and manuscripts.**

| Command | Purpose |
|---|---|
| `chaotic-pfc paper numbers` | Recompute every manuscript number: `chaotic-pfc paper numbers --sweep-dir data/sweeps --json numbers.json`. |
| `chaotic-pfc paper audit` | Cross-check `articles/jcis/article.tex` against the bibliography, figures and identity tables. |
| `chaotic-pfc paper figures` | Generate the JCIS figures not produced elsewhere (`make jcis-figures`). |
| `make check-paper` | Audit the JCIS manuscript sources against the repository. |
| `make pfc-check` | Recompute and check the PFC numbers and diagrams. |
| `make check-paper-ftt` | Audit the FTT numbers against the paper labels. |

| Path | What it is | How it builds |
|---|---|---|
| `articles/pfc` | PFC article, Portuguese. | `make pfc-pdf` (XeLaTeX and biber), or `cd articles/pfc && latexmk -pdfxe artigo.tex`. |
| `articles/jcis` | JCIS article, English. | `make paper-pdf` (pinned TeX Live image). |
| `articles/simac` | Frozen VIII SIMAC record. | No build; the PDFs are official and `cd articles/simac && sha256sum -c SHA256SUMS` checks the artefacts. |
| `articles/ftt` | FTT article in progress. | `cd articles/ftt && latexmk -pdfxe artigo.tex`; `make check-paper-ftt` audits the numbers. |

**Reproducible PDF.** `articles/jcis/article.pdf` is versioned and built by
`make paper-pdf` in the pinned `texlive/texlive@sha256:acd65bd2...` image (TeX
Live 2026 with Inkscape). Its timestamp follows the last JCIS source commit, so
the same commit gives identical bytes. `make paper-pdf-local` builds a system-TeX
preview in `articles/jcis/build/` (gitignored). CI rebuilds in the same image and
requires byte identity; other TeX Live distributions are not byte-identical.
`make paper-diff BASE=<commit> NAME=<label>` builds a latexdiff PDF.

**Validation and scope.** The Lyapunov implementation is validated against Wolf
et al. (1985) and Sprott (2003) for the generalised Hénon map (α=1.4, β=0.3,
equivalent to the standard map), with relative errors below 0.35%. The identity
λ₁ + λ₂ = ln|β| holds at machine precision; see [the validation page](https://chaotic-pfc.readthedocs.io/en/latest/validation.html). The
machinery is for maps with an analytic Jacobian (the Hénon family here). For
time-series exponents, use a library such as
[nolds](https://github.com/CSchoel/nolds). The sweep covers FIR filters only;
IIR is future work.

## Use

**Installation.** Requires Python 3.13 or later (SPEC 0).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,fast]"   # dev tools + Numba JIT acceleration

# or: pip install -e ".[dev]"  # without Numba

# or: pip install --require-hashes -r requirements-lock.txt  # CI environment
```

`make paper-pdf` compiles inside the pinned image and needs Docker or Podman
(checked by `make setup`). `make paper-pdf-local` uses the system TeX Live and
needs pdflatex, bibtex, Inkscape and `-shell-escape`.

**Quick start.** Run the full pipeline, one experiment, or the sweep:

```bash
chaotic-pfc run all --no-display
chaotic-pfc run attractors --save
chaotic-pfc run lyapunov --save --n-ci 20
chaotic-pfc run sweep compute --window hamming --filter lowpass
chaotic-pfc run sweep compute --window hamming --filter lowpass --quick
chaotic-pfc run sweep plot --window hamming --filter lowpass
```

Browse all commands with `chaotic-pfc run --help` and each subcommand's flags
with `chaotic-pfc run <name> --help`. The tutorial in `examples/tour.ipynb` is an
end-to-end walkthrough of about one minute.

**Experiments.**

| Subcommand | Description |
|---|---|
| `chaotic-pfc run attractors` | Phase-space portraits of the three Hénon variants. |
| `chaotic-pfc run sensitivity` | Sensitivity to initial conditions (SDIC). |
| `chaotic-pfc run comm-ideal` | Transmitter and receiver over an ideal channel. |
| `chaotic-pfc run comm-fir` | End-to-end system with FIR channel. |
| `chaotic-pfc run comm-order-n` | Order-N filtered map communication. |
| `chaotic-pfc run lyapunov` | Lyapunov spectra: single IC and N-IC ensemble for 2-D and 4-D systems. |
| `chaotic-pfc run sweep compute` | Parallel Lyapunov sweep over `(filter order × cutoff)`. |
| `chaotic-pfc run sweep plot` | Classification maps from saved sweep data. |
| `chaotic-pfc run sweep beta-sweep` | Kaiser β-sweep: aggregate per-β Lyapunov results. |
| `chaotic-pfc run sweep plot-3d` | Interactive 3-D volume of Kaiser β-sweeps via Plotly. |
| `chaotic-pfc run analysis` | Statistical analysis of sweep results (summary, rankings, bootstrap CIs). |
| `chaotic-pfc run analysis plot-chaotic-map` | Binary union of chaotic regions across all sweeps. |
| `chaotic-pfc run analysis plot-chaotic-density` | Chaos density: agreement across configurations. |
| `chaotic-pfc run analysis export-tables` | Export bilingual LaTeX tables for PFC and publication. |
| `chaotic-pfc run paper-figures` | Camera-ready SIMAC and JCIS figures at final printed size. |
| `chaotic-pfc run all` | Full pipeline, in order. |

**Public API and optional extras.** The top-level `chaotic_pfc` namespace
reexports the names listed in `__all__`, which form the stable public API:

```python
from chaotic_pfc import run_sweep, henon_standard, fir_channel, LyapunovResult
from chaotic_pfc.plotting.volume3d import plot_3d_beta_volume  # [viz3d]
```

Private modules with an underscore prefix, such as
`chaotic_pfc.sweep._kernel`, may change without notice.

**CLI conventions.** Every command accepts `--quiet`/`-q`,
`--debug` (or `$CHAOTIC_PFC_DEBUG=1`, which shows the full traceback), `--color
{auto,always,never}` (an explicit value wins; `auto` honours `$NO_COLOR`) and
`--no-progress`. Long operations print an `index/total` progress counter to
stderr, only on a terminal and not with `--quiet` or `--no-progress`.
`checkpoints regenerate --dry-run` lists what would be recomputed without writing.

**Migrating from 0.8 to 0.9.** The 0.9 API renames several parameters (e.g.
`a`/`b` → `alpha`/`beta` on the map and comms functions, `orders`/`cutoffs` →
`num_taps_grid`/`cutoff_grid` on the sweep and plotting functions,
`QuickSweepParams.orders_*` → `.num_taps_grid_*`), renames the 4-D
`lyapunov_max` → `lyapunov_max_pole_filtered` and makes `classify` return `int64`
codes. The 0.8 keyword aliases `a=`, `b=`, `orders=` and `cutoffs=` were
removed. The most-used renames are `Nitera` → `n_discard` in the sweep, `Nmap` → `n_map`,
`SweepResult.h` → `SweepResult.lambda_max`, and `data_dir` → `sweep_dir`;
the full `Renamed` table is in the CHANGELOG. `henon_fir_sequence` was
removed; use `henon_order_n` with pre-computed
FIR coefficients. `load_sweep` no longer reads legacy pickled checkpoints, the
`coef`/`wcorte` keys or `trust_legacy_pickle`: open old files with
`chaotic-pfc 0.8` and save them again. The unused `SweepConfig` fields
`order_lo`, `order_hi`, `default_window`,
`default_filter_type`, and `fig_fmts` were removed; they were not read by the
sweep or plotting code. The full old→new table is in the
[CHANGELOG](https://github.com/fesa-academic-projects/chaotic-pfc/blob/main/CHANGELOG.md#unreleased).

**Documentation.** Full documentation is hosted at
[chaotic-pfc.readthedocs.io](https://chaotic-pfc.readthedocs.io/) in English and
Portuguese (Brasil), with downloadable PDF, EPUB, and HTMLZip formats.

```bash
pip install -e ".[docs]"
cd docs
make html
```

Open `docs/_build/html/index.html` in a browser. Each module auto-generates an
API reference page from its NumPy-style docstrings. The pt-BR narrative
catalogues are checked by `tools/check_pt_br_translations.sh`.

## Develop

**Setup.** `make setup` creates the virtualenv, installs the development and
documentation extras, and installs the pre-commit hooks.

```bash
make setup
pre-commit run --all-files
```

**Tests.**

```bash
pytest
pytest -m "not slow"
make test
make test-fast
make check-all
```

The bit-exact sweep regression is opt-in:

```bash
CHAOTIC_PFC_RUN_BASELINE=1 pytest tests/test_sweep_regressions.py
```

**Makefile targets.**

| Target | Action |
|---|---|
| `make setup` | Create the venv, install the dev/docs extras and the pre-commit hooks. |
| `make test` | Run the full test suite. |
| `make test-fast` | Run tests excluding slow ones. |
| `make check-all` | Run lint, format, typecheck and fast tests. |
| `make docs-strict` | Build the docs with `-W -n` and run the doctests. |
| `make check-paper` | Audit the JCIS manuscript sources. |
| `make pfc-check` | Recompute and check the PFC numbers and diagrams. |
| `make paper-pdf` | Build the JCIS PDF in the pinned TeX Live image. |
| `make benchmark` | Run performance benchmarks. |
| `make clean` | Remove build and cache artefacts. |

`make help` lists every target. Other targets include `install`, `lint`, `format`,
`format-check`, `typecheck`, `docs`, `docs-pt`, `docs-all`, `docs-i18n-check`,
`docs-pdf`, `docs-pdf-pt`, `docs-epub`, `docs-epub-pt`, `paper-diff`,
`jcis-figures`, `pre-commit`, `check-venv` and `check-paper-ftt`.

**Project structure.**

```text
chaotic-pfc/
├── articles/       PFC, JCIS, SIMAC and FTT manuscripts
├── benchmarks/     Performance benchmarks and baseline
├── data/           Lyapunov CSVs, versioned sweeps, analysis tables
├── docs/           Sphinx sources and pt-BR catalogues
├── examples/       tour.ipynb
├── figures/        Versioned SVG figures
├── src/chaotic_pfc/  Library: dynamics, comms, sweep, stats, plotting, checkpoints, cli
├── tests/          Unit and regression tests
├── tools/          Documentation and manuscript helpers
├── Makefile, pyproject.toml, requirements-lock.txt
└── CONTRIBUTING.md, SECURITY.md, CHANGELOG.md
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow and
[SECURITY.md](SECURITY.md) for the security policy.

## Citing

If you use chaotic-pfc in your research, please cite:

```bibtex
@software{chaoticPFC2026,
  author    = {Freitas Pereira, Roger and
               de Souza Silva, Kau\^e and
               Correa Soares, Marcos Felipe and
               Rodrigues dos Santos, Guilherme and
               da Silva Borges, Vin\'icius},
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
