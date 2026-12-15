.. _development:

Development
===========

This page covers the development environment setup, tooling, and
workflow for contributing to ``chaotic-pfc``.

Environment setup
-----------------

Requirements:

* **Python 3.13+** (3.13, 3.14 tested in CI).
* **Git** for version control.
* Optional: **Numba** 0.61.2+ for JIT acceleration (via ``[fast]`` extra).

.. code-block:: bash

    # Clone the repository
    git clone https://github.com/fesa-academic-projects/chaotic-pfc.git
    cd chaotic-pfc

    # Create a virtual environment
    python -m venv .venv
    source .venv/bin/activate  # Linux/macOS
    # .venv\Scripts\activate   # Windows

    # Install in editable mode with development tools
    pip install -e ".[dev]"              # pytest, ruff, mypy, pre-commit
    pip install -e ".[dev,fast]"         # + Numba JIT acceleration
    pip install -e ".[dev,fast,viz3d]"   # + 3-D Plotly visualisation

    # Install pre-commit hooks (runs linting before each commit)
    pre-commit install

Project structure
-----------------

.. code-block:: text

    chaotic-pfc/
    ├── src/chaotic_pfc/          # package source code
    ├── tests/                    # test suite (one file per subject)
    ├── docs/                     # Sphinx documentation (English + pt_BR)
    ├── examples/                 # tutorial notebook
    ├── articles/                 # PFC, JCIS, FTT and SIMAC manuscripts
    ├── benchmarks/               # standalone + pytest-benchmark suites
    ├── tools/                    # repository checks and review scripts
    ├── data/                     # Lyapunov output CSVs, sweep .npz checkpoints
    ├── figures/                  # generated SVG/PNG figures
    ├── .github/                  # CI workflows + issue templates
    ├── pyproject.toml            # package metadata + tool configuration
    ├── Makefile                  # convenience targets (test, lint, docs, …)
    ├── requirements-lock.txt     # byte-exact dependency lock for CI
    ├── requirements-ci.txt       # hashed CI environment
    └── requirements-tools.txt    # hashed tooling environment

Tooling
-------

.. list-table:: Development tools
   :header-rows: 1
   :widths: 20 40 40

   * - Tool
     - Purpose
     - Command
   * - **pytest**
     - Test runner
     - ``make test`` or ``pytest``
   * - **ruff**
     - Linting + formatting
     - ``make lint`` / ``make format``
   * - **mypy**
     - Static type checking
     - ``make typecheck``
   * - **pre-commit**
     - Git hook automation
     - ``pre-commit run --all-files``
   * - **coverage**
     - Test coverage reports
     - ``pytest --cov=chaotic_pfc``

.. code-block:: bash

    # Run the full quality suite
    make check-all          # lint + format-check + typecheck + test-fast + notebook

    # Individual commands
    make test               # full test suite
    make test-fast          # exclude slow tests (marked @pytest.mark.slow)
    make lint               # ruff check
    make format             # ruff format
    make format-check       # ruff format --check (CI mode)
    make typecheck          # mypy src/chaotic_pfc
    make benchmark          # run performance benchmarks

Testing
-------

Tests live under ``tests/`` as a flat tree, one file per subject (maps,
Lyapunov estimators, sweep kernel, CLI, plotting, and so on), not one file
per source module.

.. code-block:: bash

    # Full suite
    make test

    # Fast subset (excludes parameter sweeps)
    make test-fast

    # With coverage
    pytest --cov=chaotic_pfc --cov-report=term-missing

    # Run specific test file
    pytest tests/test_maps.py -v

    # Run only smoke tests
    pytest -m "not slow" -v

**Test categories:**

* **Unit tests**: verify individual functions with known inputs/outputs.
* **Integration tests**: test the communication pipeline end-to-end.
* **Smoke tests**: run the full CLI with ``--quick-sweep``.
* **Slow tests**: marked with ``@pytest.mark.slow``, run full-resolution
  sweeps. Skipped by ``make test-fast``.

Numba-compiled kernels are tested directly (not mocked).  They are
statistically equivalent to, but not bit-identical with, the pure-Python
fallback (see :ref:`the backend-dependence note <backend-dependence>`).
The versioned ``.npz`` checkpoints are reproduced exactly only with
Numba.

CI/CD
-----

GitHub Actions runs on every push and pull request (``.github/workflows/ci.yml``):

* **Build distribution**: builds the wheel and sdist, verifies their contents
  and generates a CycloneDX SBOM; later jobs reuse the ``dist`` artefact.
* **Lint (Ruff)** and **Type check (mypy)**: static analysis of the codebase
  and of ``src/chaotic_pfc``.
* **Unit tests (pytest)**: full suite on the Python 3.13 and 3.14 matrix, with
  coverage uploaded to Codecov.
* **Minimum versions (SPEC 0)**: installs the declared dependency floors and
  runs the suite.
* **Static analysis (Semgrep)**: repository-specific rules.
* **Contract fuzzing (pure Python)** and **RuntimeWarning gate**: the contract
  and kernel suites with ``NUMBA_DISABLE_JIT=1``, and the suite with
  ``-W error::RuntimeWarning``.
* **Numba baseline regression** and **Pure-Python fallback (no Numba)**: the
  bit-exact checkpoint baseline and the fallback compatibility suite.
* **Pipeline smoke test**: ``chaotic-pfc run all --no-display --quick-sweep``
  on pushes.
* **Tutorial notebook**: executes ``examples/tour.ipynb``.
* **Performance benchmarks**: advisory base-versus-head comparison on pull
  requests.
* **REUSE compliance**, **Manuscript audit (check-paper)**, **Manuscript PDF
  reproducibility** and **Documentation (Sphinx)**: licence, manuscript,
  manuscript-PDF and strict HTML/EPUB/singlehtml builds.
* **Hashed lock install**, **Dependency audit (pip-audit)**, **Workflow audit
  (zizmor)** and **Secret scan (gitleaks)**: supply-chain and repository
  integrity checks.

On ``git tag v*`` push, the ``release-testpypi`` job publishes the wheel and
sdist to TestPyPI and the ``release-pypi`` job publishes the same artefacts to
PyPI, both via OIDC trusted publishing (see ``RELEASING.md``).

Documentation
-------------

The documentation is built with Sphinx and hosted on Read the Docs.
Output goes to ``docs/_build/html/`` (English) and
``docs/_build/html/pt_BR/`` (Portuguese).

.. code-block:: bash

    # Build English HTML          → _build/html/
    make docs

    # Build Portuguese HTML       → _build/html/pt_BR/
    make docs-pt

    # Build both languages at once
    make docs-all

    # Build English PDF
    make docs-pdf

    # Build Portuguese PDF
    make docs-pdf-pt

    # Build English EPUB
    make docs-epub

    # Build Portuguese EPUB
    make docs-epub-pt

    # Open in browser
    firefox docs/_build/html/index.html
    firefox docs/_build/html/pt_BR/index.html

To update translations after changing English sources:

.. code-block:: bash

    cd docs
    make gettext                          # extract .pot templates
    make update-po                        # merge into pt_BR .po files
    # edit docs/locale/pt_BR/LC_MESSAGES/*.po as needed

Documentation sources are in ``docs/`` as reStructuredText (``.rst``).
Translations (Brazilian Portuguese) are in
``docs/locale/pt_BR/LC_MESSAGES/`` as Gettext ``.po`` files.
API reference pages are **not** translated: they stay in English
because they are auto-generated from Python docstrings.

Code style
----------

The project follows these conventions:

.. list-table::
   :header-rows: 1

   * - Aspect
     - Convention
   * - Line length
     - 100 characters (ruff formatter)
   * - Quotes
     - Double quotes (ruff formatter default)
   * - Docstrings
     - NumPy-style, consumed by Sphinx with napoleon
   * - Typing
     - Full type annotations (enforced by mypy)
   * - Commit messages
     - Conventional Commits (``feat``, ``fix``, ``docs``, ``test``, ``chore``, ``ci``, ``refactor``)
   * - Language
     - Code and docstrings in English; figure labels bilingual (pt / en)

.. code-block:: bash

    # Run all formatters
    make format

    # Verify formatting (CI mode)
    make format-check

    # Run all quality checks
    make check-all
