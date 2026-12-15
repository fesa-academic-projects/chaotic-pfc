# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking
- The ``.npz`` sweep checkpoints use the API vocabulary: the ``coef`` key
  (number of coefficients) is ``num_taps_grid`` and ``wcorte`` is
  ``cutoff_grid``. ``load_sweep`` rejects the old keys and pickled metadata:
  files written before 0.9 must be opened with ``chaotic-pfc 0.8`` and saved
  again.
- `requires-python` is now `>=3.13` (SPEC 0): Python 3.12 is no longer
  supported. The dependency floors are NumPy 2.2, SciPy 1.15 and Matplotlib
  3.11, and a CI job installs exactly those minimums and runs the suite.
- The standalone manuscript and sweep scripts were replaced by packaged CLI
  subcommands: `chaotic-pfc paper numbers|audit|figures` and
  `chaotic-pfc checkpoints regenerate|compare|per-ic|stats`. The
  `chaotic-pfc run paper-figures` command still renders the camera-ready
  figures. `tools/` now holds only repository checks, benchmarking and review
  scripts.
- The JCIS manuscript moved from `jcis/` to `articles/jcis/`; the frozen
  VIII SIMAC record lives in `articles/simac/`. The `make` targets keep their
  names (`paper-pdf`, `paper-diff`, `check-paper`, `jcis-figures`).
- `chaotic-pfc run sweep beta-sweep` writes to `data/sweeps/kaiser/` (the
  layout `run all` and the analysis tools read) instead of `data/sweeps/beta/`.
- The 4-D pole-filtered Lyapunov estimator `lyapunov_max` is renamed
  `lyapunov_max_pole_filtered`; the name `lyapunov_max` now denotes the generic
  estimator for an arbitrary map.
- Old-to-new parameter and function names:

  | Function | Old | New |
  |---|---|---|
  | `henon_standard` | `a`, `b` | `alpha`, `beta` |
  | `henon_order_n` | `a`, `b` | `alpha`, `beta` |
  | `transmit`, `transmit_order_n` | `a`, `b` | `alpha`, `beta` |
  | `receive`, `receive_order_n` | `a`, `b` | `alpha`, `beta` |
  | `HenonConfig` | `a`, `b` | `alpha`, `beta` |
  | `run_sweep`, `precompute_fir_bank` | `orders`, `cutoffs` | `num_taps_grid`, `cutoff_grid` |
  | `plot_classification_interleaved`, `plot_heatmap_continuous` | `orders`, `cutoffs` | `num_taps_grid`, `cutoff_grid` |
  | `SweepResult` (attributes) | `.orders`, `.cutoffs` | `.num_taps_grid`, `.cutoff_grid` (the `.npz` keys are `num_taps_grid`/`cutoff_grid`) |
  | `beta_summary` | `dict[str, dict[float, dict]]` | `dict[str, dict[float, BetaPoint]]` (`BetaPoint` TypedDict) |
  | `quick_sweep_params` | positional 4-tuple | `QuickSweepParams` NamedTuple (`num_taps_grid_lp`, `num_taps_grid_hp`, `cutoff_grid`, `params`) with `params` a `QuickSweepConfig` TypedDict |
  | `QuickSweepParams` (fields) | `.orders_lp`, `.orders_hp` | `.num_taps_grid_lp`, `.num_taps_grid_hp` |
- Public functions take their non-leading arguments by keyword only,
  e.g. `henon_standard(steps, *, x0, y0, alpha, beta)`,
  `transmit(message, *, mu, alpha, beta, x0, y0)`,
  `fir_channel(s, *, num_taps, cutoff, window)`; the filter argument order is
  `num_taps` then `cutoff`.
- The remaining public functions that return a mapping carry a named element
  type and keep the mapping: `bootstrap_confidence`, `compare_filter_types`,
  `kaiser_beta_optimal`, `lmax_distribution`, `sweet_spot_per_filter`,
  `top_k_per_filter` (`dict[str, <TypedDict>]`) and `consolidate_kaiser`,
  `load_all_sweeps` (`dict[tuple[str, str], SweepResult]`). Their key set is
  data-dependent (a filter type or a window may be absent), so a fixed-key
  `TypedDict` would over-constrain them.

### Moved
- The package layout is flat. The old modules map to the new ones as follows;
  `chaotic_pfc.analysis` no longer exists.

  | Old module | New module |
  |---|---|
  | `chaotic_pfc.analysis.sweep` | `chaotic_pfc.sweep` |
  | `chaotic_pfc.analysis.stats` | `chaotic_pfc.stats` |
  | `chaotic_pfc.analysis.latex_export` | `chaotic_pfc.stats.latex` |
  | `chaotic_pfc.analysis.sweep_plotting` | `chaotic_pfc.plotting.sweep` |
  | `chaotic_pfc.analysis.sweep_plotting_3d` | `chaotic_pfc.plotting.volume3d` |
  | `chaotic_pfc.sweeps` | `chaotic_pfc.checkpoints` |

### Renamed
- Parameters and fields follow ``snake_case``; the on-disk ``.npz`` metadata
  keys stay unchanged (the sweep burn-in is still stored as ``Nitera``).
  CLI flags use descriptive kebab-case names and the old spellings are
  rejected without aliases.

  | Old | New |
  |---|---|
  | `Nitera` (`LyapunovConfig`) | `n_iter` |
  | `Ndiscard` (`LyapunovConfig`) | `n_discard` |
  | `Nitera` (`SweepConfig`, `run_sweep`, `QuickSweepConfig`) | `n_discard` |
  | `Nmap` | `n_map` |
  | `Nmap_min` | `n_map_min` |
  | `N` (`CommConfig`) | `n_samples` |
  | `N` (`binary_message`, `sinusoidal_message`, `text_message`) | `n_samples` |
  | `--N` (`run comm-ideal`, `run comm-fir`, `run comm-order-n`) | `--n-samples` |
  | `--Nc` (`run comm-order-n`) | `--internal-num-taps` |
  | `--sweeps` (`paper numbers`, `paper audit`, `paper.ftt_audit`) | `--sweep-dir` |
  | `--out-dir` (`paper figures`, `paper.ftt_figures`) | `--output-dir` |
  | `Gz` | `dc_gain` |
  | `SweepResult.h` | `SweepResult.lambda_max` |
  | `SweepResult.h_std` | `SweepResult.lambda_std` |
  | `h` (`classify` and the plot helpers) | `lambda_max` |
  | `h_volume` | `lambda_volume` |
  | `data_dir` (sweep directories) | `sweep_dir` |
  | `LyapunovConfig.data_dir` | `LyapunovConfig.output_dir` |
  | `plotting.figures.C` | `plotting.figures.COLORS` |

### Added
- `SweepResult.v_mean` records the per-cell single-vector mean, and every new
  checkpoint stores `chaos_threshold` and `vonly_margin` in its metadata. The
  diagnostic array lets the golden comparison reconstruct the fallback trigger
  without re-running the estimator.
- A production-path validation test for the unfiltered Hénon map with 25
  initial conditions, adaptive early stopping and seed 42, plus threshold
  regression tests for `classify`, `area_summary` and the checkpoint metadata.
- Mutation testing with `mutmut` for `_validate.py`, `comms/metrics.py`,
  `stats/_ranking.py`, `stats/_summary.py` and `stats/latex.py`, plus a weekly
  advisory workflow. New exporter tests for the consolidated and Kaiser-beta
  tables and extra validator/metric boundary tests raised the killed-mutant
  share from 46.8 % to 59.1 % of all generated mutants.
- Repository guard rails: pre-commit hooks that reject staged edits under
  `data/sweeps/`, `articles/simac/` and `articles/jcis/Figures/` (override with
  `CHAOTIC_PFC_ALLOW_FROZEN=1`) and verify both `SHA256SUMS` manifests,
  importable GitHub rulesets (`.github/rulesets/main.json` and `tags.json`)
  documenting signed commits, linear history, force-push/deletion blocking and
  the required status checks, and repository tests for README rendering,
  shared lock pins and translation invariants.
- `.semgrep/chaotic-pfc.yml` with one rule per past incident (unsafe
  `allow_pickle`, `_sweep_kernel` float cast, NumPy `round` over percentages,
  `N_s` stored as `N_z`, swallowed exceptions, global `np.seterr`), a CI
  *Static analysis (Semgrep)* job, and the `S`, `NPY`, `PERF` and `PT` Ruff
  rule families.
- `tests/test_golden_tables.py` and the *Manuscript tables (LaTeX)* CI job:
  regenerate every `data/analysis_output/tables/**/*.tex` from the versioned
  `.npz` files and compare byte for byte, then compile each table inside the
  pinned TeX Live image (`booktabs`, `longtable`, `amsmath`, `graphicx`).
- `TestThreadDeterminism`: `run_sweep` produces bit-identical `lambda_max`,
  `lambda_std` and `n_iters_used` with one Numba thread and with the maximum
  available.
- `tests/test_metamorphic.py`: spectrum-sum identity (`sum(lambda) = mean
  log|det J|`) for the 2-D and expanded filtered Hénon maps, a 50-digit
  `mpmath` reference for `_fixed_point_positive` (4 ulp), and the positional
  invariance of the sweep kernel under a consistent cutoff/FIR/perturbation
  permutation.
- `tests/test_contract.py`: Hypothesis-based contract fuzzing that discovers
  every function in `chaotic_pfc.__all__` and checks that each call with valid
  or mutated arguments ends in a coherent return or a domain error. Markers
  `contract` (normal CI) and `contract_deep` (weekly workflow), plus a CI job
  that runs the contract and kernel suites with `NUMBA_DISABLE_JIT=1`.
- `tests/test_docstrings.py` checks the NumPy-style docstring sections and that
  every public signature parameter is documented.
- `on_divergence: Literal["nan", "warn", "raise"] = "nan"` keyword-only policy
  across `henon_*`, `lyapunov_*`, `transmit*`, `receive*` and `run_sweep` (where
  `"warn"` and `"raise"` apply only when all grid cells diverge).
- `chaotic_pfc.errors` (`ChaoticPFCError`, `InvalidParameterError`,
  `DivergenceError`, `DivergenceWarning`) and boundary validation
  (`chaotic_pfc._validate`) across all public API functions in
  `chaotic_pfc.__all__`.
- A `minimums` CI job installs the SPEC 0 floors (Python 3.13, NumPy 2.2,
  SciPy 1.15, Matplotlib 3.11) and runs the whole suite; a `release-pypi` job
  publishes to PyPI with OIDC Trusted Publishing on `v*` tags, after
  `release-testpypi`.
- Security and compliance: `SECURITY.md`, `CODEOWNERS`, CodeQL (Python) and
  OpenSSF Scorecard workflows, REUSE (`LICENSES/`, `REUSE.toml`, `reuse lint`
  in CI), `codemeta.json` and `.zenodo.json`.
- `make paper-pdf` compiles the manuscript inside the pinned image
  `texlive/texlive@sha256:acd65bd2…` (TeX Live 2026; needs Docker or Podman, and
  `make setup` warns when neither is installed), so `articles/jcis/article.pdf`
  is byte-reproducible; `make paper-pdf-local` builds a system-TeX-Live preview
  into `articles/jcis/build/` (gitignored). The CI job *Manuscript PDF
  reproducibility* rebuilds the PDF in the same image and requires it to be
  byte-identical to the versioned file.
- `articles/simac/SHA256SUMS` pins the two frozen SIMAC PDFs and the two
  reconstructed `.docx` files, with `tests/test_simac_manifest.py` validating
  the manifest on every test run.
- Audit check **C8** (`chaotic-pfc paper audit --sweep-dir data/sweeps`) verifies
  that every number cited in the Results and the Final Remarks matches a
  `paper numbers` label (compared as half-up roundings), with a documented list
  of intentional ignores. `make check-paper` passes `--sweep-dir data/sweeps`,
  so the check runs in the manuscript-audit CI job.
- `chaotic-pfc paper numbers|audit|figures` and
  `chaotic-pfc checkpoints regenerate|compare|per-ic|stats`: the manuscript and
  sweep tooling lives in the package (`chaotic_pfc.paper`,
  `chaotic_pfc.checkpoints`) and is driven from the CLI; the DOI whitelist
  ships as package data and is read with `importlib.resources`.
- `data/sweeps/SHA256SUMS`, the sha256 of the 184 checkpoints, rewritten by
  `chaotic-pfc checkpoints regenerate` and verified by an always-on test.
- `articles/`: the JCIS manuscript under `articles/jcis/` and the frozen
  VIII SIMAC record (its PDFs, the reconstructed `.docx` files, and an errata)
  under `articles/simac/`.
- CI: a `paper-check` job (`make check-paper` on push and PR), a weekly
  `linkcheck` workflow, and a `build` job whose wheel/sdist is reused by every
  other job and by the release.
- `make setup` (venv + extras + pre-commit hooks + optional-tool checks) and
  `make install` aligned with the README.
- CLI conventions: global `--debug` (or `$CHAOTIC_PFC_DEBUG=1`, full traceback),
  `--quiet`/`-q`, `--color {auto,always,never}` (an explicit value wins; `auto`
  honours a non-empty `$NO_COLOR`), `--no-progress`, and a help string on every
  argument. Long operations (`checkpoints regenerate`, `run all`,
  `sweep compute`, `run sweep beta-sweep`, `paper numbers`) print an
  `index/total label` progress counter to stderr only when stderr is a terminal
  and neither `--quiet` nor `--no-progress` was passed (never on stdout, even
  with `--json`). `checkpoints regenerate --dry-run` lists what would be
  regenerated without writing anything.
- `.editorconfig` and a pull-request template.
- Regression and validation tests for the sweep kernel: the partial-divergence
  rule, the non-finite Hann/Bartlett filters at `N_s = 2`, the adaptive
  early-stop streak, and the frequency response of the designed filters.
- `fallback_mode` policy for the hybrid Lyapunov estimator (`0`, `1`, `2`),
  with `1` (full-spectrum recomputation of marginal cells) as the default.
- `tests/test_cli_paper_checkpoints.py` covering the new CLI groups.
- `data/sweeps/ENVIRONMENT.json` recording the stack that regenerated the 184
  checkpoints, with `tests/test_sweep_environment.py` pinning the lock file, the
  `num_taps_grid` field of the checkpoints and a byte fingerprint of the
  `scipy.signal.firwin` coefficient banks.
- Tests for the manuscript tooling (`tests/test_paper_tools.py`) on a synthetic
  sweep tree: `paper numbers` (every section), the `paper.figures` generators
  and `run paper-figures`.
- A `no-numba` CI job and tests covering the pure-Python fallback: the
  `_compat` shims (Numba absent) and the sweep-kernel paths.
- Kernel-anchor tests: the standard Hénon map (~0.419, Sprott) and the analytic
  `alpha=2, beta=0` map (conjugate to the logistic map at `r=4`, `ln 2`).
- Frequency-response tests for every window of the catalogue times the four
  filter types, and a fallback-mode class-stability test on the baseline
  configurations.
- `lyapunov_spectrum(iterate, jacobian, x0)` and `lyapunov_max(...)`: a public,
  map-agnostic Lyapunov estimator with doctests and tests against the standard
  Hénon map and the analytic `alpha=2, beta=0` map (`ln 2`).
- `OrbitClass` (`IntEnum`): the `classify` codes `-1`/`0`/`2` have names
  (`PERIODIC`/`CHAOTIC`/`DIVERGENT`); the values are unchanged.
- `run_sweep(fir_bank=...)` and `run_sweep(fir_design=...)`: sweep a
  user-supplied FIR coefficient bank or design function, validated and
  documented (FIR only).
- `chaotic_pfc._formulas`: the single definition of the cancellation-free
  positive fixed point and the 2-D Hénon step used by the kernel and the
  Python code.
- Package metadata: `Changelog` and `Documentation` project URLs in
  `pyproject.toml`.

### Changed
- The sweep CLI group is `chaotic-pfc checkpoints` with the `regenerate`,
  `compare`, `per-ic` and `stats` subcommands. Its `stats --sweep-dir` help
  reports the default path.
- Chaos classification uses the named boundary
  `LAMBDA_CHAOS_THRESHOLD = 5e-3` instead of zero. The hybrid full-spectrum
  fallback is centred on that boundary (`|lambda - theta| < _VONLY_MARGIN`),
  and every user-facing class label reads non-chaotic or divergent.
- The default Kaiser grid runs from beta 0.5 to 20.0 in steps of 0.5, so
  `chaotic-pfc run all` and `chaotic-pfc run sweep beta-sweep` cover the 184
  canonical configurations. `chaotic-pfc run all --dry-run` lists them.
- Documentation refers to the 184 canonical checkpoints and the 184-entry
  full ranking. No numeric values from `tab_sweet_spots.tex` are quoted in
  `README.md`, `docs/` or this changelog; the table is cited by name only.
- Window-agreement statistics exclude grid points whose FIR coefficients are
  non-finite (two-tap Hann and Bartlett), while maps and counts keep those
  points as divergent.
- Supply-chain tools no longer share the development environment: `semgrep`
  was removed from the `dev` extra and from the hashed lock (run with
  `uvx semgrep==1.181.0` in CI), `pip-audit` is clean without exceptions, and
  `gitleaks` is the official binary at 8.30.1 with a verified SHA-256 checksum
  (`gitleaks git --redact --exit-code 1`).
- `requirements-lock.txt` pins every distribution with SHA-256 hashes
  (`pip-compile --generate-hashes`) and is installed with
  `pip install --require-hashes`. The scientific-core versions match
  `data/sweeps/ENVIRONMENT.json`.
- Supply-chain checks include a `--require-hashes` lock-install job,
  `pip-audit` over the lock, `zizmor` over the workflows (checkout credentials
  are not persisted and caches are read-only), and `gitleaks` over the history.
  The release build emits a CycloneDX SBOM and an
  `actions/attest-build-provenance` attestation for the wheel and sdist.
- `save_sweep` serialises `metadata` as a JSON string (`dtype='<U'`) rather
  than a pickled `object` array, and `load_sweep` always opens archives with
  `allow_pickle=False`. A pickled object array is rejected with `ValueError`
  and is never deserialised. `checkpoints.report` delegates to `load_sweep`.
- `run_sweep` records `bandwidth` in `SweepResult.metadata` for newly generated
  sweeps, and `chaotic_pfc.paper.numbers` reads `bandwidth` from metadata with
  a `0.05` fallback for the existing checkpoints. The in-memory metadata key
  for the sweep burn-in is `n_discard`; the persisted key remains `Nitera`.
- The `[fast]` extra floor is `numba>=0.61.2` (the first Numba release with
  both Python 3.13 wheels and `numpy<2.3,>=1.24` support), pinned as
  `numba==0.61.2` in the `minimums` CI job.
- Regenerated the reference LaTeX analysis tables under
  `data/analysis_output/tables/{pt,en}/` with
  `chaotic-pfc run analysis export-tables`, adding the previously missing
  `en/` directory and reflecting the `N_z = N_s - 1`, `longtable` and
  `ROUND_HALF_UP` fixes.
- Dependencies were updated to the latest stable compatible with the SPEC 0
  floors: NumPy 2.5.4, SciPy 1.18.1, Numba 0.68.0, llvmlite 0.50.0, Matplotlib
  3.11.2 (plus the dev/docs stacks); `requirements-lock.txt` was regenerated
  from the new environment. The 184 sweep checkpoints were regenerated with the
  new kernel: **no number changed** (`checkpoints compare`: 0 class changes,
  `max |Δλ| = 0`; `paper numbers`: 0 diffs; the JCIS figures and the exported
  tables are byte-identical).
- The Brazilian-Portuguese filter names in the exported LaTeX tables are plural
  (`Passa-baixas`, `Passa-altas`); the eight tables under
  `data/analysis_output/tables/pt/` were regenerated (all numbers unchanged,
  and the JCIS/SIMAC figures are untouched).
- All GitHub Actions are pinned by commit SHA (with a version comment), and
  every workflow declares `permissions: contents: read` at the top, granting
  extra scopes (`id-token: write`, `security-events: write`) only to the jobs
  that need them.
- `pyproject.toml` uses a PEP 639 licence expression and `license-files`, the
  `Typing :: Typed` classifier and a minimal `build-system`
  (`setuptools>=77`); CI checks the sdist/wheel contents. REUSE declares
  BSD-3-Clause for the whole tree.
- Dependabot groups NumPy, SciPy and Numba into a single `scientific-core`
  pull request, separate from the other dependencies.
- Tests were split by subject (`tests/test_sweep_*.py`, adaptive/fallback tests,
  CLI tests), and the package internals were split into private modules behind
  the public API.
- The release jobs run only after `lint`, `typecheck`, `test` and `baseline`
  pass on the tag (those jobs no longer skip tags), and they publish the
  artefact built once by `build`.
- `chaotic-pfc paper audit` fails with exit code 1 and
  `error: missing input file …` when the `.tex` or `.bib` does not exist
  (it previously printed a warning and exited 0).
- `chaotic_pfc.paper.audit` and `chaotic_pfc.paper.numbers` import each other
  normally (no `tools/` sibling loading); the JCIS classification panels are
  defined once and shared with `chaotic-pfc run paper-figures`.
- `make paper-pdf`'s `SOURCE_DATE_EPOCH` is stable across the
  `jcis/` → `articles/jcis/` move, so the committed PDF is unchanged.
- The Lyapunov sweep kernel inlines the cancellation-free positive fixed point
  (`2α / ((1−β) + √((1−β)² + 4αG²))`), stable as `G → 0`.
- The 184 versioned sweeps in `data/sweeps/` were regenerated with the current
  kernel; `tests/test_sweep_regressions.py` reproduces four frozen
  configurations bit for bit with Numba and `fallback_mode=1`, and
  `make regen-sweeps` checks the full tree.
- `requirements-lock.txt` is aligned to the environment that regenerated the
  184 checkpoints (`data/sweeps/ENVIRONMENT.json`), and includes `hypothesis`
  so the test suite (and the bit-exact baseline) runs from the lock.
- The shared figure-writing helper lives in `chaotic_pfc._figure_io`, so the
  sweep and plotting layers share reproducible SVG output without private
  cross-package imports (`tests/test_layering.py`).
- The expected overflow of the diverging map in the pure-Python loops
  (`transmit`/`receive` and the `henon_*` iterators) is silenced with
  `np.errstate`; the Numba kernels never emitted the warning.
- Every CLI command routes expected failures through the `guard` helper
  (one-line `error: …` on stderr, exit code 1); an unreadable `.npz` reports
  `invalid or corrupted checkpoint: <path>`, and `paper numbers` filters the
  expected SciPy `firwin` `RuntimeWarning` and explains it on stderr.
- `mypy --strict` is enforced across `src/chaotic_pfc` (`strict = true`, plus
  `--strict` in the `typecheck` Makefile target and the CI job). The only
  overrides are third-party `numba`/`scipy`/`matplotlib` stubs.
- `classify` returns an `NDArray[np.int64]` array carrying the `OrbitClass`
  codes (it returned `float64` before); the classification figures are
  unchanged.
- Public API array annotations carry the concrete element type:
  `NDArray[np.float64]` for states, signals, coefficients, cutoffs and
  exponents and `NDArray[np.int64]` for the tap counts and the
  `classify`/`OrbitClass` codes. Only the `eigenvalues` fields keep
  `NDArray[Any]`, because they are real or complex depending on the Jacobian.
- `save_figure` writes reproducible SVGs (fixed hash salt, no Date or Creator
  metadata), so regenerating a figure without data changes does not alter the
  file. The standard Hénon attractor title uses `alpha` and `beta`, and the
  versioned attractor SVGs were regenerated.
- `CommConfig.N` is now `CommConfig.n_samples`, matching the signal and
  transmission APIs; the CLI defaults, namespace builder, articles scripts and
  documentation were updated. The sweep burn-in field is `n_discard` across
  `run_sweep`, `SweepConfig` and `QuickSweepConfig`.
- CLI flags use descriptive names throughout (`--n-samples`,
  `--internal-num-taps`, `--sweep-dir`, `--output-dir`), and every help string
  is capitalised and punctuated.

### Removed
- The manuscript table exporters (`export_*_table`,
  `export_consolidated_*`) and `export_summary_json` from the top-level
  namespace. They remain in `chaotic_pfc.stats.latex` and
  `chaotic_pfc.stats`.
- The 0.8 keyword names `a=`/`b=` on `henon_standard` and
  `orders=`/`cutoffs=` on `run_sweep`. Pass `alpha=`/`beta=` and
  `num_taps_grid=`/`cutoff_grid=` instead.
- Legacy pickle support in `load_sweep`: `trust_legacy_pickle`, the compiled
  `_trusted_checkpoints` anchor, the `coef`/`wcorte` key fallbacks and
  `UntrustedDataError`. Checkpoints are always opened with
  `allow_pickle=False`.
- `henon_fir_sequence`, deprecated since 0.8. Use `henon_order_n` with
  pre-computed FIR coefficients.
- The unused `SweepConfig` fields `order_lo`, `order_hi`, `default_window`,
  `default_filter_type`, and `fig_fmts`.
- The unused `fig_comm_bandlimited` and `fig_comm_ideal` paper figure helpers
  and `validation_ns1` from `paper.numbers`.

### Fixed
- `--quiet` suppresses the status messages of `checkpoints` and the figure
  generators; requested reports and tables still go to stdout.
- The `main` ruleset names the real job contexts (`Compile every exported
  table`, `Analyze (python)`), and a repository test fails when a required check
  has no matching `pull_request` job without `paths` filters. `RELEASING.md`
  documents that the review-count rule needs more than one active maintainer or
  explicit bypass actors.
- The checkpoint loader never deserialises pickles: it opens every archive with
  `allow_pickle=False` and raises a clear `ValueError` for a pickled object
  array, without running its payload. A Semgrep rule forbids
  `allow_pickle=True` in `src/`.
- `lmax_statistics` short-circuits constant samples (zero variance) instead of
  letting scipy's BCa emit an invalid-divide `RuntimeWarning`, and wraps the
  remaining BCa arithmetic in `np.errstate`.
- `precompute_fir_bank` and `fir_channel` silence the expected `firwin`
  invalid-divide for two-tap Hann/Bartlett windows at the source (those cells
  are classified as divergent on purpose).
- The sweep-plotting tests close every pyplot figure, eliminating the
  "more than 20 figures" `RuntimeWarning`. A CI job runs the fast suite with
  `-W error::RuntimeWarning`.
- `chaotic-pfc run analysis plot-chaotic-map` and `plot-chaotic-density` no
  longer print a `.png` output line when only the `.svg` figure is written.
- `load_all_sweeps` keys its in-memory cache by
  `(resolved_dir, ((name, mtime_ns, size), ...))` and returns a shallow copy of
  the cached mapping so caller mutations or new `.npz` files do not serve stale
  entries.
- `estimate_delay` reuses the zero-lag dot-product correlation (with the
  zero-norm guard) for `corr_at_zero` instead of calling `np.corrcoef`, and
  `comm_metrics` raises `ValueError` when `delay < 0` or fewer than
  `bit_period` samples remain.
- `transmit_order_n` validates `len(fir_coeffs) >= 3` with `ValueError`
  (matching `henon_order_n` and `receive_order_n`) and both `transmit_order_n`
  and `receive_order_n` silence overflow/invalid `RuntimeWarning`s on diverging
  trajectories.
- `_sample_ics` orders interval bounds with `np.minimum`/`np.maximum` so
  negative fixed-point components do not raise `ValueError: low >= high` in
  `rng.uniform`, and `lyapunov_henon2d`, `lyapunov_max_ensemble` and
  `lyapunov_henon2d_ensemble` validate `perturbation > 0`.
- `_lyapunov_spectrum` runs inside `np.errstate(over="ignore",
  invalid="ignore")`, returns `np.full(dim, np.nan)` immediately when the state
  or `J @ W` becomes non-finite, and documents the QR column ordering in
  `lyapunov_spectrum` and `lyapunov_max`.
- Replaced deprecated `Colormap.set_bad` and `Colormap.set_under` calls in
  `chaotic_pfc.plotting.sweep` with `cmap.with_extremes(bad=...,
  under=...)`.
- `chaotic_pfc.plotting.figures.latex_available` and `setup_rc` run a lazy,
  cached render probe with `text.usetex=True` and the project `mathptmx`
  preamble instead of only checking `shutil.which("latex")`, falling back to
  STIX mathtext when the TeX installation is incomplete.
- `_warmup_kernel` passes `int64` tap counts (matching `run_sweep` so Numba
  compiles `_sweep_kernel` once) and bounds the warmup cutoff count with
  `min(3, len(cutoffs_arr))` so grids with fewer than 3 cutoffs do not index
  out of bounds.
- Benchmarks were updated to the 0.9 public API names (`alpha`/`beta`,
  `lyapunov_max_pole_filtered`, `num_taps_grid`/`cutoff_grid`, `n_discard`) and
  CI runs a `pytest benchmarks --benchmark-disable -q` smoke step.
- `chaotic_pfc.stats` uses `Decimal` with `ROUND_HALF_UP` from exact integer
  counts (shared with `paper.numbers`) instead of NumPy round-half-to-even, so
  half-way percentages (such as `434/4000 = 10.9%` and `149/2000 = 7.5%`) match
  the manuscript tables.
- `chaotic_pfc.checkpoints.report` and `chaotic_pfc.paper.numbers` share a
  single `WINDOW_SIDELOBE_DB` table (13/27/32/43/58/92 dB, Harris sidelobe
  levels), fixing the inverted Hann/Hamming rank order in
  `chaotic-pfc checkpoints stats`.
- `export_full_ranking_table` and `export_consolidated_full_ranking` emit
  valid LaTeX `longtable` syntax with the column specification `{col_spec}` and
  place `\caption` and `\label` followed by `\\` inside `\begin{longtable}`.
- `sweet_spot_per_filter` and `optimal_parameters` record the filter order
  `N_z = N_s - 1` instead of the tap count `N_s` (`num_taps_grid[i]`).
- The pure-Python Lyapunov wrappers (`chaotic_pfc.dynamics.lyapunov`) keep their
  own NumPy Hénon step and fixed point. The shared compiled `_formulas`
  versions differ by ~1 ULP (first divergence at iteration 6750, amplified by
  the chaotic map) and moved the single-seed validation value from
  `0.41756661` to `0.42280037`. The sweep kernel keeps the shared compiled
  formula, so the versioned `.npz`, the `paper numbers` and the bit-exact
  baseline are unchanged; `tests/test_lyapunov_regression.py` pins the
  published values.
- Every bibliography entry carries an identifier: `Sprott2003` and
  `Oppenheim2009` (books with no publisher DOI) keep their ISBN and gained a
  publisher URL, and `articles/jcis/article.pdf` was rebuilt.
- `make check-paper` scans the article figure tree
  (`--figures articles/jcis/Figures --all-figures`), verifying the 9 SVGs of
  the manuscript; it previously pointed at the unrelated `figures/` tree and
  skipped the scan.
- The CI coverage gate (`--cov-fail-under=75`) is met: the manuscript tooling
  moved into the package is covered by `tests/test_paper_tools.py`.
- The JCIS manuscript (`articles/jcis/article.tex`) no longer ends the
  Subsection IV-B paragraph with the leftover fragment "The lowpass filter
  with"; `articles/jcis/article.pdf` was rebuilt.
- `make paper-pdf` pins `SOURCE_DATE_EPOCH` to the last commit that changed the
  manuscript sources, so the committed `articles/jcis/article.pdf` is
  reproducible across unrelated commits.
- The Hypothesis property tests are reproducible: the strategies in
  `tests/_hypothesis_strategies.py` no longer call the unseeded
  `np.random.default_rng()` (the NaN masks are drawn from Hypothesis), the `ci`
  profile sets `derandomize=True`, and the standard-Hénon property test is
  replaced by a deterministic check of the canonical chaotic point
  (λ_max ≈ 0.41922) plus the invariants λ1 + λ2 = ln|β| and λ1 ≥ λ2 for
  bounded orbits.
- The tag `v0.6.0` points to commit `6231e57` outside `main`, whose message
  reads `release: bump version to 0.5.0`; its contents are those of the 0.6.0
  release.

### Documentation
- Replaced the remaining em dashes in the consolidated full-ranking table
  captions with colons and regenerated the `pt`/`en` reference tables.
- Replaced the em dash in the `mutmut` section comment of `pyproject.toml`,
  keeping the repository free of the character.
- New `docs/security.rst` threat model (assets, trust boundaries, threats and
  mitigations, the eleven security layers, explicit non-goals citing Alvarez
  and Li 2006) and `docs/reliability.rst` FMEA with severity/occurrence/
  detection/RPN, a detection test or job per row, and lessons from Therac-25
  and Ariane 501. Both pages have complete pt-BR catalogues and `SECURITY.md`
  lists 0.9.x support, the threat-model link and response targets.
- Updated `checkpoints.report` usage and function references,
  `.github/pull_request_template.md`, `CONTRIBUTING.md` (`checkpoints compare
  --old/--new`, `paper numbers --sweep-dir`), `comms.channel` channel count
  (five), `docs/contributing.rst` (`_pkg_version` and the `[dev]` extra), and
  `README.md` / `README_pt-BR.md` (SVG-only figure output and migration notes).
- The pt-BR catalogue checks fail on an entry whose `msgstr` equals its
  `msgid` unless it is listed in `docs/locale/pt_BR/translation-exceptions.txt`,
  on forbidden glossary terms (`taps`, `esfera`, singular `passa-baixa`, and the
  pt-PT forms `partilh*`, `secç*`, `registad*`, `ficheir*`, `utilizador*`,
  `ecrã`), and on line-break, math-content or markup-count divergences from the
  source. The 7 formula blocks with literal `\n` were fixed, formulas and
  markup in the catalogues were restored, and the English and pt-BR HTML pages
  have matching element counts.
- The narrative documentation follows the Diátaxis split (Tutorial, How-to
  guides, Reference, Explanation); the tutorial is self-contained and the main
  public functions (`henon_standard`, `classify`, `precompute_fir_bank`,
  `run_sweep`, `load_sweep`, `transmit`, `receive`, `lyapunov_spectrum`, …)
  carry executable doctests run by `make docs-strict` (25 tests).
- A terminology glossary (English + pt-BR, with the forms to avoid) was added to
  `docs/symbols.rst`, and the narrative pages were corrected against the
  approved PFC, JCIS and SIMAC manuscripts (stale facts, bibliography entries,
  terminology and safety wording).
- Corrections in the algorithm pages: the estimator narrative describes the
  production path (single tangent vector renormalised every ten iterations plus
  the full-spectrum fallback for marginal cells), the reproducibility section
  names SciPy's `firwin`, the adaptive early-stop documents its measured
  horizon, and the fallback section records the full-grid Table II measurement
  and the `C8` cost; the stale "CI only smoke-tests" claim was fixed.
- The README documents the project scope, the global CLI flags and the 0.9
  migration table (linked to this changelog), corrects the `paper numbers`
  example, documents the `CHAOTIC_PFC_RUN_BASELINE` baseline, `python3`, the
  LaTeX/Inkscape toolchain and the badges, and restores the Markdown blank
  lines and Read the Docs links. `docs/usage.rst` gains the same CLI/API
  sections.
- The API reference lists packages (`chaotic_pfc.dynamics`, `comms`, `sweep`,
  `stats`, `plotting`, `config`, `errors`, `cli`) recursively, with package
  landing pages that do not duplicate the submodule reference.
- `make docs-strict` and the CI *Documentation* job build the English HTML,
  EPUB and single-page HTML formats with warnings as errors, like Read the
  Docs, and run the doctests and pt-BR catalogue checks.
- `docs/conf.py`: `nitpick_ignore_regex` covers external libraries and
  NumPy-style type/`shape` tokens; references to project symbols are qualified
  in the source, and the `n_initial` special case was removed by writing the
  shape as a literal.

## [0.8.0] - 2026-09-13

### Added
- Property-based testing with Hypothesis: 11 invariants for Hénon maps, Lyapunov exponents,
  signals, area summaries, and Kaiser consolidation (`tests/test_properties.py`).
- Custom Hypothesis strategies in `tests/_hypothesis_strategies.py` and profiles
  (`dev` / `ci`) in `tests/conftest.py`.
- Scientific validation tests against Wolf et al. (1985) and Sprott (2003) with
  reference tables in `docs/validation.rst`.
- Tutorial notebook (`examples/tour.ipynb`, ~1 min) covering Hénon maps, Lyapunov
  exponents, filtered chaos, Pecora-Carroll communication, and parameter sweeps.
- CI job (`notebook`) that executes `examples/tour.ipynb` on every push.
- Algorithm documentation pages: Lyapunov computation (`source/algorithms/lyapunov.rst`),
  parameter sweep (`source/algorithms/sweep.rst`), FIR filter design
  (`source/algorithms/fir_design.rst`).
- `docs/testing.rst` and `docs/tutorial.rst` documentation pages.
- Mathematical symbol glossary (`docs/symbols.rst`) mapping every symbol used in the
  library to its definition and source modules.
- References sections citing Hénon (1976), Pecora-Carroll (1990), Wolf (1985),
  Sprott (2003), Fontes-Eisencraft (2016), and Borges-Eisencraft (2022) in key
  public docstrings.
- Complete Brazilian Portuguese translations for all 13 narrative documentation
  pages via `docs/locale/pt_BR/LC_MESSAGES/`.
- API reference translation policy: auto-generated docstrings kept in English only
  with an explanatory note in `api/index.rst`.
- Performance benchmarks with pytest-benchmark: 9 tests covering Hénon maps,
  Lyapunov exponents, and mini-sweeps with v0.7.0 baseline.
- `area_summary()`, `lmax_statistics()`, `rank_configurations()`, `top_k_per_filter()`,
  `sweet_spot_per_filter()`, `consolidate_kaiser()`, `kaiser_beta_optimal()` in `stats.py`.
- `AreaSummary`, `LmaxStats`, `ConfigRank`, `SweetSpot`, `KaiserBetaOptimal` TypedDicts.
- Bilingual LaTeX table export (`latex_export.py`): 8 exporters covering top-k,
  extended top-k, full ranking, sweet spots, beta-optimal, and consolidated Kaiser.
- CLI subcommand `chaotic-pfc run analysis export-tables` with `--lang pt|en|all`.
- Chaotic union and density cross-sweep figures (`plot_chaotic_map`, `plot_chaotic_density`).
- LaTeX auto-detection in `setup_rc()` with mathtext fallback for systems without LaTeX.
- Interleaved layout in `plot_heatmap_continuous` and `plot_difficulty_map`.
- `validate-pyproject` pre-commit hook.
- Python 3.14 support in CI and classifiers.
- ASCII text-message generator (`text_message`) encoding a string as an NRZ BPSK
  bit stream, and a `--text` flag on `comm-ideal`, `comm-fir`, and `comm-order-n`
  (default `"hello"` via `CommConfig.message_text`).
- `chaotic-pfc run paper-figures` subcommand rendering the SIMAC and JCIS
  camera-ready figures at their final printed size; it replaces the standalone
  `tools/paper_figures.py` script.
- `CITATION.cff` (CFF 1.2.0) listing the five authors with ORCIDs, plus a
  `cffconvert` pre-commit hook validating it.

### Changed
- `CHANGELOG.md` fully conforms to Keep a Changelog 1.1.0 with reference links.
- `pyproject.toml`: description, keywords, and classifiers tightened to reflect the
  Pecora-Carroll scope; `hypothesis` in `[dev]` extra; `nbsphinx` + `jupyter` in
  `[docs]` extra.
- `docs/conf.py`: `nbsphinx` extension added; `nbsphinx_execute` set to `"always"`
  so the tour notebook renders with outputs on Read the Docs.
- Default figure format changed from PNG+SVG to SVG-only (`SweepConfig.fig_fmts`,
  `plot_all` fmt, CLI `--fmt` default).  PNG available via `--fmt png`.
- `tour.ipynb`: code cells use English-only strings; LaTeX equations use proper
  display/inline modes; Pecora-Carroll communication demo added; bilingual
  structure cleaned up (H1 EN + H2 PT-BR, `---` separators, no `/` mixed labels).
- `henon_fir_sequence` deprecated (no callers; superseded by `henon_order_n`).
- TCC renamed to PFC across all layers (English source, Python help strings,
  Portuguese translations).
- Prose em-dashes replaced with commas, colons, or parentheses in both English
  `.rst` sources and Portuguese `.po` translations.
- 374 tracked PNG figures removed from version control; `optimize-png` pre-commit
  hook removed (optimize-svg kept, manual stage only).
- Generated Plotly 3-D HTML figures removed from version control (4 files, ~15 K lines).
- Orphan `algorithms/` i18n folder removed (stale leftovers from a previous refactor).
- `_save_both` renamed to `_save_svg`; hardcoded PNG paths removed from plotting code.
- `nbsphinx_execute` changed from `"never"` to `"always"`.
- `analysis_output/` output files moved to `data/analysis_output/tables/{pt,en}/`.
- `--lang` flag aligned with other subcommands (`pt`/`en` instead of `pt_BR`).
- LaTeX tabular tables use `\resizebox{\textwidth}{!}`, `\footnotesize`, and
  `\setlength{\tabcolsep}{4pt}` for A4 fit.
- CI test job uses `--hypothesis-profile=ci`.
- Default bandwidth narrowed from 0.2 to 0.05 across the sweep pipeline.
- README (both languages): updated description, scope, validation wording, and
  BibTeX citing section.
- `np.random.seed` replaced with `np.random.default_rng` in benchmarks.
- Pre-commit: ruff bumped to v0.15.14; `validate-pyproject` hook added; mypy
  configured as `language: system`.
- `comm-ideal`, `comm-fir`, and `comm-order-n` transmit the ASCII text message
  instead of a periodic square wave; `to_namespace()` exposes the text so
  `run all` keeps working.
- Minimum supported Python raised to 3.12 (`requires-python`, classifiers, CI).
- Publication typography restored in generated figures: parallel workers
  re-apply `setup_rc()`, and the `usetex` branch loads `mathptmx` so the LaTeX
  and mathtext paths both target Times.
- `sweep plot` meshes rasterized and saved at dpi=600 from `fig.bbox_inches`,
  shrinking SVG size and save time; `sweep plot --all` renders in parallel.
- Sweep kernel sped up: single-vector Lyapunov estimator with hybrid fallback,
  Benettin block reorthonormalisation (K=10), and divergence checks hoisted out
  of the hot loop.
- Remaining PT-BR prose translated (`internals`, `architecture`) and
  double-escaped math in the translations fixed.
- Version, README, and AUTHORS aligned to 0.8.0 and `CITATION.cff`; AUTHORS now
  identifies every contributor by ORCID.

### Removed
- DCSK and EF-DCSK from project scope (module, CLI, i18n keys, SVG figures,
  documentation pages, README sections, source docstring references).
- Joblib/loky references from documentation: the codebase never used joblib;
  parallelism is via Numba ``prange`` only.
- Dead WiFi interferer channel code (`channel_urban`).
- BER mention from `CommConfig` docstring.
- Sentinel value `-1e30` from sweep figures and Lyapunov ensemble data
  (replaced with proper NaN propagation).

### Fixed
- `henon_fir_sequence` uses the generalised Hénon form (a - xf² + b·y, y = x)
  for consistency with the rest of the codebase.
- `receive_order_n` validates `len(fir_coeffs) >= 3`, matching the check in
  `henon_order_n`.
- `henon_standard`, `henon_order_n`, and JIT kernels guard against divergence
  with early NaN propagation.
- `psd_normalised` raises `ValueError` on identically zero input, honouring its
  documented contract.
- `_fixed_point` guards against degenerate filter cases (pole on unit circle,
  near-zero DC gain).
- Lyapunov kernel guards against divergence leaking the `-1e30` sentinel into
  sweep averages; Ns=1 fixed-point offset handled correctly.
- Zero-norm handling unified between kernel (`1e-300` clamp) and public
  API (`1e-300` fallback in `_gram_schmidt`).
- All mypy errors resolved across the codebase (array covariance, TypedDict
  returns, `**kwargs` unpacking, optional imports).
- `_compat.prange` fallback accepts `(start, stop)` signature matching Numba's API.
- Parameter validation added to public APIs: `awgn` SNR, `channel_impulsive`
  probability, `lyapunov` perturbation and iteration counts, `sweep` adaptive
  parameters, `spectral` window name and `kaiser_beta`.
- Corrupted sweep metadata and unknown config paths now surface clear
  `ValueError` instead of cryptic attribute errors.
- `LmaxDistribution` return type aligned with actual implementation.
- `plot_comm_grid` uses explicit sentinel defaults for `y_lim` parameters.
- `receive` and `receive_order_n` guard against `mu=0` division by zero.
- `run_all` sets attractor steps to 50k for dense phase portraits.
- `load_all_sweeps()` Kaiser detection: switched from `kaiser_beta is not None`
  to `result.window == "kaiser"`.
- `top_k_per_filter()` re-ranks entries per filter group instead of preserving
  global rank numbers.
- Sphinx docstring warnings in `lyapunov.py` resolved (`lyapunov_max_ensemble`,
  `lyapunov_henon2d_ensemble`).
- Duplicate Sphinx citation warnings resolved by consolidating `[Citations]` in
  `background.rst`.
- `:option:` replaced with `:code:` in sweep.rst.
- Fixed-point approximation in sweep kernel documented with rationale.
- Welch segment overlap default (`noverlap=None` = 50%) documented in `psd_normalised`.
- `rng=None` non-reproducible behaviour documented in `awgn`.
- Various cross-reference fixes in `transmitter`, `signals`, `channel`,
  `lyapunov`, `config`, and `sweep_plotting` docstrings.
- DCSK references cleaned from all docstrings, READMEs, and documentation pages.
- Numba bindings typed under the new `prange`-as-class stubs.
- Matplotlib stub gaps in the panel-label measurement path silenced for mypy.

## [0.7.0] - 2026-05-10

### Fixed
- FIR circular buffer off-by-one in `henon_fir_sequence`: `h[0]` was multiplying the
  oldest buffer value instead of the newest, scrambling coefficient order for all DCSK.
- Triple AWGN in `channel_urban`: each sub-call applied independent AWGN at the requested
  SNR, producing 3x the intended noise power. SNR is now compensated per sub-call.
- Wrong expected Lyapunov exponent sum: diagnostic printed `2*ln|beta|` instead of the
  correct `ln|beta| + 2*ln|r|` for the 4-D pole-filtered system.
- `summary_table` chaotic count silently undercounted when `h` contained NaN; now uses
  the same `~isnan` mask as periodic and divergent counts (symmetric with `beta_summary`).
- Four broken Sphinx cross-references: `chaotic_pfc.channel.*` routed to
  `chaotic_pfc.comms.channel.*`; `chaotic_pfc.spectral.*` to `chaotic_pfc.dynamics.spectral.*`.
- Missing `[Kolumban96]` and `[Kaddoum13]` bibliography entries in `background.rst`.
- `to_namespace()` missing `Nc` and `internal_cutoff` fields, breaking `run all` at
  step [05] with `AttributeError`.

### Added
- `DCSK_DEFAULT_WC` exposed at package top level and in `__all__`.
- i18n support for sweep classification legends via `_build_legend_handles(lang)` and
  new `_i18n` keys (`sweep.legend.periodic`, `.chaotic`, `.unbounded`).
- `FixedPointInfo` TypedDict for `fixed_point_stability` return type.
- Type hints (`NDArray`, `SpectralConfig`) on `compute_psds` in `cli/_common.py`.
- Regression test `test_to_namespace_has_all_required_fields` guarding against future
  `to_namespace` field omissions.
- Documentation of Pecora-Carroll vs DCSK BER comparison asymmetry in `cli/dcsk.py`.

### Changed
- `maps.py` module header updated from "Three 2-D maps" to "Four Henon map variants and
  one chaotic-sequence generator".
- `test_cli.EXPERIMENTS` extended with `dcsk` and `analysis` subcommands.
- Phantom `--save` and `--no-display` flags removed from `sweep/_beta.py`,
  `sweep/_plot.py`, and `sweep/_plot_3d.py` (they were no-ops).
- `transmit_order_n` and `receive_order_n` docstrings clarified: both explicitly state
  they do NOT implement the `Transmitter`/`Receiver` protocols.
- `to_namespace()` expanded with `seed` field; intentional omissions of `PlotConfig`,
  `SpectralConfig`, and `SweepConfig` documented.
- `run_all.py` references `DCSK_DEFAULT_WC` and `cfg.comm.mu` instead of hardcoded
  magic numbers; duplicate local `DEFAULT_CONFIG` import removed.
- `plotting/` restored to coverage measurement (was excluded despite `test_plotting.py`).
- `DEFAULT_CONFIG` singleton documented as read-only with `dataclasses.replace()` guidance.
- CI `--cov-fail-under` raised from 65 to 75.
- CI pipeline smoke test upgraded from Python 3.12 to 3.14.
- `RELEASING.md` updated to include `docs/conf.py` in version bump checklist.
- Makefile `.PHONY` completed with all targets (`format-check`, `docs-pt`, etc.).
- Test class inheritance standardized to `(_IsolatedCwdMixin, unittest.TestCase)` across
  all smoke test classes.
- `test_transmit_diverges_with_large_mu` moved from `TestTransmitOrderN` to
  `TestTransmitStandard`.
- Sphinx `.po` files regenerated via `sphinx-intl update`; 92 fuzzy entries resolved.
- Stale translations fixed: symbol count (62), `default_rng(seed)`, channel module paths.
- README `__all__` count corrected from `~65` to `62`.
- `docs/contributing.rst` symbol count corrected from `61` to `62`.

### Removed
- All em-dashes (travessões) from documentation: replaced with colons, commas, or
  semicolons. Applies to all `.rst`, `.md`, and source docstrings.

## [0.6.2] - 2026-05-10

### Fixed
- TestPyPI publish rejected: filename previously used and deleted. Patch bump only.

*Note: version 0.6.1 was a failed publish to TestPyPI (rejected filename) and was never released.*

## [0.6.0] - 2026-05-10

### Added
- `docs/background.rst` expanded with full theoretical foundations from the PFC article:
  physical-layer security, FIR filtering, Lyapunov exponents, Pecora-Carroll synchronisation,
  DCSK/EF-DCSK/CSK modulation, BER/SNR metrics, parameter dependence, and 14 references.
- `docs/internals.rst`: Numba kernel architecture, MGS, adaptive early-stop, FIR bank
  precomputation, fixed-point stability, signal generators, PSD estimation, channel models.
- `docs/development.rst`: environment setup, tooling, testing, CI/CD, documentation build
  workflow (including i18n gettext/update-po), and code style conventions.
- `docs/contributing.rst`: philosophy, contribution workflow, commit format, docstring
  conventions, public API rules, and pull request checklist.
- `docs/architecture.rst` expanded with full package tree, communication pipeline diagram,
  parameter sweep pipeline, 7 design decisions, and subpackage responsibility table.
- `docs/usage.rst` expanded with index, all CLI subcommands with examples, adaptive sweep
  options, and language support section.
- Bilingual translations (pt_BR) for all hand-written documentation pages: index,
  background, architecture, usage, internals, development, and contributing.
- `chaotic_pfc._i18n` module: bilingual figure labels (pt / en) with dictionary-based
  lookup, controllable via `CHAOTIC_PFC_LANG` env var or `--lang` CLI flag.
- `--lang pt|en` CLI flag for attractors, sensitivity, comm-*, dcsk, and run-all.
- `docs/_redirect.html`: RTD language landing page.

### Changed
- `docs/conf.py` refactored: full i18n/l10n, clean Furo sidebar, intersphinx, copybutton,
  xelatex for Unicode PDF support.
- `docs/Makefile` rewritten with `html`, `html-pt`, `html-all`, `pdf`, `pdf-pt`, `epub`,
  `epub-pt`, `gettext`, and `update-po` targets.
- Root `Makefile` updated with `docs-all`, `docs-pdf`, `docs-pdf-pt`, `docs-epub`,
  `docs-epub-pt` targets.
- `.readthedocs.yaml` simplified to default Sphinx builder with `htmlzip` format.
- `.gitignore`: added `_build/`, `_readthedocs/`, and `*.mo` patterns.
- `pyproject.toml` docs extra: removed unused `sphinxcontrib-bibtex`.
- `README.md` and `README_pt-BR.md` synchronised.
- API reference `.po` files removed: auto-generated docstrings stay in English.

### Fixed
- `run_all` not passing `lang` attribute to experiment subcommands (`AttributeError`).
- RST substitution warnings in docstrings (`|x|` → `\\|x\\|` in sweep_plotting, dcsk,
  run_all; title underline in spectral).
- LaTeX PDF build failures: switched to xelatex for Unicode characters in docstrings,
  replaced Unicode box-drawing in architecture diagram with plain ASCII.
- Placeholder `FIRST AUTHOR <EMAIL@ADDRESS>` in `.po` headers.
- Broken `spectral.py` entry in `api/index.po`.

## [0.5.0] - 2026-05-07

### Added
- Numba made optional via `_compat.py` fallback layer (`[fast]` extra, `pip install chaotic-pfc[fast]`).
- `Transmitter`, `Channel`, `Receiver` Protocols in `comms/protocols.py`.
- `PlotGridOptions` dataclass for `plot_comm_grid`.
- `.codecov.yml` with 5% threshold (warn -2%, fail -5%).
- `.github/dependabot.yml` with grouped weekly updates for pip and GitHub Actions.
- `.github/ISSUE_TEMPLATE/` (bug report and feature request).
- `RELEASING.md` with step-by-step release process.
- TestPyPI CD: `release` job in `ci.yml` using OIDC trusted publishing (triggered on `git tag v*`).
- Dual-language README: `README.md` (EN) + `README_pt-BR.md` with language switcher.
- Hero figure in README (Lyapunov classification map).
- `py.typed` marker (PEP 561).
- `chaotic_pfc.__version__` attribute.
- `CHANGELOG.md` following Keep a Changelog.
- `CONTRIBUTING.md` with development workflow and project conventions.
- `Makefile` with 13 targets.
- `strict_markers = true` in pytest config.
- Python 3.14 in CI test matrix.

### Changed
- Minimum Python bumped from 3.10 to 3.11.
- CI: sequential gate (`lint ∥ typecheck` → `test` → `pipeline` → `docs`). PRs gate at test only.
- CI: `--cov-fail-under=55` quality gate.
- `henon_order_n`: `fir_coeffs` is now keyword-only.
- DCSK transmit functions share `_chaos_sequence` helper.
- Adaptive Lyapunov early-stop extracted into `_adaptive_checkpoint`.
- CLI `comm_*` modules share `compute_psds` and `save_or_show`.
- `plotly` import is now lazy (`_get_go()`): package imports without plotly installed.
- `aggregate_beta_sweeps` / `plot_3d_beta_volume` removed from top-level `__init__`;
  import directly from `chaotic_pfc.analysis.sweep_plotting_3d`.
- `pyproject.toml`: classifiers and Documentation URL added.
- `analysis_summary.json` default path moved to `data/`.

### Fixed
- `PlotGridOptions.time_window` uses `default_factory` for Python 3.11 compatibility.
- Duplicate `if:` conditions in CI pipeline and docs jobs.
- CodeQL double-import warning in `test_cli_smoke.py`.

## [0.4.0] - 2026-05-04

### Added
- Comprehensive statistical sweep analysis suite: filter-type comparison, lambda_max
  distributions, transition boundaries, spectral robustness, Spearman correlation,
  bootstrap confidence intervals, parameter ranking, beta-evolution curves, and interpretation.
- DCSK and EF-DCSK chaotic communication modules with 4 channel models (AWGN, impulsive,
  multipath, urban interferers).
- Bandpass and bandstop filter types with bandwidth parameter; `FILTER_TYPES` expanded to 4.
- `chaotic-pfc run analysis` CLI subcommand.
- `chaotic-pfc run dcsk` CLI subcommand for BER-vs-SNR comparison.
- `chaotic-pfc run sweep beta-sweep` for Kaiser beta sweeps.
- `chaotic-pfc run sweep plot-3d` for Plotly 3-D visualisation.
- `chaotic-pfc run sweep compute --bandwidth` flag.
- `chaotic-pfc run all --adaptive` with `--n-map-min` and `--tol`.
- `py.typed` marker (PEP 561).
- `chaotic_pfc.__version__`.
- `CHANGELOG.md` following Keep a Changelog.
- `CONTRIBUTING.md`.
- `Makefile` with 13 targets.
- `strict_markers = true` in pytest config.
- `scripts/benchmark.py`: performance benchmarks for Henon maps, FIR bank, and Lyapunov exponents.
- `PlotGridOptions` dataclass as a typed alternative to `plot_comm_grid` keyword arguments.
- `ExperimentConfig.to_namespace()`: generates `argparse.Namespace` from config defaults,
  eliminates `_fill_config_defaults`.
- TypedDict definitions in `stats.py`: `SummaryRow`, `FilterTypeAggregate`, `OptimalParams`,
  `LmaxDistribution`, `CorrelationMatrix`, `BootstrapConfidence`.
- `tests/_test_helpers.py` with shared `make_fir_coeffs` and `assert_seed_determinism`.
- 18 new tests.

### Changed
- Sources reorganised into 4 subpackages: `dynamics/`, `comms/`, `analysis/`, `plotting/`.
- `analysis.py` renamed to `stats.py`; `plotting.py` renamed to `figures.py`.
- `sweep.py` (1139 lines) split into `_types`, `_kernel`, `_orchestration`, `_io` submodules.
- `test_maps.py` split into `test_maps.py`, `test_signals.py`, `test_lyapunov.py`.
- CLI output and `print()` statements translated to English (figure titles kept in
  Portuguese for the academic article).
- `henon_order_n`: `fir_coeffs` is now keyword-only (`*` marker in signature).
- DCSK `dcsk_transmit`/`efdcsk_transmit` share a `_chaos_sequence` helper.
- Adaptive Lyapunov early-stop block extracted into `_adaptive_checkpoint`.
- CLI `comm_ideal`, `comm_fir`, `comm_order_n` share `compute_psds` and `save_or_show`.
- `dcsk.py` CLI uses `add_save_display_flags` for consistency.
- `_save()` in `plotting/figures.py` now creates parent directories.
- `_coeffs()` removed from `test_transmitter` and `test_receiver`; replaced by shared `make_fir_coeffs`.
- `plotly` import in `sweep_plotting_3d.py` is now lazy (`_get_go()`).
- `aggregate_beta_sweeps` and `plot_3d_beta_volume` removed from top-level `__init__.py`.
- `coverage.run.omit` updated from dead `*/plotting.py` to `*/plotting/*`.
- CI test job now uses a Python version matrix `["3.10", "3.12"]`.
- Pre-commit config expanded.
- README updated with new package structure and a "Public API" section.
- `analysis_summary.json` output path moved to `data/` and added to `.gitignore`.
- `run_all.py` step 08 now plots all window×filter combinations.

### Fixed
- Duplicate test method names in `test_sweep_plotting.py`.
- `FILTER_TYPES` hardcoded 5 times in `cli/analysis.py`: now uses the constant from `analysis.sweep`.
- Wrong expected value in `TestHenonStandard.test_first_iteration`.
- Wrong fixed-point assertion in `TestLyapunov.test_henon2d_fixed_points`.
- Flaky `TestLyapunovEnsemble.test_chaotic_average`.
- Outdated `:mod:` references in `sweep_plotting.py`, `config.py`, `channel.py`, `receiver.py`.
- Outdated `Originally scripts/...` comments in 7 CLI modules.
- Outdated module paths in `docs/api/index.rst`.
- Build artifacts (`.egg-info/`, `__pycache__/`) removed from version control.
- Leftover `run_all.py` in project root removed.

## [0.3.0] - 2026-05-03

### Added
- Kaiser beta-sweep in the Lyapunov exponent pipeline with interactive 3-D Plotly plots.
- Adaptive early-stop for Lyapunov kernels: convergence check every 100 iterations.
- Lyapunov ensemble protocol: `N_ci` ICs sampled uniformly in +/-perturbation around the
  fixed point, with per-IC CSV export.
- Sweep plotting: `lambda_max == 0` classified as periodic, difficulty map for adaptive sweeps.
- Smoke tests for all CLI subcommands.
- Sphinx documentation with Furo theme, auto-generated API reference from NumPy docstrings.
- `.readthedocs.yaml` for Read the Docs hosting.
- `requirements-lock.txt` for byte-exact CI reproducibility.
- Codecov coverage upload in CI with matching badge.
- BSD 3-Clause LICENSE and AUTHORS file.

### Changed
- CLI unified: standalone scripts (01-08 + run_all.py) replaced by `chaotic-pfc run <subcommand>`.
- Codebase reformatted and linted with Ruff; type-checked with mypy.
- Pre-commit hooks added.
- NumPy-style docstrings adopted across the entire library.
- Sweep kernel refactored: in-place buffers, merged n1-n4 into two regimes (n12, nN),
  prange load balancing via round-robin task ordering.
- Sweep kernel made deterministic under `np.random.seed`.
- CI split into parallel jobs: lint, typecheck, test, pipeline smoke test, docs build.
- Sweep plots now generate both PNG and SVG by default.
- `henon_processar.py` extracted into `sweep.py` + `sweep_plotting.py` modules.
- Coverage rose from 56% to 62%; 8 modules at 100%.

### Fixed
- Build artifacts (`.egg-info/`, `__pycache__/`) removed from version control.
- Leftover `run_all.py` in project root removed.

## [0.2.0] - 2026-04-22

### Added
- Initial release: Henon map variants, FIR channel models, Pecora-Carroll synchronisation.
- Lyapunov exponent computation (single IC) and parameter sweep over `(order, cutoff)` grid.
- Basic CLI scripts (01-08) for each experiment step.

[Unreleased]: https://github.com/fesa-academic-projects/chaotic-pfc/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.8.0
[0.7.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.7.0
[0.6.2]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.6.2
[0.6.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.6.0
[0.5.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.5.0
[0.4.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.4.0
[0.3.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.3.0
[0.2.0]: https://github.com/fesa-academic-projects/chaotic-pfc/releases/tag/v0.2.0
