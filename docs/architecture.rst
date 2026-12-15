.. _architecture:

Architecture
============

This page describes how the subpackages of ``chaotic-pfc`` connect and
how data flows through the system: from chaotic signal generation to
statistical analysis of parameter sweeps.

Package layout
--------------

.. code-block:: text

    chaotic_pfc                          # top-level namespace (public names in __all__)
    ├── __init__.py                      # public reexports and __all__
    ├── __main__.py                      # console entry point
    ├── _compat.py                       # Numba compatibility layer
    ├── _figure_io.py                    # shared reproducible figure writer
    ├── _formulas.py                     # shared Hénon formulas
    ├── _i18n.py                         # bilingual figure labels (pt / en)
    ├── _output.py                       # CLI output helpers
    ├── _rounding.py                     # half-up rounding helpers
    ├── _validate.py                     # shared parameter validation
    ├── _version.py                      # __version__
    ├── config.py                        # centralised dataclass configuration
    ├── errors.py                        # exception and warning hierarchy
    ├── py.typed                         # PEP 561 marker
    ├── dynamics/
    │   ├── __init__.py
    │   ├── lyapunov.py                  # Lyapunov exponents (single-IC + ensemble)
    │   ├── maps.py                      # Hénon map variants
    │   ├── signals.py                   # message waveform generators
    │   └── spectral.py                  # PSD estimation (Welch method)
    ├── comms/
    │   ├── __init__.py
    │   ├── channel.py                   # ideal, FIR, AWGN and multipath channels
    │   ├── metrics.py                   # delay-aligned communication metrics
    │   ├── protocols.py                 # structural contracts
    │   ├── receiver.py                  # chaos-synchronisation demodulator
    │   └── transmitter.py               # chaos-based modulator
    ├── sweep/                           # Lyapunov sweep framework
    │   ├── __init__.py
    │   ├── _io.py                       # .npz serialisation
    │   ├── _kernel.py                   # Numba-JIT kernels
    │   ├── _orchestration.py            # FIR bank and run_sweep
    │   ├── _per_ic.py                   # per-initial-condition aggregation
    │   └── _types.py                    # SweepResult and catalogues
    ├── stats/                           # statistical analysis package
    │   ├── __init__.py
    │   ├── _common.py
    │   ├── _ranking.py
    │   ├── _statistics.py
    │   ├── _summary.py
    │   ├── _types.py
    │   └── latex.py                     # LaTeX table exporters
    ├── plotting/
    │   ├── __init__.py
    │   ├── figures.py                   # attractors, SDIC overlay, comm grids
    │   ├── sweep/                       # 2-D classification maps package
    │   │   ├── __init__.py
    │   │   ├── _bundle.py
    │   │   ├── _classification.py
    │   │   ├── _common.py
    │   │   └── _density.py
    │   └── volume3d.py                  # 3-D Plotly beta-volume (optional)
    ├── checkpoints/
    │   ├── __init__.py
    │   ├── compare.py                   # compare sweep directories
    │   ├── per_ic.py                    # per-IC sweep regeneration
    │   ├── regenerate.py                # regenerate checkpoints
    │   └── report.py                    # per-configuration statistics
    ├── paper/
    │   ├── __init__.py
    │   ├── audit.py                     # JCIS manuscript audit
    │   ├── doi_whitelist.txt
    │   ├── figures.py                   # JCIS figures
    │   ├── ftt_audit.py                 # FTT number audit
    │   ├── ftt_figures.py               # FTT figures
    │   └── numbers/                     # manuscript numbers package
    │       ├── __init__.py
    │       ├── _cost.py
    │       ├── _kaiser.py
    │       ├── _phase_b.py
    │       ├── _records.py
    │       ├── _sections.py
    │       ├── _seeds.py
    │       ├── _sensitivity.py
    │       └── _validation.py
    └── cli/
        ├── __init__.py                  # parser and entry point
        ├── _common.py                   # shared CLI helpers
        ├── analysis.py                  # statistical reports and table exports
        ├── attractors.py
        ├── checkpoints.py               # checkpoint maintenance
        ├── comm_fir.py
        ├── comm_ideal.py
        ├── comm_order_n.py
        ├── lyapunov.py
        ├── paper.py                     # paper numbers, audit and figures
        ├── paper_figures.py             # camera-ready SIMAC/JCIS figures
        ├── run_all.py
        ├── sensitivity.py
        └── sweep/
            ├── __init__.py
            ├── _beta.py
            ├── _compute.py
            ├── _plot.py
            └── _plot_3d.py

Data flow
---------

Communication pipeline
~~~~~~~~~~~~~~~~~~~~~~

The full end-to-end communication chain:

.. code-block:: text

                            +------------------+
                            |  binary_message()|  <- dynamics.signals
                            |  (BPSK: +/-1)   |
                            +--------+---------+
                                     |  m[n]
                                     v
    +------------------+   +------------------+
    | henon_generalised|-->|    transmit()    |
    | (chaotic carrier)|   |  s[n]=x1[n]     |
    +------------------+   |       + mu*m[n] |
                           +--------+---------+
                                     |  s[n]
                                     v
                            +------------------+
                            |    channel()     |  <- comms.channel
                            |  ideal / FIR /   |
                            |  AWGN / multipath|
                            +--------+---------+
                                     |  r[n]
                                     v
                            +------------------+
                            |    receive()     |  <- comms.receiver
                            |  recover via     |
                            |  synchronisation |
                            +------------------+

The transmitter embeds a binary message into the chaotic carrier via
Pecora-Carroll modulation: :math:`s[n] = x_1[n] + \mu \cdot m[n]`.
The channel applies distortion (ideal pass-through, FIR band-limiting,
AWGN, impulsive noise, or multipath). The receiver synchronises
to the carrier and recovers the message estimate
:math:`\hat{m}[n] \approx m[n]`.

Parameter sweep pipeline
~~~~~~~~~~~~~~~~~~~~~~~~

The sweep framework is the computational core of the project. Its
design balances raw throughput, deterministic reproducibility, and
optional Numba dependency:

.. code-block:: text

    precompute_fir_bank()
    ├── firwin() × Norders × Ncutoffs    →  fir_bank  (Ncoef, Ncut, max_taps)
    └── gains                            →  gains     (Ncoef, Ncut)

    _build_task_order()                   →  permuted task list (load-balanced)

    _precompute_perturbations()           →  noise tensor (default_rng(seed))

    _sweep_kernel(prange)                 ← Numba JIT (or pure-Python fallback)
    ├── burn-in (n_discard iters)         →  state buffer
    ├── Lyapunov (n_map iters, MGS)        →  λ_max per IC
    └── aggregate (n_initial ICs)         →  mean, std

    SweepResult                          →  .npz checkpoint (data/sweeps/)
    ├── stats/                  →  comparison, ranking, correlation
    └── plotting/sweep/         →  classification figures (SVG + PNG)

The sweep hot loop is Numba-JIT compiled. The standalone map and Lyapunov
helpers are NumPy/Python. The outer loop is a single ``prange`` where tasks
are **interleaved** (not chunked) via the
permuted task order, balancing thread load across the heterogeneous
grid points (cost grows with the filter order, which sets the number of
coefficients; the cutoff does not change that count).

Key design decisions
--------------------

**Numba as an optional accelerator.** The package imports and runs
correctly without Numba installed. All JIT-compiled kernels fall back
to pure Python via ``chaotic_pfc._compat``: a thin compatibility
layer that no-ops ``njit``, aliases ``prange`` to ``range``, and
returns ``1`` for ``get_num_threads()``. Install the ``[fast]`` extra for
the measured sweep speedup. On ``mini_sweep_30_points``, pure Python is
53.3x slower than Numba with one thread. The parallel factor comes from the
canonical lowpass Hamming 4,000-point sweep: eight threads are 3.58x faster
than one thread on the four physical cores of the i7-8550U. The 30-point
load is dominated by fixed thread overhead and is not used for the parallel
factor. The other benchmarked loads are NumPy/Python or SciPy-bound and stay
close to 1x. See ``benchmarks/baseline/pfc_bench_i7_8550u.json``.

**Deterministic reproducibility.** Perturbation vectors are
pre-generated on the Python side using ``default_rng(seed)`` and passed as
NumPy arrays into the Numba kernel. This is necessary because Numba's
per-thread RNG does not honour the global seed. Every run with the same
seed produces bit-exact identical results.

**Lazy optional imports.** 3-D visualisation requires ``plotly``
installed via the ``[viz3d]`` extra. The import is deferred until
:mod:`chaotic_pfc.plotting.volume3d` is actually used, so
``import chaotic_pfc`` always succeeds. The same pattern applies to
:samp:`scipy.signal.firwin` imports within dataclass methods.

**Structural protocols.** :mod:`chaotic_pfc.comms.protocols` defines
``typing.Protocol`` classes (``Transmitter``, ``Channel``,
``Receiver``) as structural contracts. Concrete implementations
(``transmit``, ``ideal_channel``, ``receive``, etc.) satisfy these
protocols by duck typing. This provides mypy-level documentation of the
communication pipeline's interface without runtime overhead.

**Shallow config hierarchy.** All defaults reside in
:mod:`chaotic_pfc.config` as dataclasses. The hierarchy is
intentionally shallow: every sub-config has only primitive fields
or nested dataclasses of primitives, which enables trivial copying
(``dataclasses.replace``), test isolation, and serialisation
(``dataclasses.asdict``).

**Single ``prange`` with load balancing.** The sweep kernel uses a
single parallel region (not nested parallelism) with a permuted task
order. Tasks with different filter orders have vastly different
per-iteration costs (the MGS inner loop scales as
:math:`\mathcal{O}(N_s^3)`), so simple block partitioning would leave
threads idle. Interleaving ensures that each thread sees a balanced
mix of light and heavy tasks.

**Adaptive early-stop.** The Lyapunov estimator implements an optional
early-stop criterion: if :math:`\lambda_{\max}` stabilises within a
specified tolerance for a streak of consecutive checkpoints, the
remaining iterations are skipped. This provides 3x to 4x speedup over
fixed-iteration computation with negligible accuracy loss (< 0.1% in
:math:`\lambda_{\max}`).

Configuration
-------------

All default values live in :mod:`chaotic_pfc.config` as
dataclasses:

.. code-block:: python

    from chaotic_pfc.config import DEFAULT_CONFIG as cfg

    # Hénon map parameters
    alpha = cfg.comm.henon.alpha          # 1.4
    beta  = cfg.comm.henon.beta           # 0.3

    # Communication pipeline
    n_samples = cfg.comm.n_samples        # 1_000_000
    modulation_depth = cfg.comm.mu        # 0.01

    # Channel model
    cutoff_freq = cfg.channel.cutoff      # 0.99 (×π)
    num_taps = cfg.channel.num_taps       # 201

    # Sweep parameters
    n_map = cfg.sweep.n_map                 # 3000
    N_initial_conditions = cfg.sweep.n_initial  # 25

Experiment scripts import ``DEFAULT_CONFIG`` and override only the
fields exposed as CLI flags. The :meth:`~chaotic_pfc.config.ExperimentConfig.to_namespace`
method generates an ``argparse.Namespace`` for ``run all``, forwarding
a single namespace to all sub-experiments.

Subpackages and their responsibilities
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Subpackage
     - Responsibility
   * - ``dynamics``
     - Hénon map variants, Lyapunov exponents (2-D and 4-D), PSD
       estimation (Welch), binary/sinusoidal message generators
   * - ``comms``
     - Chaotic modulation (transmitter), synchronised demodulation
        (receiver), channel models (ideal, FIR low-pass)
        with AWGN and multipath
   * - ``sweep``
     - Parameter-sweep orchestration and Numba JIT kernels for the
       filtered Hénon map
   * - ``stats``
     - Statistical post-processing (ranking, correlation, bootstrap CI)
       and LaTeX table export
   * - ``plotting``
     - Publication-quality SVG figures with STIX fonts, the 2-D
       classification maps and the optional 3-D Plotly volume
   * - ``checkpoints``
     - Maintenance of the versioned ``.npz`` checkpoints: regenerate,
       compare, per-IC regeneration and per-configuration statistics
   * - ``cli``
     - Unified argparse-based CLI with hierarchical subcommands,
       shared helpers (PSD computation, save/show logic)
   * - ``config``
     - Centralised dataclass configuration, default singleton
