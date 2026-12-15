.. _usage:

Usage guide
===========

This page walks through every CLI workflow with example commands and
their expected outputs.

Command-line conventions
------------------------

Every command accepts the same global flags:

* ``--quiet`` / ``-q``: suppress informational output (errors still print).
* ``--debug`` (or ``CHAOTIC_PFC_DEBUG=1``): show the full traceback on error.
* ``--color {auto,always,never}``: an explicit value wins; ``auto`` honours a
  non-empty ``NO_COLOR``.
* ``--no-progress``: disable the progress counter.

Long operations (``checkpoints regenerate``, ``run all``, ``run sweep compute``,
``run sweep beta-sweep``, ``paper numbers``) print an ``index/total`` progress
counter to **stderr**, only when stderr is a terminal and neither ``--quiet``
nor ``--no-progress`` was passed; it never appears on stdout (so ``--json``
output stays clean). ``chaotic-pfc checkpoints regenerate --dry-run`` lists what would
be recomputed without writing anything.

Migrating from 0.8 to 0.9
-------------------------

The 0.9 public API renames several parameters and one function (see the
:doc:`/changelog` for the full old→new table):

* ``alpha``/``beta`` everywhere (``HenonConfig``, the maps and the comms
  functions);
* ``num_taps``/``cutoff`` for a single filter and ``num_taps_grid``/
  ``cutoff_grid`` for the sweep and plotting functions;
* ``QuickSweepParams.orders_*`` gives way to ``.num_taps_grid_*``;
* the 4-D ``lyapunov_max`` is now ``lyapunov_max_pole_filtered`` and
  ``lyapunov_max``/``lyapunov_spectrum`` are the generic estimators;
* ``classify`` returns ``int64`` codes (``OrbitClass``);
* the 0.8 keyword aliases ``a=``, ``b=``, ``orders=`` and ``cutoffs=`` are
  rejected;
* ``Nitera`` becomes ``n_discard`` in the sweep (still stored as ``Nitera``
  in the ``.npz`` metadata), ``Nmap`` becomes ``n_map``,
  ``SweepResult.h``/``.h_std`` become ``.lambda_max``/``.lambda_std`` and
  ``data_dir`` becomes ``sweep_dir``.

Full pipeline (quick mode)
--------------------------

.. code-block:: bash

   chaotic-pfc run all --no-display --quick-sweep

Runs every experiment in sequence using a reduced Lyapunov grid
(seconds of compute time rather than minutes). Produces attractor
portraits, SDIC visualisation, communication figures, Lyapunov CSV
tables, sweep ``.npz`` checkpoints, and classification maps.

.. tip::

   Use ``--quick-sweep`` for smoke testing. Remove it to execute the
   full-resolution sweep (~40 orders × 100 cutoffs × 25 ICs × 3000
   iterations each).

Single experiments
------------------

Attractors
~~~~~~~~~~

.. code-block:: bash

   chaotic-pfc run attractors

Generates three phase-space portraits (standard, generalised, and
filtered Hénon maps). The :math:`x`-axis shows the first state
variable; the :math:`y`-axis shows the second.

.. code-block:: bash

   chaotic-pfc run attractors --save --lang en

Saves SVG figures with English titles to the ``figures/`` directory.

Sensitivity (SDIC)
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   chaotic-pfc run sensitivity

Overlays two Hénon trajectories with initial conditions separated by
:math:`10^{-4}` to visualise exponential divergence: the hallmark
of chaotic dynamics.

Communication pipeline
~~~~~~~~~~~~~~~~~~~~~~

Three channel types are available for the full transmit-channel-receive
chain:

.. code-block:: bash

   chaotic-pfc run comm-ideal       # noiseless pass-through channel
   chaotic-pfc run comm-fir         # FIR low-pass band-limited channel
   chaotic-pfc run comm-order-n     # order-N Hénon + FIR channel

Each produces a :math:`4 \times 2` grid of time-domain and PSD plots
for the message, carrier, received signal, and recovered message. The
information-bearing message is an ASCII text encoded as an NRZ BPSK bit
stream (by default ``"hello"``), so the transmitted waveform looks like
real digital data rather than a periodic square wave. Override it with
``--text`` and set the samples-per-bit hold time with ``--period``:

.. code-block:: bash

   chaotic-pfc run comm-ideal --text "chaos" --period 40

Add ``--save`` to write figures to ``figures/``. Use ``--lang pt``
for Portuguese figure labels.

Lyapunov spectra
~~~~~~~~~~~~~~~~

.. code-block:: bash

   chaotic-pfc run lyapunov

Computes Lyapunov exponents for 2-D and 4-D systems in four parts:

* **(A)** 2-D Hénon: single initial condition.
* **(B)** 4-D pole-filtered Hénon: single IC.
* **(C)** 2-D Hénon: ensemble protocol with :math:`N_{\text{CI}}` ICs.
* **(D)** 4-D pole-filtered Hénon: ensemble protocol with :math:`N_{\text{CI}}` ICs.

.. code-block:: bash

   chaotic-pfc run lyapunov --save --n-ci 50

Saves per-IC CSV tables with 50 initial conditions to
``data/lyapunov/``.

Sweep compute
~~~~~~~~~~~~~

Runs the 2-D (filter order, cutoff frequency) Lyapunov sweep:

.. code-block:: bash

   chaotic-pfc run sweep compute --window hamming --filter lowpass

Results are saved as ``data/sweeps/<display-name>/variables_lyapunov.npz``.

.. code-block:: bash

   # Quick mode (~seconds, reduced grid) for smoke testing
   chaotic-pfc run sweep compute --window hamming --filter lowpass --quick

   # Run all window×filter combinations
   chaotic-pfc run sweep compute --all

   # Kaiser window with custom beta and bandpass bandwidth
   chaotic-pfc run sweep compute --window kaiser --filter bandpass \
       --kaiser-beta 8.0 --bandwidth 0.3

.. code-block:: bash

   # Adaptive early-stop: median 708 instead of 3000 iterations on this sweep
   chaotic-pfc run sweep compute --window hamming --filter lowpass \
       --adaptive --n-map-min 500 --tol 1e-3

Sweep plot
~~~~~~~~~~

Generates classification figures from saved ``.npz`` checkpoints:

.. code-block:: bash

   # Plot all window×filter combinations in data/sweeps/
   chaotic-pfc run sweep plot --all

   # Plot only one combination
   chaotic-pfc run sweep plot --window hamming --filter lowpass

   # Specify output directory
   chaotic-pfc run sweep plot --all --figures-dir figures/custom/

.. code-block:: bash

   # Plot without opening a display (figures are always written)
   chaotic-pfc run sweep plot --all --no-display

Produces (per combination):

* **Heatmap**: continuous :math:`\lambda_{\max}` over
  :math:`(N_z, \omega_c / \pi)`.
* **Classification interleaved**: discrete map with non-chaotic (teal),
  chaotic (purple), and divergent (light gray) cells.
* **Difficulty map**: adaptive iteration count per grid point
  (only for adaptive sweeps).
* **Beta curves**: :math:`\lambda_{\max}` evolution across Kaiser
  :math:`\beta` values (only for Kaiser sweeps).

Beta sweep
~~~~~~~~~~

Runs the Lyapunov sweep for a range of Kaiser :math:`\beta` values:

.. code-block:: bash

   chaotic-pfc run sweep beta-sweep --beta-min 2.0 --beta-max 10.0 --beta-step 0.5

Runs sweeps for every :math:`\beta` in the interval for each filter
type under the Kaiser window. Results go to
``data/sweeps/kaiser/<filter>/beta_<value>/``, the same layout the
``run all`` pipeline and the analysis tools read.

.. code-block:: bash

   # Quick mode (~seconds, reduced grid) for smoke testing
   chaotic-pfc run sweep beta-sweep --beta-min 2.0 --beta-max 10.0 \
       --beta-step 0.5 --quick

3-D visualisation (requires plotly)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   pip install -e ".[viz3d]"
   chaotic-pfc run sweep plot-3d --all

Opens an interactive 3-D Plotly volume stacking all :math:`\beta`
surfaces, with configurable camera angle and colour scale.

Statistical analysis
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   chaotic-pfc run analysis

Prints a comprehensive 10-section report summarising all sweep results
found under ``data/sweeps/``:

#. **Summary table**: one row per sweep with chaotic/non-chaotic/divergent percentages.
#. **Filter-type comparison**: aggregates per filter type (lowpass, highpass, bandpass, bandstop).
#. **Lambda-max distribution**: histogram with skewness statistics.
#. **Transition boundaries**: first chaotic cutoff per filter order.
#. **Spectral robustness (chaos margin)**: width of the chaotic region.
#. **Spearman correlation**: (order, cutoff) vs. :math:`\lambda_{\max}`.
#. **Bootstrap 95% CI**: confidence interval for the mean :math:`\lambda_{\max}`.
#. **Best and optimal parameters**: top-5 chaotic coverage and highest :math:`\lambda_{\max}` points.
#. **Kaiser beta evolution**: :math:`\lambda_{\max}` as function of :math:`\beta`.
#. **Interpretation**: summary takeaways.

.. code-block:: bash

   # Export the summary table as JSON
   chaotic-pfc run analysis --json data/analysis_summary.json

   # Analyse a specific sweep directory
    chaotic-pfc run analysis --sweep-dir data/sweeps

Chaotic-region maps
~~~~~~~~~~~~~~~~~~~

Renders cross-sweep figures from the same checkpoints:

.. code-block:: bash

   # Binary union of chaotic regions (chaotic or not)
   chaotic-pfc run analysis plot-chaotic-map --sweep-dir data/sweeps

   # Density map: how many configurations agree on chaos at each point
   chaotic-pfc run analysis plot-chaotic-density --sweep-dir data/sweeps

Export tables for PFC/article
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generate publication-ready LaTeX tables with bilingual support:

.. code-block:: bash

    chaotic-pfc run analysis export-tables

Produces 8 ``.tex`` files per language under ``data/analysis_output/tables/{pt,en}/``:

* **tab_top_k.tex**: Top-3 windows per filter type (chaotic area).
* **tab_top_k_extended.tex**: Top-3 with :math:`\lambda_{\max}` statistics and 95% CI.
* **tab_full_ranking.tex**: Full 184-entry ranking (longtable).
* **tab_sweet_spots.tex**: Grid point with highest :math:`\lambda_{\max}` per filter.
* **tab_consolidated_top_k.tex**: Top-3 with Kaiser collapsed to best :math:`\beta`.
* **tab_consolidated_extended.tex**: Extended stats, Kaiser consolidated.
* **tab_consolidated_full_ranking.tex**: Full ranking (28 entries), balanced.
* **tab_kaiser_beta_optimal.tex**: Optimal :math:`\beta` per filter type.

.. code-block:: bash

   # Single language
   chaotic-pfc run analysis export-tables --lang en

   # Custom directories
   chaotic-pfc run analysis export-tables \
       --sweep-dir data/sweeps \
       --output-dir tables_for_overleaf

   # Reproducible bootstrap seed
   chaotic-pfc run analysis export-tables --bootstrap-seed 42

All tables use ``booktabs`` rules and inline LaTeX math. Captions, column
headers, and filter names are resolved via the i18n system.

Paper figures
~~~~~~~~~~~~~

Renders the SIMAC and JCIS figures at their final printed size (so the
requested point sizes are the point sizes on the page):

.. code-block:: bash

   chaotic-pfc run paper-figures

Emits PDF and SVG under ``paper-figures/simac/`` and
``paper-figures/jcis/``. Restrict to one manuscript or customise the
locations/formats with the flags:

.. code-block:: bash

   # Only the JCIS figures, SVG only, custom directories
   chaotic-pfc run paper-figures --only jcis --formats svg \
       --sweep-dir data/sweeps --output-dir paper-figures

Manuscript numbers and audit
----------------------------

``chaotic-pfc paper numbers`` recomputes every number of the journal article
from ``data/sweeps/`` and writes them to JSON; ``--compare OLD NEW`` diffs two
JSON files and ``--sensitivity`` prints the threshold sensitivity report:

.. code-block:: bash

   chaotic-pfc paper numbers --sweep-dir data/sweeps --json numbers.json

``chaotic-pfc paper audit`` is the deterministic consistency check behind
``make check-paper``: it cross-checks the manuscript against the bibliography,
the inserted figures and the identity tables, prints a
``Summary: N ERROR, M WARN`` line and exits non-zero on any ERROR:

.. code-block:: bash

   chaotic-pfc paper audit --tex articles/jcis/article.tex \
       --bib articles/jcis/references.bib

``chaotic-pfc paper figures`` regenerates the JCIS figures that the other
commands do not produce (the signals, communication and Kaiser-β panels, the
normalised density map and the classification maps), writing deterministic
SVGs to ``--output-dir`` (default ``articles/jcis/Figures``); ``--only`` restricts
the run to one generator:

.. code-block:: bash

   chaotic-pfc paper figures --output-dir articles/jcis/Figures

Checkpoint maintenance
----------------------

``chaotic-pfc checkpoints`` groups the maintenance commands for the versioned
checkpoints. ``regenerate`` recomputes them with the current kernel and
rewrites the ``SHA256SUMS`` manifest (``--manifest-only`` refreshes just the
manifest), ``compare`` diffs two sweep directories file by file, ``per-ic``
recomputes them keeping every initial condition, and ``stats`` prints the
per-configuration table, with optional CSV output via ``--csv PATH``:

.. code-block:: bash

   chaotic-pfc checkpoints regenerate --src data/sweeps --dst /tmp/regen
   chaotic-pfc checkpoints compare --old /tmp/regen --new data/sweeps
   chaotic-pfc checkpoints stats --sweep-dir data/sweeps --csv /tmp/stats.csv

.. note::

   The commands that read sweep checkpoints open every ``.npz`` archive with
   ``allow_pickle=False``; a pickled object array is rejected. Files written
   before 0.9 must be opened with ``chaotic-pfc 0.8`` and saved again.

Language support
----------------

The CLI supports bilingual figure labels via the ``--lang`` flag or the
``CHAOTIC_PFC_LANG`` environment variable (which sets the default):

.. code-block:: bash

   # Portuguese (Brazil) labels (default)
   chaotic-pfc run attractors --lang pt

   # English labels
   chaotic-pfc run attractors --lang en

   # Change the default for every command
   export CHAOTIC_PFC_LANG=en
   chaotic-pfc run attractors

The flag is supported by ``attractors``, ``sensitivity``,
``comm-ideal``, ``comm-fir``, ``comm-order-n``, ``sweep plot``,
``analysis plot-chaotic-map``, ``analysis plot-chaotic-density``,
``analysis export-tables``, and ``run all``.

Further reading
---------------

* :doc:`architecture`: how the modules fit together.
* :doc:`internals`: Numba kernels, MGS, adaptive early-stop.
* :doc:`background`: complete theoretical foundations.
* :doc:`development`: development environment and tooling.
