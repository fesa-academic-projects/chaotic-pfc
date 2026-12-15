chaotic-pfc documentation
=========================

A scientific computing library implementing a complete chaos-based
digital communication system using the Hénon map, with reproducible
Lyapunov-exponent analysis of the filtered Hénon dynamics.

The project models an end-to-end pipeline: message generation, chaotic
modulation at the transmitter, propagation through ideal or FIR
band-limited channels, and demodulation through chaos synchronisation at
the receiver. It is backed by a rigorous Lyapunov-exponent analysis of
the underlying nonlinear dynamics. The library also includes a full
numerical study that classifies regions of the (filter order, cutoff
frequency) parameter space as chaotic, non-chaotic, or divergent.

.. admonition:: Status
   :class: note

   Undergraduate final project (PFC) in Engineering at FESA (Faculdade
   Engenheiro Salvador Arena), Brazil. Developed as part of the approved
   PFC article *"Análise da preservação do regime caótico no mapa de Hénon
   com filtros FIR"* (2026) and the companion JCIS manuscript *"Analysis of
   the Chaotic Regime in the Filtered Hénon Map: Effect of FIR Filter Type
   and Design Window"* (2026).

Features
--------

* **Hénon map variants**: 2-D standard Hénon, generalised Hénon, filtered Hénon,
  and N-th order filtered Hénon maps as chaotic oscillators
  (:mod:`chaotic_pfc.dynamics.maps`).
* **Chaos-based communication**: transmitter/receiver pair via Pecora-Carroll
  synchronisation (:mod:`chaotic_pfc.comms.transmitter`,
  :mod:`chaotic_pfc.comms.receiver`).
* **Channel models**: ideal pass-through, FIR band-limited channels, AWGN,
  multipath propagation, and impulsive noise
  (:mod:`chaotic_pfc.comms.channel`).
* **Lyapunov exponent computation**: single-IC and N-IC ensemble protocol
  using tangent-map method with Modified Gram-Schmidt re-orthonormalisation
  (:mod:`chaotic_pfc.dynamics.lyapunov`).
* **High-performance parameter sweep**: deterministic parallel Lyapunov sweep
  across the (filter order, cutoff frequency) grid via Numba JIT compilation
  (:mod:`chaotic_pfc.sweep`).
* **Statistical analysis suite**: summary tables, filter-type comparison,
  transition boundaries, Spearman correlation, bootstrap confidence intervals,
  and optimal-parameter identification (:mod:`chaotic_pfc.stats`).
* **Publication-quality figures**: SVG outputs with STIX fonts, attractor
  portraits, SDIC visualisation, 4×2 communication grids, and 3-D Plotly
  volumes (:mod:`chaotic_pfc.plotting.figures`).
* **Unified CLI**: ``chaotic-pfc run <experiment>`` backed by importable
  submodules under :mod:`chaotic_pfc.cli`.

Installation
------------

Requires **Python 3.13+**.

.. code-block:: bash

   pip install -e ".[dev]"        # development tools (pytest, ruff, mypy)
   pip install -e ".[dev,fast]"    # development + Numba JIT acceleration
   pip install -e ".[viz3d]"       # 3-D visualisation with Plotly

The package imports and runs *without* Numba installed: kernels fall back
to pure Python via ``chaotic_pfc._compat``. Install the ``[fast]`` extra
for Numba JIT compilation; the benchmark baseline records the measured
speedups for each load.

Quick start
-----------

.. code-block:: bash

   chaotic-pfc run all --no-display --quick-sweep

The ``--quick-sweep`` flag runs the full pipeline with a reduced
Lyapunov grid, taking seconds of compute time rather than minutes, and is
sufficient to smoke-test every component. Remove it to execute the
full-resolution sweep.

Key experiments
---------------

.. list-table::
   :header-rows: 0
   :widths: 30 70

   * - **Attractors**
     - Phase-space portraits of three Hénon variants: ``chaotic-pfc run attractors``
   * - **Sensitivity (SDIC)**
     - Exponential divergence visualisation: ``chaotic-pfc run sensitivity``
   * - **Communication**
     - Full pipeline over ideal/FIR channels: ``chaotic-pfc run comm-ideal``
   * - **Lyapunov Spectra**
     - Single-IC and ensemble protocols: ``chaotic-pfc run lyapunov``
   * - **Parameter Sweep**
     - High-resolution (order × cutoff) grid: ``chaotic-pfc run sweep compute``

.. toctree::
   :maxdepth: 2
   :caption: Tutorial

   tutorial

.. toctree::
   :maxdepth: 2
   :caption: How-to guides

   usage
   development
   testing
   contributing
   citing

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   symbols
   source/algorithms/lyapunov
   source/algorithms/sweep
   source/algorithms/fir_design
   validation
   changelog

.. toctree::
   :maxdepth: 2
   :caption: Explanation

   background
   architecture
   internals
   security
   reliability
