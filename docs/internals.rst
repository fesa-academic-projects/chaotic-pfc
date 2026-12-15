.. _internals:

Internals
=========

This page documents the internal design, algorithms, and numerical
methods used inside ``chaotic-pfc``.

Numba kernel architecture
-------------------------

The performance-critical kernels of the sweep pipeline are written in
Python with Numba JIT decorators, compiled to machine code on first call
and cached on disk. This section describes the key internal functions.

Hénon map iterators
~~~~~~~~~~~~~~~~~~~

Two private in-place iterator functions live in ``chaotic_pfc.sweep._kernel``:

``_henon_n12_inplace(x, x_new, alpha, beta, c)``
  Optimised for 1 or 2 filter taps. Uses a fixed-size unrolled loop over
  the filter dimension, avoiding dynamic array indexing overhead.

``_henon_nN_inplace(x, x_new, alpha, beta, c)``
  General-purpose for :math:`N \ge 3` taps. Uses a parametric loop
  over the filter coefficients.

Both operate **in-place** on pre-allocated state buffers to avoid
garbage collection pressure during the hot loop. The state is
double-buffered (ping-pong pattern) so that each iteration writes to an
alternating buffer, eliminating copy overhead.

Modified Gram-Schmidt accumulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``_mgs_accumulate(z, Ns, lyap_sum)`` performs the Modified Gram-Schmidt
(MGS) re-orthonormalisation of the perturbation vectors at each
iteration. Unlike classical Gram-Schmidt (CGS), MGS computes the
projection coefficients sequentially *after each projection
subtraction*, which significantly improves numerical stability for
near-degenerate subspaces:

1. For each vector :math:`v_i`:
   a. Project :math:`v_i` onto all remaining :math:`v_j` (:math:`j > i`).
   b. Subtract the projection *before* computing the next projection.
2. Accumulate :math:`\ln \|v_i\|` into ``lyap_sum``.

The factor-2 serialisation overhead of MGS over CGS is negligible
compared to the :math:`\mathcal{O}(N_s^3)` total cost of the inner
loop.

Adaptive early-stop mechanism
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``_adaptive_checkpoint(lyap_sum, Ns, n_use, n_done, n_iter_min, tol,
prev_est, streak, n_used)`` is called every
``_ADAPTIVE_CHECKPOINT_EVERY = 100``
iterations. It computes the current :math:`\lambda_{\max}` estimate and
checks whether it has stabilised:

.. math::

    \left| \lambda_{\text{current}} - \lambda_{\text{previous}} \right| < \text{tol}

If this condition holds for ``_ADAPTIVE_STREAK = 2`` consecutive
checkpoints *and* ``n_iter_min`` iterations have elapsed, the kernel
signals early termination and returns ``(cur, streak, n_done, True)``.
Otherwise it returns ``(cur, streak, n_used, False)``. The actual number
of iterations used is recorded in the ``SweepResult`` attribute
``n_iters_used``, available for the difficulty-map visualisation.

Lyapunov estimator kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~

``_lyap_online_n12`` and ``_lyap_online_nN`` are the inner Lyapunov
estimator kernels. They:

1. Evolve the perturbation vectors through the Jacobian (tangent map)
   and re-orthonormalise them (MGS) every ``_BENETTIN_K`` iterations.
2. Run ``n_map`` estimation iterations (or fewer, if adaptive
   early-stop triggers).
3. Return ``(best, n_used)``: the :math:`\lambda_{\max}` estimate for
   a single initial condition and the number of iterations used.

The ``n_discard`` burn-in is applied by ``_sweep_kernel`` *before* these
kernels are called, and the aggregation across ``n_initial`` independent
ICs is also performed by ``_sweep_kernel``.

The "online" naming reflects that the estimator updates continuously
during the trajectory, rather than collecting the full state history
and computing Lyapunov exponents offline.

Parallel sweep kernel
~~~~~~~~~~~~~~~~~~~~~

``_sweep_kernel`` is the single ``prange`` (or ``range``, without
Numba) parallel loop over all (order, cutoff) grid points. It receives
the precomputed FIR coefficient bank, perturbation tensor, and task
order permutation as inputs.

The ``_build_task_order`` function creates a permuted list of
``(order_idx, cutoff_idx)`` pairs that interleaves tasks from different
orders, ensuring balanced thread load. Without this permutation, a
naive loop over orders would assign threads to vastly unequal workloads
(the MGS inner loop scales as :math:`\mathcal{O}(N_s^3)` with the number
of filter taps :math:`N_s`).

Fixed-point stability analysis
------------------------------

:func:`~chaotic_pfc.dynamics.lyapunov.fixed_point_stability` provides a
quick eigenvalue-based sanity check before the full Lyapunov
simulation:

1. Compute the coordinates of the fixed point(s) of the filtered
   Hénon system.
2. Assemble the Jacobian matrix :math:`\mathbf{J}` of the expanded
   :math:`K'`-dimensional system at the fixed point.
3. Compute the eigenvalues of :math:`\mathbf{J}` via
    :func:`numpy.linalg.eigvals`.
4. Classify: if :math:`\max |\lambda_i| < 1`, the fixed point is
   linearly stable (periodic); if :math:`\max |\lambda_i| > 1`, the
   fixed point is unstable, and the full Lyapunov estimator is needed
   to determine whether the resulting orbit is chaotic or divergent.

This two-stage approach saves significant computation: points with
stable fixed points can often be classified without running the full
MGS estimator. However, points with unstable fixed points require the
full estimator because the Lyapunov exponent can be negative (periodic
orbit) or positive (chaotic) despite the instability.

FIR bank precomputation
-----------------------

The FIR coefficient bank is the largest precomputed data structure in
the sweep pipeline. For ``N_orders = 40`` orders and
``N_cutoffs = 100`` cutoffs, it contains:

* Shape ``(N_coef, N_cutoffs, max_taps)``: each ``(order, cutoff)``
  pair produces a filter of length ``order``, zero-padded to
  ``max_taps``.
* Shape ``(N_coef, N_cutoffs)``: the gain matrix maps each filter's
  total gain.

The bank is built by :func:`~chaotic_pfc.sweep.precompute_fir_bank`,
which calls :func:`scipy.signal.firwin` for each combination. The
coefficients are stored in **float64** (double precision) to match the
data type used throughout the Numba kernels.

Signal generators
-----------------

Three message waveform generators in :mod:`chaotic_pfc.dynamics.signals`
feed the communication pipeline:

:func:`~chaotic_pfc.dynamics.signals.binary_message`
  Produces a BPSK-style square wave of :math:`\{+1, -1\}` with a
  configurable bit period (in samples). At the default period of 20
  samples, each bit spans 20 iterations of the chaotic map.

:func:`~chaotic_pfc.dynamics.signals.sinusoidal_message`
  Produces a single-tone sine probe for spectral-response
  measurements. Useful for characterising the channel transfer
  function independently of the chaotic carrier.

:func:`~chaotic_pfc.dynamics.signals.text_message`
  Encodes an ASCII string as an NRZ BPSK bit stream (8 bits per
  character, bit ``1`` → ``+1``, bit ``0`` → ``-1``) and holds each bit
  for a configurable period. This is the generator used by the
  ``comm-*`` experiments.

PSD estimation
--------------

:func:`~chaotic_pfc.dynamics.spectral.psd_normalised` estimates the
power spectral density (PSD) via Welch's averaged periodogram method.
Key features:

* Returns **peak-normalised** PSD (maximum value set to 1) with
  frequency axis in :math:`\omega / \pi \in [0, 1]`.
* Supports seven window types: Hamming, Hann (Hanning), Blackman,
  Kaiser (:math:`\beta=5`), Blackman-Harris, Boxcar (rectangular),
  and Bartlett (triangular).
* The ``remove_dc`` option subtracts the mean before computing the
  PSD, suppressing the DC component.
* Wraps :func:`scipy.signal.welch` with internal parameter
  normalisation (``fs=2`` maps to :math:`\omega / \pi`).

The normalised frequency convention is essential for the sweep
pipeline, where the cutoff frequency :math:`\omega_c / \pi` directly
maps to the ``cutoff`` parameter of :func:`scipy.signal.firwin`.

Channel models
--------------

Beyond the basic :func:`~chaotic_pfc.comms.channel.ideal_channel` and
:func:`~chaotic_pfc.comms.channel.fir_channel`, the package provides:

:func:`~chaotic_pfc.comms.channel.awgn`
  Additive white Gaussian noise with configurable SNR (dB).

:func:`~chaotic_pfc.comms.channel.channel_impulsive`
  Middleton Class-A impulsive noise model, producing bursts of
  high-amplitude interference superimposed on AWGN.

:func:`~chaotic_pfc.comms.channel.channel_multipath`
  Configurable multipath propagation with user-specified tap delays
  (samples) and gain factors (linear). Models frequency-selective
  fading.

Translation layer
-----------------

``chaotic_pfc._i18n`` provides bilingual figure labels (Portuguese
and English) without requiring ``gettext`` at runtime. Features:

* Simple dictionary-based lookup via chaotic_pfc._i18n.t.
* Default language controllable via ``CHAOTIC_PFC_LANG`` environment
  variable or ``--lang`` CLI flag.
* Covers attractor titles, sensitivity axis labels, communication
  grid subplot titles.
* Falls back to the raw key if a translation is missing.

Configuration model
-------------------

The :mod:`chaotic_pfc.config` module uses a shallow hierarchy of
dataclasses:

.. code-block:: text

    ExperimentConfig
    ├── comm: CommConfig
    │   └── henon: HenonConfig          # alpha, beta
    ├── channel: ChannelConfig          # cutoff, num_taps
    ├── internal_fir: InternalFIRConfig # cutoff, num_taps, fir_coeffs()
    ├── spectral: SpectralConfig        # nfft, window_length, window, ...
    ├── lyapunov: LyapunovConfig        # n_iter, n_discard, perturbation, ...
    ├── plot: PlotConfig                # time_window, dpi, figures_dir, fmt
    ├── sweep: SweepConfig              # n_discard, n_map, n_initial, ...
    ├── seed: int = 42
    └── lang: str = "pt"

Each sub-config is a ``@dataclass`` with only primitive fields (int,
float, str) or nested dataclasses with primitives. This design enables:

* ``dataclasses.replace(cfg, seed=7)`` for test isolation.
* ``dataclasses.asdict(cfg)`` for serialisation.
* Type-safe access through attribute paths (``cfg.comm.henon.alpha``).
* Clear ownership: every configuration field belongs to exactly one
  subsystem.
