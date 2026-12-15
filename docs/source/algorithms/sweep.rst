.. _algorithms-sweep:

Parameter sweep architecture
============================

Motivation
----------

The Hénon map has two parameters :math:`(\alpha, \beta)`; the FIR-filtered
version adds the filter order :math:`N_z` and the cutoff frequency
:math:`\omega_c`, normalised as :math:`\omega_c/\pi`.  The central question of
the project is the following:
for which :math:`(N_z, \omega_c)` combinations does the map remain chaotic?

A single Lyapunov computation answers this for one grid point.  The
**parameter sweep** answers it for the entire 2‑D grid, producing the
classification maps that form the empirical backbone of the PFC.

Grid structure
--------------

The sweep runs over:

* **Orders** :math:`N_z = N_s - 1`, where :math:`N_s` is the number of FIR
  filter coefficients. Lowpass and bandpass filters sweep
  :math:`N_s \in \{2, \dots, 41\}`, i.e. :math:`N_z \in \{1, \dots, 40\}`.
  Highpass and bandstop filters require an even filter order :math:`N_z`
  (an odd number of coefficients), so they sweep
  :math:`N_z \in \{2, 4, \dots, 40\}` only.
* **Cutoff frequencies** :math:`\omega_c/\pi \in (0, 1)`: normalised cutoff
  frequency, with :math:`\omega_c` the cutoff frequency in rad/sample.

For each grid point :math:`(N_z, \omega_c)`:

1. A **FIR coefficient bank** is precomputed once per window type.
2. A **Lyapunov ensemble** of :math:`N_{\text{CI}}` initial conditions
   estimates :math:`\lambda_{\max}`.
3. The mean :math:`\lambda_{\max}` (and its standard deviation) is
   stored in the output :class:`~chaotic_pfc.sweep.SweepResult`.

The sweep uses a **hybrid estimator**: the default single-vector path
(described below) runs at :math:`O(N_s)` per iteration; cells whose
:math:`\lambda_{\max}` is close to the classification threshold
:math:`\theta = 5 \times 10^{-3}` (:math:`|\lambda - \theta| < 5 \times 10^{-3}`)
are transparently recomputed with the full spectrum.  The full-spectrum path
costs :math:`O(N_s^2)` per iteration for the Jacobian-vector products plus an
MGS re-orthonormalisation of :math:`O(N_s^3)` every :math:`K=10` iterations,
that is, :math:`O(N_s^2 + N_s^3/K)` amortised per iteration.  This eliminates
classification flips near the chaotic/non-chaotic transition while keeping the
common-case cost low.

The total cost therefore depends on the fraction :math:`f` of marginal cells:

.. math::

   \text{cost} \approx N_{\text{orders}} \times N_{\text{cutoffs}}
   \times N_{\text{CI}} \times N_{\text{map}}
   \times \left[ O(N_s) + f \cdot O(N_s^2 + N_s^3/K) \right]

Parallel architecture
---------------------

The sweep is a data-parallel problem parallelised with Numba:

**Numba prange with load-balanced task ordering.**

The entire sweep runs inside a single ``numba.prange`` loop
(``_sweep_kernel``).
Each thread receives a contiguous block of the iteration space
following Numba's static schedule.  To prevent load imbalance (grid
points with larger-order filters are proportionally more expensive),
the tasks are ordered by estimated cost before being interleaved
across threads by ``_build_task_order``.
This keeps every thread busy for approximately the same wall time
without any inter-process communication overhead.

**Why pre‑generated perturbations?**

Numba's ``prange`` cannot use NumPy's global random state (it would be
a data race).  Instead, the Python side pre‑generates all initial‑condition
perturbations with :func:`numpy.random.default_rng` seeded by the
user‑supplied seed.  The deterministic perturbation array is passed to the
JIT kernel as a read‑only input.

Adaptive early-stop
-------------------

Computing :math:`\lambda_{\max}` with :math:`N_{\text{map}} = 3000`
iterations gives a precise estimate; doing that for every grid point
is slow.  **Adaptive early‑stop** monitors the running estimate of
:math:`\lambda_{\max}` at checkpoints (every :math:`K_c = 100` iterations)
and exits early when the estimate stabilises.

The convergence criterion:

.. math::

   \left| \bar{\lambda}_k - \bar{\lambda}_{k-K_c} \right|
   < \varepsilon \quad \text{for } M \text{ consecutive checkpoints}

where :math:`\bar{\lambda}_k` is the running mean at checkpoint :math:`k`.
Default values: :math:`K_c = 100`, :math:`M = 2`, :math:`\varepsilon = 10^{-3}`.

Across the 184 versioned sweeps the effective accumulation horizon lands in a
narrow band: the median number of iterations per configuration is between about
**700 and 1200**, with a floor of 700 (the minimum before the criterion may
fire), and the cap of 3000 is reached at only 6 of the 552000 grid points.

On the Hamming lowpass sweep used for the communication link, adaptive early
stopping lowers the median number of accumulated iterations from 3,000 to
708 (``data/sweeps/Hamming (lowpass)/variables_lyapunov.npz``).

Benettin block reorthonormalisation
------------------------------------

The Modified Gram-Schmidt (MGS) reorthonormalisation at every iteration has
cost :math:`\mathcal{O}(N_s^3)` and would dominate the kernel. Following
Benettin et al. (Meccanica **15**:9-20, 1980), the tangent vectors are
propagated without MGS for :math:`K = 10` consecutive map iterations and
reorthonormalised once per block. The QR factorisation of a :math:`K`-step
product is mathematically equivalent to the product of the per-iteration
factors for the Lyapunov spectrum (the log of the determinant adds
correctly), up to finite-precision rounding.

The block period divides the adaptive checkpoint interval
(:math:`K \mid K_c = 100`), so every convergence
checkpoint falls on an orthonormalisation tick. A final partial-block
MGS runs when :math:`N_{\text{map}}` is not a multiple of :math:`K`
(the warmup divergence early-exit bypasses the partial block because the
Lyapunov sum is already NaN).

The block scheme removes the MGS from nine of every ten iterations,
reducing the dominant cost relative to per-iteration reorthonormalisation.

Single-vector estimator
-----------------------

The first column of the tangent matrix is **independent** of all other
columns in the MGS factorisation.  Under exact arithmetic, column 0 can
be evolved and normalised in isolation, and its growth rate is exactly
the largest Lyapunov exponent.  The per-iteration cost drops from
:math:`O(N_s^2 + N_s^3/K)` amortised (full-spectrum J@W plus block MGS)
to :math:`O(N_s)`.

The :math:`_v` kernel variants (``_lyap_online_core_v``,
``_propagate_v_n12``, ``_propagate_v_nN``) implement exactly this: they
evolve only the first tangent vector and accumulate
:math:`\log \|\mathbf{v}\|` once per Benettin block.

Hybrid fallback for marginal cells
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Finite-block MGS (:math:`K=10`) can cause adjacent finite-time exponents to
cross, so the single-vector estimator (which always picks column 0) can
differ from the true :math:`\lambda_{\max}` when another direction has a
larger finite-time exponent.

To eliminate the tiny probability of a classification flip near the
transition boundary, the sweep kernel applies a **hybrid strategy**:

1. Run the fast :math:`_v` path for all ICs.
2. If the cell's mean :math:`|\lambda - \theta| < 5 \times 10^{-3}` (the
   ``_VONLY_MARGIN`` half-width around ``LAMBDA_CHAOS_THRESHOLD``,
   :math:`\theta = 5 \times 10^{-3}`),
   re-run *all* ICs for that cell with the full-spectrum kernel.
3. The decision is atomic per cell: no cell mixes estimates from
   different estimators.

Across the 184 versioned sweeps, 23,000 of the 552,000 grid points
(4.17 %) were recomputed with this fallback. The reduced-grid regression
test ``tests/test_fallback_class_changes.py`` checks that the classification
is unchanged across the fallback modes. The fallback is kept because it
removes the classification-flip risk while adding recomputation only for
marginal cells.

Versioned checkpoint policy
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``.npz`` checkpoints committed to the repository were regenerated
with the current kernel (the cancellation-free positive fixed point and
the Benettin-K estimator) and are canonical: the regression test
``tests/test_sweep_regressions.py::test_mode1_bitexact_baseline``
reproduces them **bit for bit** with ``fallback_mode=1``.  A change that
breaks this equality is a regression, and the checkpoints must then be
regenerated deliberately with ``chaotic-pfc checkpoints regenerate``.

Checkpoint format
^^^^^^^^^^^^^^^^^

Each ``.npz`` stores ``h`` (the :math:`\lambda_{\max}` grid), ``h_desvio`` (its
standard deviation), ``num_taps_grid`` and ``cutoff_grid`` (the swept axes),
``window``, ``filter_type``, ``metadata`` (including ``bandwidth`` for newly
generated sweeps) and, for adaptive sweeps, ``n_iters_used``.
:func:`~chaotic_pfc.sweep.load_sweep` rejects the pre-0.9 key names
``coef`` and ``wcorte`` and any pickled object array. Files written before 0.9
must be opened with ``chaotic-pfc 0.8`` and saved again with
:func:`~chaotic_pfc.sweep.save_sweep`.

.. _backend-dependence:

Backend dependence (Numba versus pure Python)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The bit-for-bit reproduction above requires Numba. Without it
(``NUMBA_DISABLE_JIT=1``, or the ``chaotic_pfc._compat`` fallback) the
same sweep gives statistically equivalent, but not identical, exponents,
because the compiled tangent recurrence rounds slightly differently from the
interpreted one. The discrepancy is not in the map: the iteration and the
fixed point agree between the two backends, and no cell changes class. It
appears in the tangent-propagation kernels (``_propagate_v_nN`` and
``_propagate_nN``), whose sum-of-products recurrence
(``row2 = c1*w0 + cb02*w1 + m22*w2`` plus the ``tail`` accumulation) is
contracted or reassociated at the last bit by LLVM; the map's sensitive
dependence then amplifies that ~1 ULP seed. Install Numba (the ``[fast]``
extra) whenever the checkpoints must be reproduced exactly. The coefficient
bank itself comes from :func:`scipy.signal.firwin`, so the bit-for-bit
reproduction also depends on SciPy: ``data/sweeps/ENVIRONMENT.json`` records
the version used, ``tests/test_sweep_environment.py`` pins a fingerprint of the
coefficient banks, and a SciPy change that altered ``firwin`` would shift the
checkpoints.

Divergence handling (Option B)
------------------------------

An orbit is taken as unbounded when its state becomes non-finite (NaN or
infinity); from that iteration on every term of the exponent is
non-finite, so the simulation can be stopped.  The divergence rule has
three steps, as in the article:

1. **Estimator.** An initial condition whose state becomes non-finite is
   reported as non-finite.
2. **Burn-in.** A grid point is **divergent** when at least one of its
   ``n_initial`` initial conditions becomes non-finite during the
   ``n_discard`` burn-in iterations.
3. **After the burn-in.** An initial condition that becomes non-finite
   only inside the ``n_map`` estimation window is **discarded**, and the
   value of the grid point is the mean of :math:`\lambda_1` over the
   remaining initial conditions.  A point whose filter coefficients are
   non-finite is also divergent.

``run_sweep(per_ic=True)`` keeps the class of every initial condition.  The
burn-in rule then applies to one condition at a time: a condition that dies
during the burn-in is marked divergent and the remaining conditions are still
computed, so a point is no longer discarded because a single condition died.
The hybrid fallback is also applied per condition, on
``|lambda - LAMBDA_CHAOS_THRESHOLD| < _VONLY_MARGIN`` of that condition rather
than on the mean.  :func:`~chaotic_pfc.sweep.aggregate_ic_classes`
assigns each point the class with the strict majority of its conditions, and a
tie at the maximum becomes *indeterminate* (class ``3``), counted separately.
The per-IC codes are ``0`` non-chaotic, ``1`` chaotic, ``2`` divergent and
``3`` indeterminate, which is a separate scheme from ``OrbitClass``
(``-1``/``0``/``2``).  The default mode is unchanged and keeps reproducing the
versioned checkpoints bit for bit.

The original implementation used a sentinel value
:math:`-1 \times 10^{30}` to mark those points; **Option B** (applied in
v0.7.0) replaces it with **NaN**, which propagates correctly through all
downstream functions:
:func:`~chaotic_pfc.stats.area_summary` excludes it from the
chaotic/non-chaotic counts (third category: *divergent*), and
:func:`~chaotic_pfc.stats.lmax_statistics` ignores it when
computing means and confidence intervals.

Reproducibility
---------------

Every sweep is **deterministic** given the same seed:

1. The user seed (``seed`` kwarg) initialises a single
   :func:`numpy.random.default_rng` generator; there are no per‑worker
   sub‑seeds.
2. Initial‑condition perturbations are drawn on the Python side
   (before entering Numba).
3. The Numba kernel consumes those pre‑drawn perturbations and holds no
   random state of its own, only deterministic arithmetic.

Running the same sweep twice with the same seed produces byte‑identical
``.npz`` files.  This is critical for scientific reproducibility.  The CI runs a
dedicated ``baseline`` job that reproduces four frozen configurations **bit
for bit** (``CHAOTIC_PFC_RUN_BASELINE=1 pytest tests/test_sweep_regressions.py``);
the full 184-checkpoint comparison is done deliberately with ``make
regen-sweeps``.  A ``pipeline`` job smoke-tests the orchestration with
``chaotic-pfc run all --quick-sweep``.

Known limitations
-----------------

* **Sweep duration.**  The complete 184-sweep campaign took 622.8 s (about
  10 min) on a four-core Intel Core i7-8550U with eight threads, as reported in
  the JCIS manuscript (``data/sweeps/ENVIRONMENT.json``). An
  individual 4,000-point configuration takes seconds with Numba. The
  quick-mode parameters (~6 orders × 10 cutoffs × 3 ICs, with 50 burn-in
  iterations and 200 Lyapunov iterations) run in seconds and are used for
  CI smoke testing.

* **Memory.**  The FIR coefficient bank for 40 orders × 100 cutoffs
  requires about 1.3 MB (1.25 MB for the padded coefficients and 32 KB for
  the gains), negligible. The bottleneck is CPU, not memory.

* **Warmup compilation.**  The first call to ``_sweep_kernel`` triggers
  Numba's JIT compilation, which adds a few seconds of startup time.
  The orchestration layer runs a tiny warmup sweep (``warmup=True``)
  so that the actual sweep benefits from the cached native code.
