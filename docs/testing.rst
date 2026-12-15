.. _testing:

Property-based testing
======================

In addition to traditional example-based unit tests, ``chaotic-pfc``
uses `Hypothesis <https://hypothesis.readthedocs.io>`__ to verify
**mathematical invariants**: properties that must hold across the
entire input domain, not just for a few hand-picked examples.

What is property-based testing?
--------------------------------

Instead of writing:

.. code-block:: python

   def test_henon_a14_b03():
       X, Y = henon_standard(100, alpha=1.4, beta=0.3)
       assert X.shape == (101,)

you write:

.. code-block:: python

   @given(alpha=st.floats(0.1, 2.0), beta=st.floats(0.01, 0.9), n=st.integers(5, 50))
   def test_henon_output_length(self, alpha, beta, n):
       X, Y = henon_standard(n, alpha=alpha, beta=beta)
       assert len(X) == n + 1

Hypothesis generates hundreds of random ``(alpha, beta, n)`` tuples and
checks the invariant for every one. When a counterexample is found,
Hypothesis **shrinks** it to the simplest failing case and prints a
minimal reproduction.

Properties currently tested
----------------------------

.. list-table::
   :header-rows: 1

   * - Function
     - Property
   * - ``henon_standard``
     - Output is either all-finite or diverges monotonically (once NaN appears, it never recovers).
   * - ``henon_standard``
     - Output length equals ``n + 1``.
   * - ``henon_filtered``
     - With stable lowpass FIR, output has correct shape.
   * - ``lyapunov_henon2d``
     - For (alpha, beta) very near (1.4, 0.3), if the orbit stays bounded, λ_max > 0.
   * - ``lyapunov_henon2d``
     - λ₁ + λ₂ = ln(beta) for any bounded orbit (analytical identity).
   * - ``binary_message``
     - Output values in {−1, +1}, shape (N,).
   * - ``sinusoidal_message``
     - Output in [−1, 1], all finite.
   * - ``area_summary``
     - n_chaotic + n_non_chaotic + n_divergent = n_total (counting invariant).
   * - ``lmax_statistics``
     - When n_used ≥ 3, the 95% CI contains the mean.
   * - ``consolidate_kaiser``
     - At most 1 Kaiser entry per filter type after consolidation.
   * - ``consolidate_kaiser``
     - Non-Kaiser windows pass through unchanged.

Running locally vs. CI
-----------------------

Two Hypothesis profiles control the trade-off between speed and
thoroughness:

.. list-table::
   :header-rows: 1

   * - Profile
     - ``max_examples``
     - Use case
   * - ``dev``
     - 50
     - Local development (default)
   * - ``ci``
     - 500
     - CI pipeline

.. code-block:: bash

   # Local dev (fast, default)
   pytest tests/test_properties.py

   # CI thoroughness
   pytest tests/test_properties.py --hypothesis-profile=ci

   # Run with full test suite
   pytest --hypothesis-profile=ci

The CI workflow (``.github/workflows/ci.yml``) uses ``--hypothesis-profile=ci``
automatically.

Custom strategies
-----------------

Reusable input generators live in ``tests/_hypothesis_strategies.py``:

* ``safe_henon_params()``: (alpha, beta) in the bounded-chaos regime
* ``finite_initial_conditions(dim)``: IC vectors avoiding overflow
* ``lowpass_fir_params()``: (N_filter, wc) for stable lowpass FIR
* ``finite_ndarrays(shape)``: arbitrary finite arrays
* ``arrays_with_nan()``: arrays with NaN sprinkled in
* ``small_sweep_results()``: synthetic SweepResult-like data

Adding a new property test
---------------------------

1. Decide the invariant: what MUST be true for ALL valid inputs?
2. Write a strategy (or reuse an existing one) that generates valid inputs.
3. Decorate the test method with ``@given(...)``.
4. Use ``@settings(max_examples=N, deadline=Ms)`` to bound runtime.
5. Run Hypothesis; if it finds a counterexample, investigate whether
   it is a bug in the code or a flaw in the property formulation.

.. note::

   Property-based tests **complement** example-based tests. They do
   not replace them.  Example tests document expected behaviour for
   specific, meaningful cases; property tests guard against
   regressions in edge cases that humans would never write manually.

Fuzzing
-------

The public API is covered by contract fuzzing in ``tests/test_contract.py``.
The test discovers every function and class in ``__all__``, exercises each with
valid baseline arguments, and then with one or two mutated arguments. The
contract requires each call to return a value of the documented shape or raise
``InvalidParameterError`` (or ``TypeError`` for wrong Python types); any other
exception, silent ``NaN`` or incoherent shape fails.

The regular CI ``contract`` job runs the short profile with Numba JIT disabled
(``NUMBA_DISABLE_JIT=1``) together with the kernel suites. The weekly
``contract-deep`` workflow runs the longer ``contract_deep`` profile with the
``ci`` Hypothesis profile.

Performance benchmarks
----------------------

In addition to correctness tests, ``chaotic-pfc`` includes a
`pytest-benchmark <https://pytest-benchmark.readthedocs.io>`__ suite
measuring hot-path performance. Local runs can compare against the committed
baseline, while the CI ``benchmark`` job runs only on pull requests and
compares the pull-request head against its base commit on the same runner.

The benchmarks cover the map iterators, the Lyapunov estimators and a
quick-mode sweep. Timings are machine-dependent; recorded reference values
live under ``benchmarks/baseline/`` and can be compared with the current
machine when needed.

.. list-table::
   :header-rows: 1

   * - Benchmark
     - Operation
   * - ``test_henon_standard_1000_iters``
     - Hénon map, 1000 iterations
   * - ``test_henon_generalised_1000_iters``
     - Generalised Hénon, 1000 iterations
   * - ``test_henon_filtered_1000_iters``
     - FIR-filtered Hénon (c0=1, c1=0), 1000 iterations
   * - ``test_henon_order_n_1000_iters``
     - Order-N Hénon (Nc=4), 1000 iterations
   * - ``test_henon_standard_10000_iters``
     - Hénon map, 10 000 iterations
   * - ``test_lyapunov_henon2d_2000_iters``
     - Single Lyapunov, 2000 QR steps
   * - ``test_lyapunov_max_4d_2000_iters``
     - 4-D pole-filtered Lyapunov, 2000 QR steps
   * - ``test_lyapunov_ensemble_25_ics``
     - 25-IC ensemble, 500 QR steps each
   * - ``test_mini_sweep_30_points``
     - Quick-mode sweep, 30 grid points

.. code-block:: bash

   # Run all benchmarks
   pytest benchmarks/ --benchmark-only

   # Compare against baseline (fails if any mean regresses >25%)
   pytest benchmarks/ --benchmark-only \\
     --benchmark-compare=benchmarks/baseline/baseline_v0_7_0.json \\
     --benchmark-compare-fail=mean:25%

The CI ``benchmark`` job is advisory (``continue-on-error: true``): it runs
the suite on the base and head revisions, compares their mean times with a
25% threshold, and publishes the comparison to the workflow summary without
blocking the pull request.
