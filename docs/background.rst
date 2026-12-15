.. _background:

Background
==========

This page presents the theoretical foundations of ``chaotic-pfc``,
covering the dynamics, signal processing, and communication principles
behind chaos-based digital communication with FIR-filtered Hénon maps.

Physical-layer security and chaos-based communication
-----------------------------------------------------

Chaos-Based Communication Systems (CBCS) use chaotic carriers whose
broadband spectrum and noise-like appearance make interception harder,
which motivates their use as carriers in communication systems
[Baptista2021]_ [Kaddoum2016]_. Because of these properties, CBCS are often
discussed among physical-layer security (PLS) approaches
[Mukherjee2014]_, and surveys of wireless chaos-based systems list the
spreading of the transmitted spectrum and robustness to multipath fading
among their motivations [Kaddoum2016]_.

This approach exploits the intrinsic properties of the chaotic carrier
signal:

* **Broad bandwidth**: the signal occupies a wide portion of the
  spectrum, resembling white noise.
* **Noise-like appearance**: the waveform shows no discernible pattern
  to an observer lacking the system parameters.
* **Sensitivity to initial conditions (SDIC)**: small mismatches in the
  generator parameters cause exponential divergence of the trajectories,
  preventing synchronisation without the transmitter parameters.

The message is embedded in a chaotic orbit, so the transmitted signal is
not a conventionally encrypted payload. The scheme does not provide
cryptographic security: proposals based on chaotic masking have been
broken by cryptanalysis [Alvarez2003]_ [AlvarezLi2006]_, and the generator
parameters act as a shared secret without cryptographic key management or
a guarantee of secrecy. Chaos is therefore treated as a complementary
low-probability-of-interception layer that increases privacy without
guaranteeing secrecy (see :doc:`security`). The scientific foundation for
CBCS was established in 1990 when Pecora and Carroll demonstrated that
two chaotic systems could be synchronised [Pecora1990]_.

The Hénon map
-------------

The Hénon map is a two-dimensional discrete-time dynamical system
introduced by Michel Hénon in 1976 as a simplified model of a Poincaré
section of continuous systems. Its mathematical simplicity, analytic
Jacobian, and rich dynamics make it a standard paradigm for chaotic signal
generation [Henon1976]_ [Alligood1996]_.

Generalised form
~~~~~~~~~~~~~~~~

The system used throughout the library is the generalised form,
written in coupled-oscillator notation:

.. math::

    x_1[n+1] &= \alpha - x_1[n]^2 + \beta \, x_2[n] \\
    x_2[n+1] &= x_1[n]

where :math:`x_1[n]` and :math:`x_2[n]` are the state variables at
discrete time :math:`n`, and the parameters :math:`(\alpha, \beta)`
control the dynamical behaviour. This form is equivalent to the
classic Hénon map (which uses :math:`1 - a\,x_n^2 + y_n`,
:math:`y_{n+1} = b\,x_n`) under a linear change of variables;
both share the same Lyapunov spectrum.

Canonical chaotic regime
~~~~~~~~~~~~~~~~~~~~~~~~

For the parameter pair

.. math::

    (\alpha, \beta) = (1.4, 0.3)

the map exhibits a **strange attractor** with a positive largest Lyapunov
exponent :math:`\lambda_1 \approx 0.42`, which confirms chaos
[Sprott2003]_, and sensitive dependence on initial conditions (SDIC):
nearby trajectories separate exponentially fast.

Parameter dependence
^^^^^^^^^^^^^^^^^^^^

Depending on the parameters and on the initial condition, an orbit may
converge to a fixed point, converge to a periodic orbit, behave
chaotically, or diverge (become unbounded) [Alligood1996]_. For example,
with :math:`\alpha = 0.9` and :math:`\beta = 0.3`, two nearby orbits
converge to the same period-2 orbit, whereas :math:`(\alpha, \beta) =
(1.4, 0.3)` is chaotic. The parameter space contains organised regions of
periodic, chaotic, and diverging orbits [Gallas1993]_.

The parameter :math:`\beta` controls area contraction: since
:math:`\det \mathbf{J} = -\beta`, :math:`|\beta| < 1` makes the map
area-contracting (dissipative), while :math:`|\beta| > 1` makes it
area-expanding [Alligood1996]_.

Variants implemented in the package
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Generalised Hénon** (:func:`~chaotic_pfc.dynamics.maps.henon_generalised`)
  Uses :math:`\alpha` and :math:`\beta` as parameters, expressed in
  a coupled-oscillator form:

  .. math::

     x_1[n+1] = \alpha - x_1[n]^2 + \beta \, x_2[n]

  This form is convenient for sweeping the parameter space when the
  dissipative coupling :math:`\beta` is the object of study.

**Filtered Hénon** (:func:`~chaotic_pfc.dynamics.maps.henon_filtered`)
  Passes the state through a two-coefficient FIR filter before feeding back:

  .. math::

     x_1[n+1] = \alpha - (c_0 x_1[n] + c_1 x_1[n-1])^2 + \beta \, x_2[n]

  With :math:`c_0 = 1, c_1 = 0` this reduces to the generalised map.
  With nontrivial :math:`(c_0, c_1)` the filtered term introduces an
  additional degree of freedom.

**Order-N Hénon** (:func:`~chaotic_pfc.dynamics.maps.henon_order_n`)
  Generalises to :math:`N_s` filter coefficients (:math:`N_s \ge 3`),
  yielding an :math:`N_s`-dimensional state vector. This is the main
  workhorse of the parameter-sweep pipeline. For :math:`N_s = 2`, the
  filtered Hénon map handles the two coefficients; with :math:`c_0 = 1,
  c_1 = 0` it reproduces the standard map.

FIR filtering and band-limited chaos
-------------------------------------

The bandwidth problem
~~~~~~~~~~~~~~~~~~~~~

Chaotic signals are **inherently broadband**: their continuous power
spectrum extends over a wide frequency range. However, physical
transmission channels are invariably **band-limited**: every real-world
communication medium (copper wire, optical fibre, radio-frequency
spectrum) imposes a finite bandwidth constraint.

Transmitting a broadband chaotic signal through a band-limited channel
without adaptation results in severe distortion, compromising both
synchronisation quality and message recovery.

Filter in the feedback loop
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To reconcile bandwidth constraints with chaotic signal generation,
Eisencraft et al. (2009) proposed inserting a discrete-time linear filter
in the feedback loop of the chaotic generator [Eisencraft2009]_, and
Fontes and Eisencraft (2016) showed that a finite impulse response (FIR)
filter does not prevent synchronisation [Fontes2016]_. The filter design
relies on classical signal-processing techniques: windowing methods
(Hamming, Blackman, Kaiser), as established by Oppenheim and Schafer and
by Harris [Oppenheim2009]_ [Harris1978]_.

In this architecture, the variable :math:`x_1[n]` in the nonlinearity
:math:`x_1[n]^2` is replaced by the *filtered* version
:math:`x_3[n] = \sum_{k=0}^{N_s-1} c_k \, x_1[n-k]`, where
:math:`c_k` are the :math:`N_s` FIR coefficients and the filter order is
:math:`N_z = N_s - 1` (the number of zeros).

The result is a **band-limited chaotic signal** whose spectrum is shaped
by the FIR filter, making it compatible with practical channel bandwidth
constraints without sacrificing chaotic behaviour, *provided* the filter
parameters are chosen within regions that preserve the chaotic regime. At
the orders studied, the realised filters can depart from their nominal
specification, so the preservation of chaos and the actual spectral
confinement must be verified for each design.

Dimensionality expansion
~~~~~~~~~~~~~~~~~~~~~~~~

Inserting an FIR filter into the feedback loop expands the system
dimensionality. For a filter with :math:`N_s` coefficients the resulting
filtered system has dimension

.. math::

    K = N_s \quad (N_s \ge 3), \qquad K = 2 \quad (N_s \le 2),

as in the article: the state gathers the two map variables, the filter
output :math:`x_3` and the delayed samples. The stability analysis then
requires the Jacobian matrix of the expanded :math:`K \times K` system.
(The implementation reserves one extra auxiliary state slot when
:math:`N_s = 3`, which never affects the dynamics.)

Bifurcation cascades and coexisting attractors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Borges and Eisencraft showed numerically that, for a two-coefficient
filter, the coefficients determine whether the generated signals converge
to a fixed point, are periodic or chaotic, or diverge, with bifurcation
cascades, coexisting attractors, and crises [BorgesCSF2022]_. The linear
filter interacts non-trivially with the map's nonlinearity, so the regime
can change abruptly as the coefficients vary.

Regular regimes matter for link design: if quantisation errors or
hardware variations move the system into a fixed-point or periodic
regime, the carrier becomes predictable and loses the
low-probability-of-interception advantage of chaos.

This interaction motivates the **central research question** of the
project:

   *Under what conditions does FIR filtering preserve the chaotic regime
   under bandwidth constraints?*

Lyapunov exponents
------------------

Definition
~~~~~~~~~~

The **largest Lyapunov exponent** :math:`\lambda_{\max}` quantifies
the average rate of exponential divergence (or convergence) of
infinitesimally close trajectories in phase space [Alligood1996]_:

.. math::

    \lambda_{\max} = \lim_{n \to \infty} \frac{1}{n}
    \sum_{k=1}^{n} \ln \frac{\| \delta \mathbf{x}_k \|}
                              {\| \delta \mathbf{x}_0 \|}

where :math:`\delta \mathbf{x}_k` is the perturbation vector at
iteration :math:`k`, evolved through the tangent map of the system
[Wolf1985]_.

Classification
~~~~~~~~~~~~~~

.. list-table:: Orbit classification
   :header-rows: 1
   :widths: 25 50 25

   * - Condition
     - Meaning
     - Class
   * - Bounded orbit with :math:`\lambda_1 > \theta`
     - Exponential divergence of nearby trajectories; SDIC present
     - **Chaotic**
   * - Bounded orbit with :math:`\lambda_1 \leq \theta`
     - Trajectory converges to a fixed point or a periodic/quasiperiodic
       orbit; weakly chaotic orbits below the threshold are also counted
       here
     - **Non-chaotic**
   * - Orbit becomes unbounded during the simulation
     - State becomes non-finite (NaN or infinity); :math:`\lambda_1` is
       returned as NaN
     - **Divergent**

.. important::

   The classification uses the threshold :math:`\theta = 5 \times 10^{-3}`.
   An orbit that becomes unbounded during the simulation is classified as
   **divergent**, which describes the orbit class; the orbit itself is
   unbounded. The condition :math:`\lambda_1 > \theta` is the operational
   indicator that nearby trajectories separate exponentially (SDIC). This
   is the metric used throughout the sweep pipeline to classify each
   (order, cutoff frequency) grid point; it does not by itself guarantee
   secure communication (see :doc:`security`).

Combinatorial validation protocol
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The sweep pipeline estimates :math:`\lambda_{\max}` at **every point**
of a 2-D grid of (filter order :math:`N_z`, cutoff frequency
:math:`\omega_c`) pairs, building a classification map of the entire
parameter space. For each grid point:

1. **FIR bank precomputation**: all filter coefficient sets are
   computed once using SciPy's :func:`~scipy.signal.firwin`.

2. **Initial condition generation**: each component of the :math:`N_{\text{IC}}`
   initial conditions is drawn as :math:`p_k^+ + 0.1\,U`, with :math:`U` uniform
   in :math:`[0,1)`, a cube of edge :math:`0.1` with a vertex at the positive
   fixed point :math:`\mathbf{p}^+`.

3. **Transient discard**: the first :math:`N_{\text{discard}}`
   iterations are discarded to eliminate transient dynamics. A grid point
   is classified as divergent when at least one of its initial conditions
   becomes non-finite during this burn-in.

4. **Lyapunov estimation**: :math:`N_{\text{map}}` iterations are
   performed, propagating a **single tangent vector** multiplied by the Jacobian
   and renormalised every ten iterations; the full :math:`N_s`-vector
   Gram-Schmidt spectrum is computed only for the marginal cells
   (``fallback_mode=1``).

5. **Ensemble aggregation**: :math:`\lambda_{\max}` is reported as
   the mean over the finite initial conditions; an initial condition that
   becomes non-finite only after the burn-in is discarded.

Tangent-map method and Modified Gram-Schmidt
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tangent-map method propagates both the main orbit and a set of
linearised perturbation vectors simultaneously [Alligood1996]_. However,
the exponential growth of these vectors would quickly cause numerical
overflow or collapse (all vectors aligning with the dominant eigen-direction).

In the sweep kernel, the production path propagates a single tangent vector
multiplied by the Jacobian and renormalises it every ten iterations (see
:doc:`/source/algorithms/sweep`). The full **Modified Gram-Schmidt (MGS)**
procedure re-orthonormalises the :math:`N_s` perturbation vectors in blocks of
ten iterations when a marginal cell is recomputed with the full-spectrum
fallback (``fallback_mode=1``); the standalone validation estimators apply MGS
at every iteration. The logarithmic scaling factors are accumulated for the
final estimate of :math:`\lambda_{\max}`, and the kernels are compiled with
Numba JIT for performance.

Fixed-point stability
~~~~~~~~~~~~~~~~~~~~~

For the filtered Hénon map, the fixed points satisfy
:math:`G^2 p^2 + (1-\beta)p - \alpha = 0`, where :math:`G = \sum_k c_k`
is the filter DC gain. The positive fixed point depends on the filter
only through :math:`G` [BorgesCNSNS2024]_. For :math:`G = 0`, the filter
output vanishes at the fixed point, :math:`x_3 = Gp = 0`, and the
linearisation of the map has eigenvalues :math:`\pm\sqrt{\beta}` for the
two-dimensional block; for :math:`|\beta| < 1` they lie inside the unit
circle, so the fixed point is locally stable for any choice of
coefficients and nearby orbits converge to it. For nonzero :math:`G`, the
location of the fixed point depends on :math:`G` and the remaining
dynamics also depend on the coefficient distribution and on the zero
locations of the filter in the complex plane [BorgesCNSNS2024]_.

This dependence motivates the need for a systematic (rather than
pointwise) characterisation of the filters employed.

Numba JIT acceleration
~~~~~~~~~~~~~~~~~~~~~~

The full-spectrum Lyapunov computation is
:math:`\mathcal{O}(N_s^3)` per iteration due to the MGS
re-orthonormalisation of the :math:`N_s` tangent vectors. The production
sweep reduces this cost by propagating a single tangent vector at
:math:`\mathcal{O}(N_s)` per iteration and recomputing with the full
spectrum only for marginal cells. Numba JIT compilation avoids the
overhead of the Python loop, enabling sweeps with up to :math:`N_s = 41`
filter coefficients, :math:`N_{\text{IC}} = 25` initial conditions per grid
point, and :math:`N_{\text{map}} = 3\,000` iterations per IC, totalling up
to :math:`40 \times 100 = 4\,000` grid points per configuration (2,000 for
the filter types that use even orders only). The 184-sweep
campaign took 622.8 s on an Intel Core i7-8550U with eight threads
(about 10 min on a four-core laptop), as reported in the JCIS manuscript;
without Numba the same sweeps require considerably more time.

Pecora-Carroll synchronisation
-------------------------------

Principle
~~~~~~~~~

The receiver runs a copy of the transmitter's chaotic oscillator driven
by the received signal. This is formalised as a **conditional response
subsystem**: given a master chaotic system with state vector
:math:`\mathbf{x}[n]`, a slave subsystem is synchronised when:

.. math::

    \|\mathbf{x}[n] - \hat{\mathbf{x}}[n]\| \to 0
    \quad \text{as} \quad n \to \infty

where :math:`\hat{\mathbf{x}}[n]` is the receiver state.

A sufficient condition for convergence is that the **conditional Lyapunov
exponents** of the slave subsystem are negative, so that perturbations in
the state difference are attenuated over iterations [Pecora1990]_. For the
unfiltered Hénon map, the error state of a receiver driven by the
transmitted signal obeys :math:`e_1[n+1] = \beta e_2[n]` and
:math:`e_2[n+1] = e_1[n]`, with eigenvalues :math:`\pm\sqrt{\beta}`;
for :math:`|\beta| < 1` the error tends to zero. Inserting the same FIR
filter in both transmitter and receiver preserves this synchronisation
condition for any choice of coefficients [Fontes2016]_.

Receiver equations for the 2-D Hénon
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the generalised 2-D Hénon, the receiver state evolves as:

.. math::

    y_1[n+1] &= \alpha - r[n]^2 + \beta \, y_2[n] \\
    y_2[n+1] &= y_1[n]

where :math:`r[n]` is the received (possibly channel-distorted) carrier.
The receiver does **not** use its own :math:`y_1[n]` in the
nonlinearity; instead, it is driven by :math:`r[n]`, which carries the
transmitter state plus the embedded message.

After the initial transient, the receiver state converges:
:math:`y_1[n] \approx x_1[n]`. The message is then recovered by
subtracting the local estimate:

.. math::

    \hat{m}[n] \approx m[n] = \frac{r[n] - y_1[n]}{\mu}

where :math:`\mu` is the modulation depth (a small positive constant;
:math:`\mu = 0.01` in the communication experiments).

References
----------

.. [Alligood1996] K. T. Alligood, T. D. Sauer, J. A. Yorke.
   *Chaos: An Introduction to Dynamical Systems*. Springer-Verlag New York,
   1996. DOI: 10.1007/b97589

.. [Alvarez2003] G. Alvarez, F. Montoya, M. Romera, G. Pastor.
   "Cryptanalysis of a chaotic secure communication system."
   *Physics Letters A*, vol. 306, no. 4, pp. 200-205, 2003.
   DOI: 10.1016/S0375-9601(02)01502-5

.. [AlvarezLi2006] G. Alvarez, S. Li.
   "Some basic cryptographic requirements for chaos-based cryptosystems."
   *International Journal of Bifurcation and Chaos*, vol. 16, no. 8,
   pp. 2129-2151, 2006. DOI: 10.1142/S0218127406015970

.. [Baptista2021] M. S. Baptista.
   "Chaos for Communication."
   *Nonlinear Dynamics*, vol. 105, no. 2, pp. 1821-1841, 2021.
   DOI: 10.1007/s11071-021-06644-4

.. [BorgesCSF2022] V. S. Borges, M. Eisencraft.
   "A Filtered Hénon Map."
   *Chaos, Solitons & Fractals*, vol. 165, p. 112865, 2022.
   DOI: 10.1016/j.chaos.2022.112865

.. [BorgesCNSNS2024] V. S. Borges, M. T. M. Silva, M. Eisencraft.
   "Chaotic Properties of an FIR Filtered Hénon Map."
   *Communications in Nonlinear Science and Numerical Simulation*,
   vol. 131, p. 107845, 2024. DOI: 10.1016/j.cnsns.2024.107845

.. [Eisencraft2009] M. Eisencraft, R. D. Fanganiello, L. A. Baccalá.
   "Synchronization of Discrete-Time Chaotic Systems in Bandlimited
   Channels." *Mathematical Problems in Engineering*, vol. 2009,
   pp. 1-12, 2009. DOI: 10.1155/2009/207971

.. [Fontes2016] R. T. Fontes, M. Eisencraft.
   "A Digital Bandlimited Chaos-Based Communication System."
   *Communications in Nonlinear Science and Numerical Simulation*,
   vol. 37, pp. 374-385, 2016. DOI: 10.1016/j.cnsns.2015.12.023

.. [Gallas1993] J. A. C. Gallas.
   "Structure of the Parameter Space of the Hénon Map."
   *Physical Review Letters*, vol. 70, no. 18, pp. 2714-2717, 1993.
   DOI: 10.1103/PhysRevLett.70.2714

.. [Harris1978] F. J. Harris.
   "On the Use of Windows for Harmonic Analysis With the Discrete Fourier
   Transform." *Proceedings of the IEEE*, vol. 66, no. 1, pp. 51-83,
   1978. DOI: 10.1109/PROC.1978.10837

.. [Henon1976] M. Hénon.
   "A Two-Dimensional Mapping With a Strange Attractor."
   *Communications in Mathematical Physics*, vol. 50, no. 1, pp. 69-77,
   1976. DOI: 10.1007/BF01608556

.. [Kaddoum2016] G. Kaddoum.
   "Wireless Chaos-Based Communication Systems: A Comprehensive Survey."
   *IEEE Access*, vol. 4, pp. 2621-2648, 2016.
   DOI: 10.1109/ACCESS.2016.2572730

.. [Mukherjee2014] A. Mukherjee, S. A. A. Fakoorian, J. Huang,
   A. L. Swindlehurst.
   "Principles of Physical Layer Security in Multiuser Wireless Networks:
   A Survey." *IEEE Communications Surveys & Tutorials*, vol. 16, no. 3,
   pp. 1550-1573, 2014. DOI: 10.1109/SURV.2014.012314.00178

.. [Oppenheim2009] A. V. Oppenheim, R. W. Schafer.
   *Discrete-Time Signal Processing*. 3rd ed. Prentice Hall, 2009.
   ISBN: 978-0131988422

.. [Pecora1990] L. M. Pecora, T. L. Carroll.
   "Synchronization in Chaotic Systems."
   *Physical Review Letters*, vol. 64, no. 8, pp. 821-824, 1990.
   DOI: 10.1103/PhysRevLett.64.821

.. [Sprott2003] J. C. Sprott.
   *Chaos and Time-Series Analysis*. Oxford University Press, 2003.
   ISBN: 978-0198508397. DOI: 10.1093/oso/9780198508397.001.0001

.. [Wolf1985] A. Wolf, J. B. Swift, H. L. Swinney, J. A. Vastano.
   "Determining Lyapunov Exponents From a Time Series."
   *Physica D: Nonlinear Phenomena*, vol. 16, no. 3, pp. 285-317, 1985.
   DOI: 10.1016/0167-2789(85)90011-9
