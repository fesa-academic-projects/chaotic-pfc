"""Consistency of the PFC technical core with the article text.

Three checks from the external review, kept as tests:

a) the symbolic Jacobian (SymPy) of system (4) for ``Nz = 5`` is compared
   entry by entry with matrix (5);
b) the Jacobian used in the code is compared with central finite differences
   of the code map at random points for ``Nz = 1, 2, 8 and 40``;
c) the literal implementation of system (4) is compared with the package map
   for ``Nz = 2, 3, 5, 8 and 40``.

The mapping between the text and the code is ``Ns = Nz + 1`` (filter order
against number of coefficients).

Independence of the references: in (a), system (4) and matrix (5) are written
with SymPy directly from the article equations, without calling package
functions. In (b), the numerical reference is a central finite difference of
the code map only, without using the Jacobian functions. In (c), the reference
from (4) is a literal implementation of the equation, also independent of the
package.
"""

from __future__ import annotations

import numpy as np
import pytest

ALPHA = 1.4
BETA = 0.3
STEP = 1e-6


def _kernel():
    """Import the kernel only where it is the object under test."""
    from chaotic_pfc.analysis.sweep import _kernel as K

    return K


def _state_dim(Ns: int) -> int:
    return 2 if Ns <= 2 else max(Ns, 4)


def _coeffs(Ns: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.random(Ns)
    return c / c.sum()


def _step(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    Ns = len(c)
    K = _kernel()
    x_in = np.asarray(x, dtype=float).copy()
    x_out = np.empty_like(x_in)
    if Ns <= 2:
        K._henon_n12_inplace(x_in, x_out, ALPHA, BETA, c)
    else:
        K._henon_nN_inplace(x_in, x_out, ALPHA, BETA, c)
    return x_out


def _analytic(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    Ns = len(c)
    K = _kernel()
    if Ns <= 2:
        xx = np.empty((2, 2))
        ww = np.empty((2, 2, 2))
        xx[0] = x[:2]
        ww[0] = np.eye(2)
        tick = K._propagate_n12(0, xx, ww, Ns, c, ALPHA, BETA)
        return ww[tick].copy()
    dim = _state_dim(Ns)
    xx = np.empty((2, dim))
    ww = np.empty((2, dim, Ns))
    xx[0] = x[:dim]
    ww[0] = np.vstack([np.eye(Ns), np.zeros((dim - Ns, Ns))])
    tick = K._propagate_nN(0, xx, ww, Ns, c, ALPHA, BETA)
    return ww[tick][:Ns, :].copy()


@pytest.mark.parametrize("Nz", [1, 2, 8, 40])
def test_code_jacobian_matches_finite_differences(Nz: int) -> None:
    """The kernel Jacobian reproduces the code map under finite differences."""
    Ns = Nz + 1
    dim = Ns
    worst = 0.0
    for seed in range(5):
        c = _coeffs(Ns, seed)
        rng = np.random.default_rng(100 + seed)
        x = 0.1 * rng.standard_normal(_state_dim(Ns))
        x[:dim] = np.clip(x[:dim], -0.5, 0.5)
        analytic = _analytic(x, c)[:dim, :dim]
        numeric = np.zeros((dim, dim))
        for k in range(dim):
            xp = x.copy()
            xm = x.copy()
            xp[k] += STEP
            xm[k] -= STEP
            fp = _step(xp, c)[:dim]
            fm = _step(xm, c)[:dim]
            numeric[:, k] = (fp - fm) / (2.0 * STEP)
        scale = np.maximum(np.abs(analytic), 1.0)
        worst = max(worst, float(np.max(np.abs(analytic - numeric) / scale)))
    assert worst < 1e-6, f"Nz={Nz}: maximum relative error {worst:.2e}"


def test_symbolic_jacobian_matches_matrix_eq5() -> None:
    """The symbolic Jacobian of (4) is matrix (5), for Nz = 5."""
    sp = pytest.importorskip("sympy")

    Ns = 6
    x = sp.symbols(f"x1:{Ns + 1}")
    c = sp.symbols(f"c0:{Ns}")
    f1 = ALPHA - x[2] ** 2 + BETA * x[1]
    f = [
        f1,
        x[0],
        c[0] * f1 + c[1] * x[0] + c[2] * x[1] + sum(c[j] * x[j] for j in range(3, Ns)),
        x[1],
    ]
    f.extend(x[j - 1] for j in range(4, Ns))
    symbolic = sp.Matrix(f).jacobian(x)

    matrix = sp.zeros(Ns, Ns)
    matrix[0, 1] = BETA
    matrix[0, 2] = -2 * x[2]
    matrix[1, 0] = 1
    matrix[2, 0] = c[1]
    matrix[2, 1] = c[0] * BETA + c[2]
    matrix[2, 2] = -2 * c[0] * x[2]
    for j in range(3, Ns):
        matrix[2, j] = c[j]
    matrix[3, 1] = 1
    for row in range(4, Ns):
        matrix[row, row - 1] = 1

    assert sp.simplify(symbolic - matrix) == sp.zeros(Ns, Ns)


def _eq4_map(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """System (4) of the article, written here without package functions."""
    Ns = len(c)
    out = np.empty(Ns)
    out[0] = ALPHA - x[2] ** 2 + BETA * x[1]
    out[1] = x[0]
    out[2] = c[0] * (ALPHA - x[2] ** 2 + BETA * x[1]) + c[1] * x[0] + c[2] * x[1]
    for j in range(3, Ns):
        out[2] += c[j] * x[j]
    if Ns > 3:
        out[3] = x[1]
    for j in range(4, Ns):
        out[j] = x[j - 1]
    return out


@pytest.mark.parametrize("Nz", [2, 3, 5, 8, 40])
def test_eq4_map_matches_code(Nz: int) -> None:
    """The literal reference from (4) reproduces the code map."""
    Ns = Nz + 1
    worst = 0.0
    for seed in range(10):
        c = _coeffs(Ns, seed)
        rng = np.random.default_rng(200 + seed)
        x = 0.1 * rng.standard_normal(_state_dim(Ns))
        reference = _eq4_map(x[:Ns], c)
        package = _step(x, c)[:Ns]
        worst = max(worst, float(np.max(np.abs(reference - package))))
    assert worst < 1e-12, f"Nz={Nz}: maximum absolute error {worst:.2e}"
