r"""Integrals of the form $\int_0^\Psi (\Psi - \Psi')^a F(\Psi') \, d\Psi'$.

Both the inversion of a density to a distribution function and the moments of
one are integrals of this kind along the radius, with $\Psi' = \Psi(r')$ for
$r'$ from $r$ to infinity.
"""

__all__: list[str] = []

import functools as ft

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import numpy as np
from numpy.polynomial import legendre

import quaxed.numpy as jnp

_POWER: Final = 3.0
r"""$k$ in the substitution $r' = r (1 - s)^{-k}$.

It is 4 in `spherical_jeans`. Here the density is differentiated up to four
times, with a gradient through the inversion. For a steep density, or one written
in high powers of a length, that can overflow float64 at the outer nodes, and a
smaller $k$ keeps them closer in.
"""


@ft.lru_cache(maxsize=32)
def _rule(order: int) -> tuple[Any, Any, Any, Any]:
    r"""Gauss-Legendre nodes and weights on [0, 1] and two matrices, in numpy.

    `cumulative @ f(s)` is $\int_0^{s_j} f \, ds$, and `modes[j, m]` is
    $(2m + 1) P_m(2 s_j - 1)$.
    """
    x, w = legendre.leggauss(order)
    m = np.arange(order)
    modes = legendre.legvander(x, order - 1) * (2 * m + 1)
    # The integral of P_m(2s - 1) from 0 is -(1 - x^2) P_m'(x) / (2 m (m + 1)),
    # which stays accurate next to the ends, and s for m = 0.
    dp = np.stack([legendre.legval(x, legendre.legder(e)) for e in np.eye(order)[1:]])
    integral = np.concat(
        [(x[None] + 1) / 2, -(1 - x**2) * dp / (2 * m[1:] * (m[1:] + 1))[:, None]]
    )
    return (x + 1) / 2, w / 2, integral.T @ (modes.T * w / 2), modes


class AbelNodes(NamedTuple):
    """The nodes for a radius `r`, on the first axis of each array."""

    s: Any
    r: Any
    """The radii."""
    jac: Any
    r"""$d\ln r' / ds$."""
    dpsi_ds: Any
    r"""$|d\Psi' / ds|$."""
    drop: Any
    r"""$\Psi(r) - \Psi(r')$."""
    psi: Any
    r"""$\Psi(r)$, without the node axis."""


def abel_nodes(dphi_dr: Callable[[Any], Any], r: Any, order: int) -> AbelNodes:
    r"""Return the nodes for the integrals from `r` outwards."""
    s, w, cumulative, _ = (jnp.asarray(x, dtype=r.dtype) for x in _rule(order))
    s_ = jnp.reshape(s, s.shape + (1,) * jnp.ndim(r))
    rp = r * (1 - s_) ** -_POWER
    jac = _POWER / (1 - s_)
    dpsi_ds = rp * dphi_dr(rp) * jac
    drop = jnp.tensordot(cumulative, dpsi_ds, axes=1)
    # At r = 0 the nodes collapse, and psi would be 0 instead of Psi(0)
    psi = jnp.where(r > 0, jnp.tensordot(w, dpsi_ds, axes=1), jnp.nan)
    return AbelNodes(s_, rp, jac, dpsi_ds, drop, psi)


def abel_integral(nodes: AbelNodes, a: Any, f: Any) -> Any:
    r"""Return $(a + 1) \int_0^1 (\Psi - \Psi')^a f \, ds$, for a scalar $a \geq -1$.

    `f` is at the nodes. The factor $a + 1$ keeps the result finite at $a = -1$.

    $\Psi - \Psi'$ vanishes as $s$, so $(\Psi - \Psi')^a = s^a$ times a smooth
    function. The rule integrates $s^a$ times the polynomial through the nodes
    exactly, from the integrals of $s^a P_m(2s - 1)$.
    """
    order = nodes.s.shape[0]
    _, w, _, modes = (jnp.asarray(x, dtype=nodes.s.dtype) for x in _rule(order))
    m = jnp.arange(order - 1)
    moments = jnp.concat([jnp.ones(1), jnp.cumprod((a - m) / (a + m + 2))])
    weights = w * (modes @ moments)
    return jnp.tensordot(weights, (nodes.drop / nodes.s) ** a * f, axes=1)


def plain_integral(nodes: AbelNodes, f: Any) -> Any:
    r"""Return $\int_0^1 f \, ds$ with `f` at the nodes."""
    w = jnp.asarray(_rule(nodes.s.shape[0])[1], dtype=nodes.s.dtype)
    return jnp.tensordot(w, f, axes=1)


def derivative(f: Callable[[Any], Any], x: Any) -> tuple[Any, Any]:
    """Return `f(x)` and its derivative, for an `f` that acts elementwise."""
    out: tuple[Any, Any] = jax.jvp(f, (x,), (jnp.ones_like(x),))
    return out
