"""Softening kernels for N-body forces.

The pair contribution to target i's acceleration is
``G * m_j * force_factor(r2, h_ij) * (x_j - x_i)`` and to its potential
``G * m_j * potential(r2, h_ij)``.
"""

__all__ = [
    "AbstractSofteningKernel",
    "NewtonianKernel",
    "PlummerKernel",
    "PlummerP1Kernel",
    "PlummerP2Kernel",
    "SplineKernel",
    "max_softening",
    "plummer_force_factor",
    "plummer_potential",
]

import abc

from jaxtyping import Array

import equinox as eqx
import jax
import jax.numpy as jnp

# ``rsqrt`` with an analytic derivative that reuses the value. JAX's own JVP,
# ``-0.5 rsqrt(x) / x``, divides; f64 division is slow on GPUs (~12% of the
# f64 Plummer gradient).


@jax.custom_jvp
def _rsqrt(x: Array) -> Array:
    """``x^(-1/2)``, with derivative ``-s^3 / 2`` for ``s = x^(-1/2)``."""
    return jax.lax.rsqrt(x)


@_rsqrt.defjvp
def _rsqrt_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    (x,), (t,) = primals, tangents
    s = _rsqrt(x)
    return s, -0.5 * (s * s * s) * t


def plummer_force_factor(r2: Array, h: Array) -> Array:
    """Return the Plummer factor ``(r2 + h^2)^(-3/2)`` that multiplies ``dx``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from galax.nbody._src.kernels import plummer_force_factor
    >>> float(plummer_force_factor(jnp.array(3.0), jnp.array(1.0)))
    0.125

    """
    return _rsqrt(r2 + h**2) ** 3


def plummer_potential(r2: Array, h: Array) -> Array:
    """Return the Plummer potential ``-(r2 + h^2)^(-1/2)`` per unit ``G m``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from galax.nbody._src.kernels import plummer_potential
    >>> float(plummer_potential(jnp.array(3.0), jnp.array(1.0)))
    -0.5

    """
    return -_rsqrt(r2 + h**2)


def max_softening(h_i: Array, h_j: Array) -> Array:
    """Return the larger of two softening lengths.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from galax.nbody._src.kernels import max_softening
    >>> float(max_softening(jnp.array(0.1), jnp.array(0.3)))
    0.3

    """
    return jnp.maximum(h_i, h_j)


class AbstractSofteningKernel(eqx.Module):
    """Base class for softening kernels."""

    @abc.abstractmethod
    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return the factor that multiplies ``x_j - x_i``."""

    @abc.abstractmethod
    def potential(self, r2: Array, h: Array) -> Array:
        """Return the potential per unit ``G m``."""

    def combine(self, h_i: Array, h_j: Array) -> Array:
        """Return the pair softening length, by default the larger one."""
        return max_softening(h_i, h_j)


class PlummerKernel(AbstractSofteningKernel):
    """Plummer softening kernel."""

    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return the Plummer force factor."""
        return plummer_force_factor(r2, h)

    def potential(self, r2: Array, h: Array) -> Array:
        """Return the Plummer potential."""
        return plummer_potential(r2, h)


class NewtonianKernel(AbstractSofteningKernel):
    """Unsoftened gravity; ``h`` is ignored."""

    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return ``r^-3``."""
        del h
        return _rsqrt(r2) ** 3

    def potential(self, r2: Array, h: Array) -> Array:
        """Return ``-1/r``."""
        del h
        return -_rsqrt(r2)


class PlummerP1Kernel(AbstractSofteningKernel):
    """Plummer kernel with an ``h^2`` correction.

    With ``D = r^2 + h^2``, the potential per unit ``G m`` is
    ``-D^(-1/2) - h^2 D^(-3/2) / 2``, the potential of the density
    ``15 h^4 / (8 pi) D^(-7/2)``. At large ``r`` the force differs from
    Newtonian by a relative ``O(h^4 / r^4)``, against Plummer's ``O(h^2 / r^2)``.
    """

    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return ``D^-3/2 + 3/2 h^2 D^-5/2``."""
        h2 = h * h
        s = _rsqrt(r2 + h2)
        return s**3 * (1.0 + 1.5 * h2 * s * s)

    def potential(self, r2: Array, h: Array) -> Array:
        """Return ``-D^-1/2 - 1/2 h^2 D^-3/2``."""
        h2 = h * h
        s = _rsqrt(r2 + h2)
        return -s * (1.0 + 0.5 * h2 * s * s)


class PlummerP2Kernel(AbstractSofteningKernel):
    """Plummer kernel with ``h^2`` and ``h^4`` corrections.

    With ``D = r^2 + h^2``, the potential per unit ``G m`` is
    ``-D^(-1/2) - h^2 D^(-3/2) / 2 - 3 h^4 D^(-5/2) / 8``, the potential of
    the density ``105 h^6 / (32 pi) D^(-9/2)``. At large ``r`` the force
    differs from Newtonian by a relative ``O(h^6 / r^6)``.
    """

    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return ``D^-3/2 + 3/2 h^2 D^-5/2 + 15/8 h^4 D^-7/2``."""
        h2 = h * h
        s = _rsqrt(r2 + h2)
        s2, s3 = s * s, s**3
        return s3 * (1.0 + h2 * s2 * (1.5 + 1.875 * h2 * s2))

    def potential(self, r2: Array, h: Array) -> Array:
        """Return ``-D^-1/2 - 1/2 h^2 D^-3/2 - 3/8 h^4 D^-5/2``."""
        h2 = h * h
        s = _rsqrt(r2 + h2)
        s2 = s * s
        return -s * (1.0 + h2 * s2 * (0.5 + 0.375 * h2 * s2))


def _spline_q(r2: Array, h: Array) -> tuple[Array, Array, Array, Array, Array]:
    """Return ``(r_out, q, q^2, 1/h, inside)`` for ``q = r / h``.

    ``r_out`` is ``r`` outside the support and 1 inside, for the Newtonian
    branch.

    The square root is masked at ``r = 0``. ``q^2`` comes straight from ``r2``,
    so the inner branch's even powers keep exact derivatives there. Outside
    the support ``q = 0``, so the unused polynomials can't overflow.
    """
    one, zero = jnp.ones_like(r2), jnp.zeros_like(r2)
    pos = r2 > 0
    r = jnp.where(pos, jnp.sqrt(jnp.where(pos, r2, one)), zero)
    inside = r < h
    hinv = 1.0 / jnp.where(inside, h, jnp.ones_like(h))
    q = jnp.where(inside, r * hinv, zero)
    q2 = jnp.where(inside, r2 * hinv * hinv, zero)
    return jnp.where(inside, one, r), q, q2, hinv, inside


class SplineKernel(AbstractSofteningKernel):
    """Monaghan cubic-spline kernel (as in Gadget); ``h`` is the support radius.

    Newtonian for ``r >= h``. Plummer-equivalent softening is about ``h / 2.8``.
    """

    def force_factor(self, r2: Array, h: Array) -> Array:
        """Return the spline force factor."""
        rs, q, q2, hinv, inside = _spline_q(r2, h)
        qo = jnp.where(q > 0.5, q, jnp.ones_like(q))  # outer branch only
        inner = 32.0 / 3 + q2 * (32.0 * q - 38.4)
        outer = 64.0 / 3 + q * (-48.0 + q * (38.4 - 32.0 / 3 * q)) - 1 / 15 / qo**3
        soft = hinv**3 * jnp.where(q <= 0.5, inner, outer)
        return jnp.where(inside, soft, 1.0 / rs**3)

    def potential(self, r2: Array, h: Array) -> Array:
        """Return the spline potential."""
        rs, q, q2, hinv, inside = _spline_q(r2, h)
        qo = jnp.where(q > 0.5, q, jnp.ones_like(q))  # outer branch only
        inner = -2.8 + q2 * (16.0 / 3 + q2 * (6.4 * q - 9.6))
        outer = (
            -3.2
            + 1 / 15 / qo
            + q * q * (32.0 / 3 + q * (-16.0 + q * (9.6 - 32.0 / 15 * q)))
        )
        soft = hinv * jnp.where(q <= 0.5, inner, outer)
        return jnp.where(inside, soft, -1.0 / rs)
