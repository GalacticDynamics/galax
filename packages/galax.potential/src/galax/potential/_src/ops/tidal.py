"""The Taylor expansion of a potential about a centre."""

__all__ = ["TidalExpansion"]

import functools as ft
import math
from dataclasses import KW_ONLY

from collections.abc import Callable
from jaxtyping import Array
from typing import cast, final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import AbstractPotential
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField


def taylor_terms(
    f: Callable[[Array], Array], c: Array, d: Array, l_max: int, /
) -> list[Array]:
    r"""Give :math:`[D^0_d f(c), \dots, D^{l_\max}_d f(c)]`.

    :math:`D^k_d` is the :math:`k`-th directional derivative along ``d``. One
    chain of ``l_max`` nested `jax.jvp` gives every degree on the way, at a
    cost of about :math:`2^{l_\max}` evaluations of ``f``. ``c`` is broadcast
    to ``d``'s shape, so a batch of ``d`` is one call when ``f`` broadcasts
    over leading axes.
    """
    d = d.astype(jnp.result_type(d, 0.0))  # a float tangent, float32 kept
    c = jnp.broadcast_to(c, d.shape).astype(d.dtype)

    def chain(k: int) -> Callable[[Array], list[Array]]:
        if k == 0:
            return lambda y: [f(y)]
        prev = chain(k - 1)

        def h(y: Array) -> list[Array]:
            primals, tangents = jax.jvp(prev, (y,), (d,))
            return [primals[0], *tangents]

        return h

    return chain(l_max)(c)


@final
class TidalExpansion(AbstractPotential):
    r"""The Taylor expansion of a potential about a centre.

    .. math::

        \Phi(x, t) = \sum_{k=l_\min}^{l_\max} \frac{1}{k!}
            D^k_d \Phi_\mathrm{source}(c(t), t), \qquad d = x - c(t),

    where :math:`D^k_d` is the :math:`k`-th directional derivative along
    :math:`d`. It is evaluated in the source's frame, at :math:`x`. Add it to
    a host potential, for example ``host + TidalExpansion(perturber, ...)``.

    This is the exact Taylor polynomial whether or not the source has mass
    near :math:`c`: at degree 2 its Hessian is the source's full Hessian at
    :math:`c`, trace included. Where the source has no mass near :math:`c`
    the polynomial is harmonic and equals the source's interior multipole
    expansion term by term. It converges to the source only inside the
    Taylor series' radius of convergence, which the nearest singularity of
    the source sets (a point mass, or a cusp such as the NFW centre).

    ``l_min`` sets the lowest degree kept, and has no default because the
    right value depends on the frame:

    - ``l_min=2`` in a frame that falls freely with the centre, where the
      uniform force :math:`\nabla\Phi_\mathrm{source}(c)` cancels the frame's
      acceleration;
    - ``l_min=1`` in the source's (inertial) frame, where bodies near
      :math:`c` need that uniform force to move with the centre;
    - ``l_min=0`` also keeps the constant, so the expansion tends to the
      source as ``l_max`` grows.

    For the centre's own frame, where positions are :math:`d`, wrap it:
    ``TranslatedPotential(TidalExpansion(...), translation=-center)``.

    It is computed lazily on every call, at about :math:`2^{l_\max}`
    evaluations of the source per position.

    Parameters
    ----------
    source : AbstractPotential
        The potential to expand.
    center : Quantity or AbstractParameter
        The expansion centre: a fixed position, or a length parameter of
        time such as a `galax.potential.params.TimeDependentTranslationParameter`.
    l_max, l_min : int
        The highest and lowest degrees kept, ``0 <= l_min <= l_max``.

    Examples
    --------
    The tide of a point mass 50 kpc away, about the origin:

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> mass = gp.TranslatedPotential(
    ...     gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic"),
    ...     translation=u.Q([0, 0, 50], "kpc"))
    >>> tide = gp.ops.TidalExpansion(mass, center=u.Q([0, 0, 0], "kpc"),
    ...                              l_max=2, l_min=2)

    At 1 kpc along the axis this is :math:`-G M r^2 / D^3`:

    >>> tide.potential(u.Q([0, 0, 1], "kpc"), u.Q(0, "Myr")).round(10)
    Q(-3.5988e-06, 'kpc2 / Myr2')

    """

    source: AbstractPotential
    """The potential being expanded."""

    center: AbstractParameter = ParameterField(dimensions="length")  # type: ignore[assignment]
    """The expansion centre."""

    _: KW_ONLY

    l_max: int = eqx.field(static=True)
    """The highest degree kept."""

    l_min: int = eqx.field(static=True)
    """The lowest degree kept."""

    def __check_init__(self) -> None:
        if not 0 <= self.l_min <= self.l_max:
            msg = (
                f"need 0 <= l_min <= l_max, got l_min={self.l_min}, l_max={self.l_max}"
            )
            raise ValueError(msg)

    @property
    def units(self) -> u.AbstractUnitSystem:
        """The source's unit system."""
        return cast("u.AbstractUnitSystem", self.source.units)

    @property
    def constants(self) -> ImmutableMap[str, u.AbstractQuantity]:
        """The source's constants."""
        return cast("ImmutableMap[str, u.AbstractQuantity]", self.source.constants)

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)
        t = u.ustrip(AllowValue, self.units["time"], t)
        c = self.center(t, ustrip=self.units["length"])
        terms = taylor_terms(
            lambda y: self.source._potential(y, t),  # noqa: SLF001
            c,
            xyz - c,
            self.l_max,
        )
        return sum(  # type: ignore[return-value]
            terms[k] / math.factorial(k) for k in range(self.l_min, self.l_max + 1)
        )
