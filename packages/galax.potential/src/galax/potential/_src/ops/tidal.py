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
from galax.potential._src.builtin.multipole_profile.interp import (
    time_interpolated_parameter,
)
from galax.potential._src.builtin.multipoleinner import MultipoleInnerPotential
from galax.potential._src.harmonic.project import angular_grid
from galax.potential._src.harmonic.ylm import iter_Ylm
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.xfm import TranslatedPotential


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


def inner_coefficients(
    f: Callable[[Array], Array], c: Array, l_max: int, l_min: int, G: Array, /
) -> tuple[Array, Array]:
    r"""Return the inner multipole coefficients of ``f`` about ``c``.

    They are for ``m_tot = r_s = 1``:

    .. math::

        S_{lm}, T_{lm} = \frac{\epsilon_m}{l!\,G}
            \int D^l_{\hat u} f(c)\, \{\Re, \Im\} Y_l^m(\hat u)\, d\Omega,
        \qquad \epsilon_0 = 1,\ \epsilon_{m>0} = 2,

    zero for ``l < l_min``. :math:`D^l_{\hat u} f(c)` is a degree-:math:`l`
    polynomial in :math:`\hat u`, so the ``(l_max + 1, 2 l_max + 1)`` grid is
    exact.
    """
    uvec, w = angular_grid(l_max + 1, 2 * l_max + 1)
    uvec, w = uvec.reshape(-1, 3), w.reshape(-1)
    derivs = taylor_terms(f, c, uvec, l_max)
    S = jnp.zeros((l_max + 1, l_max + 1), dtype=derivs[0].dtype)
    T = jnp.zeros_like(S)
    for l, m, cY, sY in iter_Ylm(l_max, uvec):
        if l < l_min:
            continue
        k = (1.0 if m == 0 else 2.0) / (math.factorial(l) * G)
        S = S.at[l, m].set(k * jnp.sum(w * derivs[l] * cY))
        T = T.at[l, m].set(k * jnp.sum(w * derivs[l] * sY))
    return S, T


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
    the source sets: a point mass, a cusp such as the NFW centre, or a
    complex one for a cored profile. A Plummer sphere of scale radius
    :math:`b` has one at imaginary distance :math:`b` from its centre, so
    about a point at distance :math:`R` from that centre the radius of
    convergence is :math:`\sqrt{R^2 + b^2}`.

    Sources whose kernel is written in :math:`r^2` (Plummer, isochrone,
    logarithmic, Gaussian, Stone--Ostriker) give exact terms at and near their
    origin. For a kernel in :math:`r = |x|` (Hernquist, NFW, Burkert, Jaffe,
    Kepler, ...) a centre exactly at the source's origin gives a wrong
    degree-2 term with no warning (NaN for Jaffe and Kepler, which diverge
    there), and NaN from degree 3. Most of these have a cusp, a kink or a
    point mass there, which is a real singularity, so about a centre
    :math:`c` near it the series converges only within :math:`|c|`.
    ``to_multipole`` inherits both.

    ``l_min`` sets the lowest degree kept, and has no default because the
    right value depends on the frame:

    - ``l_min=2`` in a frame that falls freely with the centre, where the
      uniform force :math:`\nabla\Phi_\mathrm{source}(c)` cancels the frame's
      acceleration;
    - ``l_min=1`` in the source's (inertial) frame, where bodies near
      :math:`c` need that uniform force to move with the centre;
    - ``l_min=0`` also keeps the constant, so the expansion tends to the
      source as ``l_max`` grows.

    For a fixed centre, the centre's own frame, where positions are
    :math:`d`, is ``TranslatedPotential(TidalExpansion(...), translation=-center)``.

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

    def to_multipole(self, t: gt.BBtQorVSz0, /) -> TranslatedPotential:
        r"""Project onto the inner multipole coefficients, at a time or tabulated.

        Returns ``TranslatedPotential(MultipoleInnerPotential(...),
        translation=center)``, with ``m_tot`` and ``r_s`` equal to 1 in the unit
        system. For a scalar ``t`` the coefficients are constants at :math:`c(t)`,
        while the translation still follows the centre at other times.
        For a 1D array of times they are computed at each time and interpolated
        between them with a cubic. Outside the table the coefficients are held
        at its end values, while the translation still follows :math:`c(t)`, so
        ``t`` must stay inside the range where ``center`` is defined.

        It is exact only where the source has no mass near the centre. Where it
        has, each degree keeps only its harmonic part: at :math:`l = 2` the
        traceless tidal tensor, `galax.potential.tidal_tensor`, without the
        :math:`4\pi G\rho(c)` trace. For an NFW halo with the centre at
        :math:`r_s` that leaves the radial tidal term off by about 60%. Add
        that mass back as its own potential, or use the operator itself, which
        keeps it.
        """
        tu = self.units["time"]
        t = u.ustrip(AllowValue, tu, t)

        def coeffs(ti: Array) -> tuple[Array, Array]:
            p = self.params(ti)
            return inner_coefficients(
                lambda y: self.source._potential(y, ti),  # noqa: SLF001
                p["center"],
                self.l_max,
                self.l_min,
                p["G"],
            )

        Slm: Array | AbstractParameter
        Tlm: Array | AbstractParameter
        if jnp.ndim(t) == 0:
            Slm, Tlm = coeffs(t)
        else:
            S, T = jax.vmap(coeffs)(t)
            ts = u.Q(t, tu)
            Slm = time_interpolated_parameter(ts, u.Q(S, ""))
            Tlm = time_interpolated_parameter(ts, u.Q(T, ""))
        inner = MultipoleInnerPotential(
            m_tot=u.Q(1.0, self.units["mass"]),
            r_s=u.Q(1.0, self.units["length"]),
            l_max=self.l_max,
            Slm=Slm,
            Tlm=Tlm,
            units=self.units,
            constants=self.constants,
        )
        return TranslatedPotential(inner, translation=self.center)
