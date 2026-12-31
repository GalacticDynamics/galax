"""The far field of a bounded mass, as an outer multipole expansion."""

__all__ = ["FarField"]

import math
import operator
from dataclasses import KW_ONLY

from jaxtyping import Array
from typing import Any, cast, final

import equinox as eqx
import jax
from plum import convert

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .translate import Translate
from galax.potential._src.base import (
    AbstractDensity,
    AbstractPotential,
    default_constants,
)
from galax.potential._src.builtin.multipoleouter import MultipoleOuterPotential
from galax.potential._src.harmonic.project import angular_grid
from galax.potential._src.harmonic.ylm import iter_solid_harmonics
from galax.potential._src.utils import gauss_legendre_nodes, ustrip_float
from galax.potential._src.xfm import TransformedPotential

_R_MIN = 1e-6
"""The inner end of the radial quadrature, as a fraction of `r_max`."""


def _strip_position(unit: Any, x: Any, /) -> Any:
    """Strip a position, an array, a quantity or a coordinax vector, to `unit`."""
    if isinstance(x, cx.vecs.AbstractPos3D):
        x = convert(x.vconvert(cx.CartesianPos3D), u.Q)
    return ustrip_float(unit, x)


def _outer_expansion(
    d: Array,
    w: Array,
    l_max: int,
    c: Array,
    units: u.AbstractUnitSystem,
    constants: Any,
) -> TransformedPotential:
    r"""Build the outer expansion of masses `w` at offsets `d` from `c`.

    With the moments $A_{lm} = \sum_i w_i\, R_l^m(d_i)$ of the regular solid
    harmonics $R_l^m(d) = r^l Y_l^m(\hat d)$, the potential outside all the
    offsets is

    $$
    \Phi = -G \sum_{lm} \frac{4\pi \epsilon_m}{2l+1}
        \frac{\Re A_{lm} \Re Y_l^m + \Im A_{lm} \Im Y_l^m}{r^{l+1}},
    \qquad \epsilon_0 = 1,\ \epsilon_{m>0} = 2,
    $$

    which is `MultipoleOuterPotential` with `m_tot = 1` and
    $S_{lm}, T_{lm} = -4\pi\epsilon_m \{\Re, \Im\} A_{lm} / ((2l+1) r_s^l)$.
    `r_s` is the largest $|d_i|$, which keeps every $|S_{lm}|, |T_{lm}|$ below
    $2\sqrt{4\pi} \sum_i |w_i|$, so float32 does not overflow. The potential
    does not depend on `r_s`.
    """
    dtype = jnp.result_type(d, w)
    # no gradient: the potential does not depend on r_s, and the norm's
    # gradient is NaN for a mass at the centre
    r_s = jax.lax.stop_gradient(jnp.max(jnp.linalg.norm(d, axis=-1)))
    r_s = jnp.where(r_s > 0, r_s, 1.0)  # all the mass at the centre
    S = jnp.zeros((l_max + 1, l_max + 1), dtype=dtype)
    T = jnp.zeros_like(S)
    for l, m, re, im in iter_solid_harmonics(l_max, d / r_s):
        k = -4 * math.pi * (1 if m == 0 else 2) / (2 * l + 1)
        S = S.at[l, m].set(k * jnp.sum(w * re))
        T = T.at[l, m].set(k * jnp.sum(w * im))
    outer = MultipoleOuterPotential(
        m_tot=u.Q(1.0, units["mass"]),
        r_s=u.Q(r_s, units["length"]),
        l_max=l_max,
        Slm=S,
        Tlm=T,
        units=units,
        constants=constants,
    )
    return TransformedPotential(outer, Translate(u.Q(c, units["length"])))


@final
class FarField(AbstractPotential):
    r"""The far field of a mass, as an outer multipole expansion.

    The exterior multipole moments of the source's density inside the sphere of
    radius `r_max` about the centre $c$,

    $$
    A_{lm} = \int_{|x - c| < r_\max} \rho(x)\, |x - c|^l\,
        Y_l^m(\widehat{x - c})\, d^3x,
    $$

    give the potential outside that sphere,

    $$
    \Phi(x) = -G \sum_{l=0}^{l_\max} \sum_{m=-l}^{l}
        \frac{4\pi}{2l+1} \frac{A_{lm}^* Y_l^m(\widehat{x - c})}
        {|x - c|^{l+1}}.
    $$

    It is evaluated as a `galax.potential.MultipoleOuterPotential` about $c$,
    the `expansion` field. Add it to a host potential, for example
    `host + FarField(bar, ...)`.

    The moments are computed once, when the operator is built, from the
    source's density at time `t`, by Gauss-Legendre quadrature in $\ln r$ on
    $[10^{-6} r_\max, r_\max]$ and on the `(n_theta, n_phi)` grid of
    `galax.potential.harmonic.angular_grid` in angle. Build it inside a traced
    function to differentiate through the source's parameters.

    The operator keeps its arguments as fields, so it can be saved and rebuilt,
    and `dataclasses.replace` computes the moments again, but changing a field
    with `equinox.tree_at` leaves `expansion` stale.
    `equinox.tree_serialise_leaves` saves neither `l_max` nor the grid sizes, so
    load into a template built with the same ones.

    Outside `r_max` it converges to the source's potential as `l_max` grows, if
    all of the source's mass lies inside `r_max`. For an unbounded profile, such
    as NFW or Hernquist, the mass beyond `r_max` is left out, and the field is
    that of the source truncated at `r_max`. Inside `r_max` the expansion is not
    the source's potential, and it diverges at the centre. The mass inside
    $10^{-6} r_\max$ is left out: for an NFW cusp with `r_max` up to 100 times
    its scale radius, less than $2 \times 10^{-9}$ of the mass inside `r_max`.
    A point mass, such as `galax.potential.KeplerPotential`, has no density away
    from its centre, so its far field here is zero; use
    [`FarField.from_particles`][galax.potential.ops.FarField.from_particles]
    for point masses.

    The quadrature must resolve the source's density out to `r_max`. The angular
    grid limits a flattened source: a layer of half-thickness $b$ needs
    `n_theta` several times `r_max / b`, so a thin disc needs far more than the
    default. A sharp edge, such as the surface of a uniform body, needs a larger
    `n_r` as well.

    Parameters
    ----------
    source : AbstractPotential or AbstractDensity
        The mass to expand, through its density.
    l_max : int
        The highest degree kept.
    r_max : Quantity
        The radius about the centre that holds the source's mass.
    center : Array, Quantity or coordinax position, optional
        The expansion centre, a fixed position, in the source's units if bare.
        Default the origin.
    t : Quantity, optional
        The time at which the source's density is read. Default 0.
    n_r : int, optional
        The number of radial quadrature nodes. Default 128.
    n_theta, n_phi : int, optional
        The angular grid. Default `max(32, 4 l_max + 2)` each. The source's
        density inside `r_max` need not be band-limited in angle, so this is
        finer than the $l_\max + 1$ nodes in theta and $2 l_\max + 1$ in phi
        that a density band-limited at degree $l_\max$ would need.
    expansion : optional
        Ignored. The expansion is always computed from the other arguments;
        `dataclasses.replace` passes the old one, so it is accepted.

    Examples
    --------
    The far field of a Plummer sphere is its monopole. A Plummer sphere has a
    fraction $1.5 \times 10^{-6}$ of its mass beyond 1000 kpc, which the
    expansion leaves out:

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> plummer = gp.PlummerPotential(m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1, "kpc"),
    ...                               units="galactic")
    >>> far = gp.ops.FarField(plummer, l_max=2, r_max=u.Q(1000, "kpc"))
    >>> x, t = u.Q([0, 0, 2000], "kpc"), u.Q(0, "Myr")
    >>> bool(abs(far.potential(x, t) / plummer.potential(x, t) - 1) < 2e-6)
    True

    """

    source: AbstractPotential | AbstractDensity
    """The mass being expanded."""

    _: KW_ONLY

    l_max: int = eqx.field(static=True)
    """The highest degree kept."""

    r_max: u.AbstractQuantity
    """The radius about the centre that holds the source's mass."""

    center: u.AbstractQuantity
    """The expansion centre."""

    t: u.AbstractQuantity
    """The time at which the source's density was read."""

    n_r: int = eqx.field(static=True)
    """The number of radial quadrature nodes."""

    n_theta: int | None = eqx.field(static=True)
    """The number of polar nodes, or `None` for the default from `l_max`."""

    n_phi: int | None = eqx.field(static=True)
    """The number of azimuthal nodes, or `None` for the default from `l_max`."""

    expansion: TransformedPotential
    """The evaluated outer expansion, about the centre."""

    def __init__(
        self,
        source: AbstractPotential | AbstractDensity,
        *,
        l_max: int,
        r_max: Any,
        center: Any = None,
        t: Any = 0.0,
        n_r: int = 128,
        n_theta: int | None = None,
        n_phi: int | None = None,
        expansion: Any = None,  # noqa: ARG002  # `replace` passes it back
    ) -> None:
        usys = source.units
        # static fields: equinox warns on a NumPy integer
        l_max, n_r = operator.index(l_max), operator.index(n_r)
        n_theta = None if n_theta is None else operator.index(n_theta)
        n_phi = None if n_phi is None else operator.index(n_phi)
        # A square grid: the density need not be band-limited in angle.
        n_ang = max(32, 4 * l_max + 2)
        uvec, w_ang = angular_grid(n_theta or n_ang, n_phi or n_ang)
        r_max = ustrip_float(usys["length"], r_max)
        # Gauss-Legendre in ln r: it follows a cusp or a small core at any scale.
        s, w_s = gauss_legendre_nodes(n_r, (math.log(_R_MIN), 0.0))
        r = r_max * jnp.exp(s)
        d = r[:, None, None, None] * uvec  # (n_r, n_theta, n_phi, 3)
        c = jnp.zeros(3) if center is None else _strip_position(usys["length"], center)
        t = ustrip_float(usys["time"], t)
        rho = source._density(d + c, t)  # noqa: SLF001
        mass = rho * (w_s * r**3)[:, None, None] * w_ang  # dr = r d(ln r)
        self.source = source
        self.l_max = l_max
        self.r_max = u.Q(r_max, usys["length"])
        self.center = u.Q(c, usys["length"])
        self.t = u.Q(t, usys["time"])
        self.n_r, self.n_theta, self.n_phi = n_r, n_theta, n_phi
        self.expansion = _outer_expansion(
            d.reshape(-1, 3),
            mass.reshape(-1),
            l_max,
            c,
            usys,
            getattr(source, "constants", default_constants),
        )

    @classmethod
    def from_particles(
        cls,
        xyz: Any,
        m: Any,
        /,
        *,
        l_max: int,
        units: Any,
        center: Any = None,
        constants: Any = default_constants,
    ) -> TransformedPotential:
        r"""Build the far field of point masses, about a centre.

        The moments are $A_{lm} = \sum_i m_i |x_i - c|^l Y_l^m(\widehat{x_i - c})$.
        It returns the evaluated `galax.potential.MultipoleOuterPotential`,
        translated to the centre, since there is no source potential to keep.
        Outside the sphere about the centre that holds all the particles, it
        converges to their potential as `l_max` grows.

        Parameters
        ----------
        xyz : Array, Quantity or coordinax position, shape (N, 3)
            The positions, in `units` if bare.
        m : Array or Quantity, shape (N,)
            The masses, in `units` if bare.
        l_max : int
            The highest degree kept.
        units : unit system
            The unit system of the expansion.
        center : Array, Quantity or coordinax position, optional
            The expansion centre, in `units` if bare. Default the origin.
        constants : Mapping, optional
            Physical constants (default from `default_constants`).

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> xyz = u.Q([[0, 0, 1], [0, 0, -1]], "kpc")
        >>> far = gp.ops.FarField.from_particles(xyz, u.Q([1e10, 1e10], "Msun"),
        ...                                      l_max=2, units="galactic")
        >>> x, t = u.Q([0, 0, 10], "kpc"), u.Q(0, "Myr")
        >>> pair = gp.KeplerPotential(m_tot=u.Q(1e10, "Msun"), units="galactic")
        >>> exact = (pair.potential(x - xyz[0], t) + pair.potential(x - xyz[1], t))
        >>> bool(abs(far.potential(x, t) / exact - 1) < 2e-4)
        True

        """
        usys = u.unitsystem(units)
        xyz = _strip_position(usys["length"], xyz)
        c = (
            jnp.zeros_like(xyz[0])
            if center is None
            else _strip_position(usys["length"], center)
        )
        m = ustrip_float(usys["mass"], m)
        return _outer_expansion(xyz - c, m, l_max, c, usys, constants)

    @property
    def units(self) -> u.AbstractUnitSystem:
        """The source's unit system."""
        return cast("u.AbstractUnitSystem", self.source.units)

    @property
    def constants(self) -> ImmutableMap[str, u.AbstractQuantity]:
        """The expansion's constants."""
        return cast("ImmutableMap[str, u.AbstractQuantity]", self.expansion.constants)

    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        return self.expansion._potential(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001
