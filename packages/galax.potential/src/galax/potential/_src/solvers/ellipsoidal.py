"""The Newtonian potential of a stretched spherical density, by quadrature."""

__all__ = [
    "EllipsoidalQuadrature",
    "ellipsoidal_psi",
    "ellipsoidal_quadrature",
    "identity_psi",
]

import functools as ft
from dataclasses import KW_ONLY

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

from .base import (
    AbstractPotentialSolver,
    SolvedPotential,
    _G_value,
    solve,
    solved_potential,
)
from .laws import AbstractForceLaw, Newtonian
from galax.potential._src.base import AbstractDensity, default_constants
from galax.potential._src.base_multi import AbstractCompositePotential
from galax.potential._src.density import _DENSITY_CLASSES, DensityOf, density_of
from galax.potential._src.mass_model import AbstractMassModel
from galax.potential._src.ops.stretch import Stretch, ZStretch, _ratio
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import (
    broadcast_to_batch,
    chandrasekhar_integral,
    gauss_legendre,
    safe_sqrt,
)
from galax.potential._src.xfm.base import AbstractTransformedPotential
from galax.potential._src.xfm.scaled import ScaledPotential
from galax.potential._src.xfm.xop import TransformedDensity, TransformedPotential

PsiFn = Callable[[Any, Any], Any]


@final
class EllipsoidalQuadrature(AbstractPotentialSolver):
    r"""Newtonian potential of a stretched spherical density, by quadrature.

    It solves a `galax.potential.TransformedDensity` whose operator is a
    `galax.potential.ops.Stretch` or `galax.potential.ops.ZStretch` and whose
    base is spherical. The density is constant on ellipsoids with axis ratios
    $q_1 = y/x$ and $q_2 = z/x$, and Newton's homoeoid theorem gives
    Chandrasekhar's integral

    $$
    \Phi(\mathbf{x}) = -2 \pi G |q_1 q_2| \int_0^1
        \frac{\Psi(w(s))}{\sqrt{[(q_1^2 - 1) s^2 + 1][(q_2^2 - 1) s^2 + 1]}}\, ds,
    \qquad \Psi(w) = \int_w^\infty \rho_\mathrm{base}(\sqrt{w'})\, dw',
    $$

    with $w(s) = s^2 [x^2 + y^2 / (1 + (q_1^2 - 1) s^2) + z^2 / (1 + (q_2^2 - 1)
    s^2)]$. It holds for Newtonian gravity only, so the law must be
    `galax.potential.solvers.Newtonian`.

    $\Psi$ comes from `galax.potential.solvers.ellipsoidal_psi`, by the base's
    type. NFW and Gaussian densities have closed forms
    (`galax.potential.nfw.psi`, `galax.potential.gaussian.psi`).
    `galax.potential.DensityOf` a potential paired with a density class is
    solved as that class, from `galax.potential.density_of`. The other
    spherical densities of galax, and `galax.potential.DensityOf` any other
    spherical potential, use the identity $\Psi(m^2) = -(\Phi_s(m) + m
    \Phi_s'(m)) / 2 \pi G$ from a spherical potential $\Phi_s$ with that
    density, which is defined only up to a constant when the base's mass grows
    at least as fast as $r$, as for a logarithmic potential. At unit axis
    ratios the identity returns $\Phi_s$ itself, constant included. For a
    `galax.potential.ZhaoDensity` with $\beta = 2$ the potential is $-\infty$,
    as it is for `galax.potential.ZhaoPotential`. The identity needs $m
    \Phi_s(m) \to 0$ at the centre, which a point mass breaks, so
    `galax.potential.DensityOf` a `galax.potential.KeplerPotential`, alone or
    inside a composite or transformed potential, raises a `ValueError`. So does
    the density of a `galax.potential.HardCutoffNFWPotential` inside one, whose
    jump at ``r_t`` would fall inside the integral.

    Parameters
    ----------
    order : int
        Nodes on each of the 13 panels of the graded Gauss-Legendre rule. It
        needs no cutoff, though an exponential tail far out needs a higher
        order, and a jump in the density needs a cutoff there.
        Static. Default 16, 208 nodes in all, as
        `galax.potential.TriaxialNFWPotential` uses.
    cutoff_order : int
        Order of the plain Gauss-Legendre rule used instead when $\Psi$ comes
        with a cutoff radius beyond which the density is negligible: the
        Gaussian's, at 10 scale radii, and the hard-cutoff NFW's, at ``r_t``,
        where its density jumps to zero. Static. Default 50, as
        `galax.potential.TriaxialGaussianPotential` uses.
    law : `galax.potential.solvers.AbstractForceLaw`, keyword-only
        Default `galax.potential.solvers.Newtonian`, the only law it supports.

    Notes
    -----
    The graded rule is that of `galax.potential.TriaxialNFWPotential`, and for
    an NFW base so is its accuracy: that docstring gives the error and time for
    each order. With a cutoff the rule is that of
    `galax.potential.TriaxialGaussianPotential`, except that the integral stops
    exactly where the ellipsoidal radius reaches the cutoff, rather than at the
    class's upper bound for that point, so that the hard-cutoff NFW's jump is
    an end of the integral. The gradient and Hessian are automatic
    differentiation of the quadrature, which with a cutoff includes how its end
    moves with the position. With the graded rule they are computed as sums
    over the nodes of the derivatives of the integrand. At exactly the origin
    the Hessian is NaN for every base but the Gaussian, and the gradient is
    zero or, for some bases such as NFW, NaN. For `galax.potential.ZhaoDensity`
    the potential there is NaN too, as it is for
    `galax.potential.ZhaoPotential`.

    In float32 the gradient and Hessian can be NaN close to the centre where
    those in float64 are finite. We have seen this for
    `galax.potential.DensityOf` a potential with no density class of its own,
    such as a composite or a `galax.potential.ZhaoPotential`, through the
    identity, for `galax.potential.ZhaoDensity`, and for
    `galax.potential.JaffeDensity`, whose $\Psi$ diverges at the centre. We
    have not seen it for the NFW, Hernquist and Plummer densities, or for
    `galax.potential.DensityOf` their potentials, which are solved as those
    densities.

    For the identity, the bounds that the tests check at unit axis ratios,
    from 0.01 to 100 scale radii, are 1e-12 in the potential and gradient for
    most of the density classes, and 2e-12 for
    `galax.potential.PlummerDensity`, set by rounding in
    $\Phi_s + m \Phi_s'$, which cancels far out.
    `galax.potential.PowerLawCutoffDensity` has 1e-9, set by the graded rule's
    quadrature error on its exponential tail, which falls as ``order`` grows.
    `galax.potential.JaffeDensity`, whose $\Psi$ diverges logarithmically at
    the centre, has a constant offset of up to 2e-6 of the potential, which
    leaves the gradient within 1e-12.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.NFWDensity(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"),
    ...                     units="galactic")
    >>> src = gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.6))
    >>> pot = gp.solve(src, gp.solvers.EllipsoidalQuadrature())

    It is `galax.potential.TriaxialNFWPotential`:

    >>> tri = gp.TriaxialNFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"),
    ...                               q1=0.8, q2=0.6, units="galactic")
    >>> x, t = u.Q([8.0, 3.0, 2.0], "kpc"), u.Q(0, "Gyr")
    >>> bool(abs(u.ustrip("", pot.potential(x, t) / tri.potential(x, t) - 1)) < 1e-14)
    True

    """

    order: int = eqx.field(default=16, static=True)
    """Nodes on each panel of the graded rule."""

    cutoff_order: int = eqx.field(default=50, static=True)
    """Order of the plain rule up to a cutoff radius."""

    _: KW_ONLY
    law: AbstractForceLaw = Newtonian()
    """The force law. Only `Newtonian` is supported."""


def ellipsoidal_quadrature(
    psi: PsiFn,
    p: Any,
    xyz: Any,
    q1: Any,
    q2: Any,
    G: Any,
    /,
    *,
    order: int = 16,
    support: Any = None,
) -> Any:
    r"""Chandrasekhar's integral for the potential of a stretched spherical density.

    $$
    \Phi(\mathbf{x}) = -2 \pi G |q_1 q_2| \int_0^1
        \frac{\Psi(w(s))}{\sqrt{[(q_1^2 - 1) s^2 + 1][(q_2^2 - 1) s^2 + 1]}}\, ds,
    $$

    with $w(s)$ the squared radius on the integration path. See
    `galax.potential.solvers.EllipsoidalQuadrature` for $w(s)$ and the rules.

    Parameters
    ----------
    psi : Callable[[Any, Array], Array]
        $\Psi(w) = \int_w^\infty \rho\, dw'$ as ``psi(p, w)``, elementwise in
        the squared radius ``w``. It reads its parameters from ``p`` only, so
        that they are differentiated.
    p : Any
        The parameters of ``psi``, a pytree.
    xyz : Array[float, (*batch, 3)]
        The position(s), bare, in the length unit of ``p``.
    q1, q2 : Array[float, (*batch,)]
        The axis ratios $y/x$ and $z/x$, broadcast against the position's
        batch. A negative ratio mirrors the density, so only $|q_1|$ and
        $|q_2|$ enter.
    G : Array[float, ()]
        The gravitational constant in the unit system of ``p``.
    order : int, keyword-only
        Nodes per panel of the graded rule, or the order of the plain rule when
        ``support`` is given. Static.
    support : Array[float, (*batch,)] | None, keyword-only
        A radius beyond which the density is negligible. If given, the integral
        stops where the ellipsoidal radius reaches it, with a plain rule.

    Returns
    -------
    Array[float, (*batch,)]
        The potential.

    Examples
    --------
    The potential of a Plummer sphere with $G = M = b = 1$, for which
    $\Psi(w) = 3 / (4 \pi) \cdot 2 / (3 (1 + w)^{3/2})$:

    >>> import jax.numpy as jnp
    >>> import galax.potential as gp

    >>> psi = lambda p, w: 1 / (2 * jnp.pi * (1 + w) ** 1.5)
    >>> xyz = jnp.asarray([2.0, 0.0, 0.0])
    >>> phi = gp.solvers.ellipsoidal_quadrature(psi, {}, xyz, 1.0, 1.0, 1.0)
    >>> bool(jnp.isclose(phi, -1 / jnp.sqrt(5.0), rtol=1e-14))
    True

    """
    q1, q2 = jnp.abs(q1), jnp.abs(q2)
    if support is None:
        integral = chandrasekhar_integral(psi, p, xyz, q1, q2, order)
    else:
        integral = _cut_integral(psi, p, xyz, q1, q2, order, support)
    return -2 * jnp.pi * G * q1 * q2 * integral


def _cut_integral(
    psi: PsiFn, p: Any, xyz: Any, q1: Any, q2: Any, order: int, support: Any, /
) -> Any:
    r"""Chandrasekhar's integral up to where the ellipsoidal radius is ``support``.

    The end $s_*$ solves $w(s_*) = \mathrm{support}^2$, or is 1 for a position
    inside that ellipsoid, so a density that jumps to zero there, like the
    hard-cutoff NFW, leaves no kink in the integrand. $w$ grows with $s$:
    bisection on $t = s^2$ finds the root, and one Newton step from it carries
    the derivative of $s_*$ in the position, which the Hessian needs.
    """
    xyz = broadcast_to_batch(psi, p, xyz, q1, q2, support)
    x2, y2, z2 = xyz[..., 0] ** 2, xyz[..., 1] ** 2, xyz[..., 2] ** 2
    a1, a2 = q1**2 - 1, q2**2 - 1

    def excess(t: Any) -> Any:
        return t * (x2 + y2 / (1 + a1 * t) + z2 / (1 + a2 * t)) - support**2

    inside = excess(jnp.ones_like(x2)) <= 0
    # w(t) lies between t r^2 / max(1, q)^2 and t r^2 / min(1, q)^2.
    r2 = jnp.where(inside, 1.0, x2 + y2 + z2)
    lo = support**2 * jnp.minimum(1.0, jnp.minimum(q1, q2)) ** 2 / r2
    hi = jnp.minimum(1.0, support**2 * jnp.maximum(1.0, jnp.maximum(q1, q2)) ** 2 / r2)

    def bisect(_: int, bracket: tuple[Any, Any]) -> tuple[Any, Any]:
        lo, hi = bracket
        mid = (lo + hi) / 2
        above = excess(mid) > 0
        return jnp.where(above, lo, mid), jnp.where(above, mid, hi)

    lo, hi = jax.lax.stop_gradient(jax.lax.fori_loop(0, 40, bisect, (lo, hi)))
    t0 = jnp.where(inside, 1.0, (lo + hi) / 2)
    value, slope = jax.jvp(excess, (t0,), (jnp.ones_like(t0),))
    s_end = jnp.sqrt(jnp.where(inside, 1.0, t0 - value / jnp.where(inside, 1.0, slope)))

    batch = (1,) * (xyz.ndim - 1)

    def integrand(v: Any) -> Any:
        s = v.reshape(v.shape + batch) * s_end
        f1, f2 = 1 + a1 * s**2, 1 + a2 * s**2
        w = s**2 * (x2 + y2 / f1 + z2 / f2)
        return s_end * psi(p, w) / jnp.sqrt(f1 * f2)

    return gauss_legendre(integrand, order, dtype=jnp.result_type(xyz.dtype, float))


def identity_psi(potential: PsiFn, /) -> PsiFn:
    r"""$\Psi$ from a spherical potential, by the identity.

    $$ \Psi(m^2) = -\frac{\Phi_s(m) + m \Phi_s'(m)}{2 \pi G}, $$

    with ``potential(p, r)`` elementwise in ``r`` and $G$ = ``p["G"]``. At
    unit axis ratios `galax.potential.solvers.ellipsoidal_quadrature` of this
    $\Psi$ returns $\Phi_s$, constant included, when it is given the same $G$
    and $m \Phi_s(m) \to 0$ at the centre.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.potential as gp

    >>> psi = gp.solvers.identity_psi(gp.plummer.potential)
    >>> p = {"m_tot": 1.0, "r_s": 1.0, "G": 1.0}
    >>> w = jnp.asarray(3.0)
    >>> bool(jnp.isclose(psi(p, w), 1 / (2 * jnp.pi * 4.0**1.5), rtol=1e-14))
    True

    """

    def psi(p: Any, w: Any) -> Any:
        m = safe_sqrt(w)
        phi, m_dphi = jax.jvp(ft.partial(potential, p), (m,), (m,))
        return -(phi + m_dphi) / (2 * jnp.pi * p["G"])

    return psi


# ---------------------------------------------------------------------------
# Psi by the type of the base. Route (a), a closed form, is registered per
# density class; route (b), the identity, is the table that `register.py` fills
# and the rule for `DensityOf`.

# The module ``potential`` function of each density class that uses the identity.
_IDENTITY_POTENTIALS: dict[type, PsiFn] = {}


@dispatch
def _support(model: AbstractMassModel, t: Any, /, *, alone: bool = True) -> Any:  # noqa: ARG001
    """Return the radius beyond which the density is negligible, or `None`.

    It raises where the identity cannot be used. ``alone`` is false for a part
    of a composite or the base of a transformed potential. `register.py` adds
    the rules for single classes.
    """
    return None


@dispatch
def _support(
    pot: AbstractCompositePotential,
    t: Any,
    /,
    *,
    alone: bool = True,  # noqa: ARG001
) -> None:
    """Check each part, and return `None`."""
    for part in pot.values():
        _support(part, t, alone=False)


@dispatch
def _support(
    pot: AbstractTransformedPotential,
    t: Any,
    /,
    *,
    alone: bool = True,  # noqa: ARG001
) -> None:
    """Check the base potential, and return `None`."""
    _support(pot.base_potential, t, alone=False)


@dispatch
def ellipsoidal_psi(base: AbstractDensity, t: Any, /) -> tuple[PsiFn, Any, Any]:
    r"""Return ``(psi, p, support)`` for a spherical base density at time ``t``.

    ``support`` is a radius beyond which the density is negligible, or `None`.
    Densities with a closed-form $\Psi$ register their own rule. Each of the
    other spherical density classes of galax uses `identity_psi` of its
    module's ``potential`` with $G = 1$, since $G$ cancels.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.GaussianDensity(m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1, "kpc"),
    ...                          units="galactic")
    >>> psi, p, support = gp.solvers.ellipsoidal_psi(rho, 0.0)
    >>> psi is gp.gaussian.psi, float(support)
    (True, 10.0)

    """
    try:
        potential = _IDENTITY_POTENTIALS[type(base)]
    except KeyError:
        msg = f"No Psi for {type(base).__name__}; register an `ellipsoidal_psi` rule."
        raise NotImplementedError(msg) from None
    return identity_psi(potential), {**base.params(t), "G": 1.0}, _support(base, t)


@dispatch
def ellipsoidal_psi(base: DensityOf, t: Any, /) -> tuple[PsiFn, Any, Any]:
    r"""Return $\Psi$ for the density of a spherical potential.

    A potential with a density class of its own uses that class's rule, through
    `galax.potential.density_of`, so that NFW and the Gaussian get their closed
    forms. Any other uses the identity. Each part of a composite potential has
    the density of its own potential over its own $G$, so $\Psi$ is the
    identity of $\sum_i \Phi_i / G_i$, with $G = 1$. The potential's arrays
    are passed as the parameters, so that they are differentiated, and it is
    rebuilt from them inside $\Psi$. The support is the one registered for the
    potential's class, or `None`.
    """
    pot = base.potential
    if type(pot) in _DENSITY_CLASSES:
        return ellipsoidal_psi(density_of(pot), t)
    support = _support(pot, t)
    t = u.ustrip(AllowValue, pot.units["time"], t)
    leaves, treedef = jax.tree.flatten(eqx.filter(pot, eqx.is_array))
    static = eqx.filter(pot, eqx.is_array, inverse=True)

    def phi(pp: Any, r: Any) -> Any:
        pot = eqx.combine(jax.tree.unflatten(treedef, pp["leaves"]), static)
        zero = jnp.zeros_like(r)
        return _over_G(pot, jnp.stack([r, zero, zero], axis=-1), pp["t"])

    return identity_psi(phi), {"leaves": leaves, "t": t, "G": 1.0}, support


def _over_G(pot: Any, xyz: Any, t: Any, /) -> Any:
    """Return the potential over $G$, with each part of a composite over its own.

    It divides by the $G$ that the potential's density uses, so it goes through
    the wrappers whose density is their base's own. The potential is spherical.
    """
    if isinstance(pot, AbstractCompositePotential):
        return sum(_over_G(p, xyz, t) for p in pot.values())
    if isinstance(pot, ScaledPotential):
        return pot.params(t)["scale"] * _over_G(pot.base_potential, xyz, t)
    if isinstance(pot, TransformedPotential) and pot._rotation(t) is not None:  # noqa: SLF001
        return _over_G(pot.base_potential, xyz, t)  # a turned sphere is the same
    return pot._potential(xyz, t) / _G_value(pot.units, pot.constants["G"])  # noqa: SLF001


# ---------------------------------------------------------------------------


def _axis_ratios(xop: Stretch | ZStretch, t: Any, /) -> tuple[Any, Any]:
    if isinstance(xop, Stretch):
        return _ratio(xop.y_over_x, t), _ratio(xop.z_over_x, t)
    return 1.0, _ratio(xop.q_z, t)


@dispatch
def solve(
    source: TransformedDensity,
    solver: EllipsoidalQuadrature,
    /,
    *,
    constants: Any = default_constants,
) -> SolvedPotential:
    """Solve a stretched spherical density by `EllipsoidalQuadrature`.

    Raises a `TypeError` for an operator that is not a stretch, a `ValueError`
    for a base that is not spherical or is the density of a potential with a
    `galax.potential.KeplerPotential` in it, or with a
    `galax.potential.HardCutoffNFWPotential` that is not on its own, and a
    `NotImplementedError` for a law other than `Newtonian` or a base with no
    `galax.potential.solvers.ellipsoidal_psi` rule.
    """
    if not isinstance(solver.law, Newtonian):
        msg = f"EllipsoidalQuadrature solves Newtonian gravity only, not {solver.law}."
        raise NotImplementedError(msg)
    if not isinstance(source.xop, Stretch | ZStretch):
        msg = (
            "EllipsoidalQuadrature needs a Stretch or ZStretch operator, not "
            f"{type(source.xop).__name__}."
        )
        raise TypeError(msg)
    if source.base_density.spatial_symmetry is not SpatialSymmetry.SPHERICAL:
        msg = (
            "EllipsoidalQuadrature needs a spherical base, not one with symmetry "
            f"{source.base_density.spatial_symmetry.value!r}."
        )
        raise ValueError(msg)
    ellipsoidal_psi(source.base_density, 0.0)  # raises for a base it cannot solve
    return SolvedPotential(source, solver, constants=constants)


@dispatch
def solved_potential(
    solver: EllipsoidalQuadrature, source: TransformedDensity, xyz: Any, t: Any, G: Any
) -> Any:
    """Run `ellipsoidal_quadrature` for the stretched base."""
    q1, q2 = _axis_ratios(source.xop, t)
    psi, p, support = ellipsoidal_psi(source.base_density, t)
    order = solver.order if support is None else solver.cutoff_order
    return ellipsoidal_quadrature(psi, p, xyz, q1, q2, G, order=order, support=support)
