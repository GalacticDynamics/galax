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

from .base import AbstractPotentialSolver, SolvedPotential, solve, solved_potential
from .laws import AbstractForceLaw, Newtonian
from galax.potential._src.base import AbstractDensity, default_constants
from galax.potential._src.density import DensityOf
from galax.potential._src.ops.stretch import Stretch, ZStretch
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import chandrasekhar_integral
from galax.potential._src.xfm.xop import TransformedDensity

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
    \Phi(\mathbf{x}) = -2 \pi G q_1 q_2 \int_0^1
        \frac{\Psi(w(s))}{\sqrt{[(q_1^2 - 1) s^2 + 1][(q_2^2 - 1) s^2 + 1]}}\, ds,
    \qquad \Psi(w) = \int_w^\infty \rho_\mathrm{base}(\sqrt{w'})\, dw',
    $$

    with $w(s) = s^2 [x^2 + y^2 / (1 + (q_1^2 - 1) s^2) + z^2 / (1 + (q_2^2 - 1)
    s^2)]$. It holds for Newtonian gravity only, so the law must be
    `galax.potential.solvers.Newtonian`.

    $\Psi$ comes from `galax.potential.solvers.ellipsoidal_psi`, by the base's
    type. NFW and Gaussian densities have closed forms
    (`galax.potential.nfw.psi`, `galax.potential.gaussian.psi`). The other
    spherical densities of galax, and `galax.potential.DensityOf` a spherical
    potential, use the identity $\Psi(m^2) = -(\Phi_s(m) + m \Phi_s'(m)) / 2 \pi
    G$ from their paired potential $\Phi_s$, which is defined only up to a
    constant for a base of infinite mass. At unit axis ratios the identity
    returns $\Phi_s$ itself, constant included.

    Parameters
    ----------
    order : int
        Nodes on each of the 13 panels of the graded Gauss-Legendre rule, which
        works for any tail of the density. Static. Default 16, 208 nodes in all,
        as `galax.potential.TriaxialNFWPotential` uses.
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
    The rules and their accuracy are those of
    `galax.potential.TriaxialNFWPotential` (graded) and
    `galax.potential.TriaxialGaussianPotential` (with a cutoff); their
    docstrings give the error and time for each order. The gradient and Hessian
    are sums over the nodes of the derivatives of the integrand, which equals
    automatic differentiation of the quadrature. At exactly the origin the
    gradient is zero, and the Hessian is NaN for a density with a cusp.

    $\Psi$ carries the amplitude of the density, so in float32 its second
    derivative at the innermost nodes can overflow near the centre, and the
    Hessian there is then NaN, for example for an NFW halo of 1e12 Msun and
    5 kpc at 1e-3 kpc in galactic units. `galax.potential.TriaxialNFWPotential`
    and the Gaussian classes keep a dimensionless integrand and avoid it.

    For the identity, the bounds that the tests check at unit axis ratios,
    from 0.01 to 100 scale radii, are 2e-12 in the potential and gradient for
    most of the density classes, set by rounding in $\Phi_s + m \Phi_s'$,
    which cancels far out. `galax.potential.PowerLawCutoffDensity` has 1e-9.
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
    >>> bool(u.ustrip("", pot.potential(x, t) / tri.potential(x, t) - 1) < 1e-14)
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
    \Phi(\mathbf{x}) = -2 \pi G q_1 q_2 \int_0^1
        \frac{\Psi(w(s))}{\sqrt{[(q_1^2 - 1) s^2 + 1][(q_2^2 - 1) s^2 + 1]}}\, ds,
    $$

    with $w(s) = s^2 [x^2 + y^2 / (1 + (q_1^2 - 1) s^2) + z^2 / (1 + (q_2^2 - 1)
    s^2)]$. See `galax.potential.solvers.EllipsoidalQuadrature`.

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
    q1, q2 : Array[float, ()]
        The axis ratios $y/x$ and $z/x$.
    G : Array[float, ()]
        The gravitational constant in the unit system of ``p``.
    order : int, keyword-only
        Nodes per panel of the graded rule, or the order of the plain rule when
        ``support`` is given. Static.
    support : Array[float, ()] | None, keyword-only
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
    integral = chandrasekhar_integral(psi, p, xyz, q1, q2, order, support=support)
    return -2 * jnp.pi * G * q1 * q2 * integral


def identity_psi(potential: PsiFn, /) -> PsiFn:
    r"""$\Psi$ from a spherical potential, by the identity.

    $$ \Psi(m^2) = -\frac{\Phi_s(m) + m \Phi_s'(m)}{2 \pi G}, $$

    with ``potential(p, r)`` elementwise in ``r`` and $G$ = ``p["G"]``. At
    unit axis ratios `galax.potential.solvers.ellipsoidal_quadrature` of this
    $\Psi$ returns $\Phi_s$, constant included.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.potential as gp

    >>> psi = gp.solvers.identity_psi(gp.plummer.potential)
    >>> p = {"m_tot": 1.0, "r_s": 1.0, "G": 1.0}
    >>> bool(jnp.isclose(psi(p, 3.0), 1 / (2 * jnp.pi * 4.0**1.5), rtol=1e-14))
    True

    """

    def psi(p: Any, w: Any) -> Any:
        m = _radius(w)
        phi, m_dphi = jax.jvp(ft.partial(potential, p), (m,), (m,))
        return -(phi + m_dphi) / (2 * jnp.pi * p["G"])

    return psi


def _radius(w: Any, /) -> Any:
    """Return ``sqrt(w + tiny)``, with ``tiny`` the smallest normal number.

    At the origin every node has ``w = 0``, where the derivative of the square
    root is infinite and the gradient would be NaN. Shifted by ``tiny``, which
    changes no ``w`` above about 1e-292 in float64, a density with a core gets
    its finite derivatives there. For a density with a cusp the gradient at
    the origin is zero and the Hessian is NaN.
    """
    return jnp.sqrt(w + jnp.finfo(jnp.result_type(w)).tiny)


# ---------------------------------------------------------------------------
# Psi by the type of the base. Route (a), a closed form, is registered per
# density class; route (b), the identity, is the table filled in
# `register_psi` and the rule for `DensityOf`.

_IDENTITY_POTENTIALS: dict[type, tuple[PsiFn, Callable[[Any], Any] | None]] = {}
# The same supports, for `DensityOf` a potential, by the potential's class.
_POTENTIAL_SUPPORTS: dict[type, Callable[[Any], Any]] = {}


def register_identity_psi(
    cls: type, potential: PsiFn, /, support: Callable[[Any], Any] | None = None
) -> None:
    """Use `identity_psi` of the module function ``potential`` for ``cls``.

    ``support(p)``, if given, is the radius beyond which the density is
    negligible.
    """
    _IDENTITY_POTENTIALS[cls] = (potential, support)


def register_potential_support(cls: type, support: Callable[[Any], Any], /) -> None:
    """Use ``support(p)`` as the support radius of `DensityOf` a ``cls``."""
    _POTENTIAL_SUPPORTS[cls] = support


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
        potential, support = _IDENTITY_POTENTIALS[type(base)]
    except KeyError:
        msg = f"No Psi for {type(base).__name__}; register an `ellipsoidal_psi` rule."
        raise NotImplementedError(msg) from None
    p = base.params(t)
    return (
        identity_psi(potential),
        {**p, "G": 1.0},
        None if support is None else support(p),
    )


@dispatch
def ellipsoidal_psi(base: DensityOf, t: Any, /) -> tuple[PsiFn, Any, Any]:
    r"""Return the identity for the density of a spherical potential, with its G.

    The potential's arrays are passed as the parameters, so that they are
    differentiated, and the potential is rebuilt from them inside $\Psi$. The
    support is the one registered for the potential's class, or `None`.
    """
    pot = base.potential
    cut = _POTENTIAL_SUPPORTS.get(type(pot))
    support = None if cut is None else cut(pot.params(t))
    usys = pot.units
    leaves, treedef = jax.tree.flatten(eqx.filter(pot, eqx.is_array))
    static = eqx.filter(pot, eqx.is_array, inverse=True)
    G_unit = usys["length"] ** 3 / (usys["mass"] * usys["time"] ** 2)
    G = u.ustrip(AllowValue, G_unit, pot.constants["G"])
    t = u.ustrip(AllowValue, usys["time"], t)

    def psi(pp: Any, w: Any) -> Any:
        leaves, t, G = pp
        pot = eqx.combine(jax.tree.unflatten(treedef, leaves), static)
        m = _radius(w)

        def phi(r: Any) -> Any:
            zero = jnp.zeros_like(r)
            return pot._potential(jnp.stack([r, zero, zero], axis=-1), t)  # noqa: SLF001

        value, m_dphi = jax.jvp(phi, (m,), (m,))
        return -(value + m_dphi) / (2 * jnp.pi * G)

    return psi, (leaves, t, G), support


# ---------------------------------------------------------------------------


def _axis_ratios(xop: Stretch | ZStretch, t: Any, /) -> tuple[Any, Any]:
    if isinstance(xop, Stretch):
        a, b = xop.y_over_x(t), xop.z_over_x(t)
    else:
        a, b = u.Q(1.0, ""), xop.q_z(t)
    return u.ustrip(AllowValue, "", a), u.ustrip(AllowValue, "", b)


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
    for a base that is not spherical, and a `NotImplementedError` for a law
    other than `Newtonian`.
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
