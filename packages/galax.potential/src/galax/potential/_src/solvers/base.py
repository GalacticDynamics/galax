"""Solvers: a density and a numerical method give a potential."""

__all__ = [
    "AbstractPotentialSolver",
    "AbstractSolvedPotential",
    "SolvedPotential",
    "is_poisson_solution",
    "solve",
    "solved_potential",
]

from dataclasses import KW_ONLY

from typing import Any, final

import equinox as eqx
from plum import dispatch

import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .laws import AbstractForceLaw, Newtonian
from galax.potential._src.base import (
    AbstractDensity,
    AbstractPotential,
    _jax_constant,
    default_constants,
)
from galax.potential._src.composite import CompositePotential
from galax.potential._src.density import (
    _DENSITY_CLASSES,
    AbstractSingleDensity,
    DensityOf,
)
from galax.potential._src.symmetry import SpatialSymmetry, TimeSymmetry


class AbstractPotentialSolver(eqx.Module):
    """A numerical method that turns a density into a potential.

    The force law (`galax.potential.solvers.AbstractForceLaw`) is not part of
    the method: `galax.potential.solve` takes it as its third argument and
    dispatches on its type. A method supports the laws it has a kernel for, so a
    rule of `galax.potential.solve` for a new method takes the law as its third
    positional argument too, typed with those laws. `galax.potential.solve`
    raises for the rest.
    """


class AbstractSolvedPotential(AbstractPotential):
    """A potential solved from a density, its ``source``, by a ``solver``.

    The field is called ``source`` because ``density`` is a method. The
    symmetries are the source's.
    """

    source: eqx.AbstractVar[AbstractDensity]
    """The density that was solved."""

    solver: eqx.AbstractVar[AbstractPotentialSolver]
    """The method that solved it."""

    law: eqx.AbstractVar[AbstractForceLaw]
    """The force law it was solved for."""

    @property
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The symmetry of the source."""
        return self.source.spatial_symmetry

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The time symmetry of the source."""
        return self.source.time_symmetry


def _G_value(usys: u.AbstractUnitSystem, G: Any, /) -> Any:
    """Return ``G`` as a number in the unit system ``usys``."""
    G_unit = usys["length"] ** 3 / (usys["mass"] * usys["time"] ** 2)
    return u.ustrip(AllowValue, G_unit, G)


@final
class SolvedPotential(AbstractSolvedPotential):
    r"""The potential of a density, ``source``, by a method, ``solver``, for a ``law``.

    `galax.potential.solve` builds it after checking that the method supports
    the source and the law. The units are the source's and $G$ is in
    ``constants``. The potential runs the method's kernel at every call, and the
    gradient and Hessian are automatic derivatives of it. Under a `Newtonian`
    law the density is the source's own, exactly. Under other laws it is
    $\nabla^2 \Phi / 4 \pi G$, the density a Newtonian potential would need,
    which differs from the source. Built directly, without `solve`, it skips
    those checks.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> src = gp.TransformedDensity(rho, gp.ops.ZStretch(q_z=0.6))
    >>> pot = gp.solve(src, gp.solvers.EllipsoidalQuadrature())
    >>> pot
    SolvedPotential(
      source=TransformedDensity( ... ), solver=EllipsoidalQuadrature(...),
      law=Newtonian(), ...
    )

    The stretch multiplies the mass by ``q_z``, so the flattened halo holds
    6e11 Msun:

    >>> pot.potential(u.Q([8.0, 0, 0], "kpc"), u.Q(0, "Gyr"))
    Q(-0.22563224, 'kpc2 / Myr2')

    """

    source: AbstractDensity
    """The density that was solved."""

    solver: AbstractPotentialSolver
    """The method that solved it."""

    law: AbstractForceLaw = Newtonian()
    """The force law it was solved for."""

    _: KW_ONLY
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )
    """The constants of the force law, $G$ among them."""

    def __post_init__(self) -> None:
        self._apply_unitsystem()

    @property
    def units(self) -> u.AbstractUnitSystem:
        """The unit system of the source."""
        return self.source.units

    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        usys = self.units
        xyz = u.ustrip(AllowValue, usys["length"], xyz)
        t = u.Q.from_(t, usys["time"])
        G = _G_value(usys, self.constants["G"])
        return solved_potential(self.solver, self.law, self.source, xyz, t, G)  # type: ignore[no-any-return]

    def _density(self, xyz: gt.BBtQuSz3, t: gt.BBtQuSz0, /) -> gt.BBtFloatSz0:  # type: ignore[override]
        if isinstance(self.law, Newtonian):
            return self.source._density(xyz, t)  # noqa: SLF001
        return super()._density(xyz, t)  # type: ignore[no-any-return]


@dispatch.abstract
def solved_potential(
    solver: AbstractPotentialSolver,
    law: AbstractForceLaw,
    source: AbstractDensity,
    xyz: Any,
    t: Any,
    G: Any,
) -> Any:
    """Return the potential of ``source`` by ``solver``'s kernel for ``law``.

    The result is a bare array. ``xyz`` is a bare array of shape ``(*batch,
    3)`` in the source's length unit, ``t`` the time, and ``G`` a bare number in
    the source's unit system. Each method registers its own rule for the laws it
    supports.
    """


# ---------------------------------------------------------------------------


@dispatch
def is_poisson_solution(pot: AbstractPotential, /) -> bool:
    r"""Whether ``pot`` is the Newtonian potential of its own density.

    That is, whether it solves Poisson's equation with $\Phi \to 0$ far away,
    with no harmonic part that its density does not show, and whether its
    density does not depend on $G$, as for a potential set by a mass. The answer
    is read from the type: it is `True` for a built-in potential paired with a
    density class, each pair checked by a test, and for a
    `galax.potential.CompositePotential` of them, and `False` otherwise.
    `galax.potential.solve` uses it to return such a potential itself for a
    Newtonian solve of its density.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> gp.solvers.is_poisson_solution(pot)
    True

    A logarithmic potential is defined only up to a constant:

    >>> pot = gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"),
    ...                               units="galactic")
    >>> gp.solvers.is_poisson_solution(pot)
    False

    """
    return type(pot) in _DENSITY_CLASSES


@dispatch
def is_poisson_solution(pot: CompositePotential, /) -> bool:
    """Return whether every part of the sum is a Poisson solution."""
    return all(is_poisson_solution(part) for part in pot.values())


# ---------------------------------------------------------------------------


@dispatch
def solve(
    source: AbstractDensity,
    solver: AbstractPotentialSolver,
    law: AbstractForceLaw = Newtonian(),  # noqa: B008  # frozen, so safe to share
    /,
    *,
    constants: Any = default_constants,
) -> AbstractPotential:
    r"""Solve a density for its potential under a force law with a numerical method.

    The source, the law and the constants state the problem, and the solver
    only sets how accurately and at what cost it is solved.

    Parameters
    ----------
    source : `galax.potential.AbstractDensity`
        The density.
    solver : `galax.potential.solvers.AbstractPotentialSolver`
        The method.
    law : `galax.potential.solvers.AbstractForceLaw`, optional
        The force law. Default: `galax.potential.solvers.Newtonian`.
    constants : Mapping[str, Quantity], keyword-only
        The constants of the force law, $G$ among them. Default: galax's.

    Returns
    -------
    `galax.potential.AbstractPotential`
        Usually a `galax.potential.SolvedPotential`. A `Newtonian` solve of a
        known solution returns the potential with no numerical solve. For a
        density class paired with a potential class, such as
        `galax.potential.NFWDensity` and `galax.potential.NFWPotential`, it is
        that potential class, with the same parameter objects and units and
        with ``constants``. For `galax.potential.DensityOf` a potential that
        `galax.potential.solvers.is_poisson_solution` accepts, it is that
        potential with ``constants`` in place of its own and its parts': its
        density does not depend on $G$. Either result keeps its own type,
        parameters and derivatives, and has no ``source`` or ``solver``. To
        solve such a density numerically, stretch it, for example by
        `galax.potential.ops.ZStretch` with ratio 1.

    Raises
    ------
    NotImplementedError
        When no rule solves this source with this method under this law.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> solver = gp.solvers.EllipsoidalQuadrature()
    >>> type(gp.solve(gp.DensityOf(pot), solver)).__name__
    'HernquistPotential'

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> type(gp.solve(rho, solver)).__name__
    'HernquistPotential'

    A source with no rule raises. `galax.potential.ZhaoDensity` is not paired
    with `galax.potential.ZhaoPotential`, and the quadrature takes only a
    stretched density:

    >>> rho = gp.ZhaoDensity(m=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), alpha=1,
    ...                      beta=3, gamma=1, units="galactic")
    >>> try:
    ...     gp.solve(rho, solver)
    ... except NotImplementedError as e:
    ...     print(e)
    No rule solves a ZhaoDensity with EllipsoidalQuadrature under Newtonian().

    """
    msg = (
        f"No rule solves a {type(source).__name__} with {type(solver).__name__} "
        f"under {law}."
    )
    raise NotImplementedError(msg)


# Precedence over a rule ``solve(AbstractDensity, SomeSolver)``, which would
# otherwise be ambiguous with these two.
@dispatch(precedence=1)
def solve(
    source: AbstractSingleDensity,
    solver: AbstractPotentialSolver,
    law: Newtonian = Newtonian(),  # noqa: B008
    /,
    *,
    constants: Any = default_constants,
) -> AbstractPotential:
    """Return the paired potential class for a Newtonian solve, else solve.

    See the main rule for the conditions.
    """
    pot_cls = next((p for p, d in _DENSITY_CLASSES.items() if d is type(source)), None)
    if pot_cls is not None:
        return pot_cls(**source.param_objs, units=source.units, constants=constants)
    return solve.invoke(AbstractDensity, type(solver), Newtonian)(
        source, solver, law, constants=constants
    )


@dispatch(precedence=1)
def solve(
    source: DensityOf,
    solver: AbstractPotentialSolver,
    law: Newtonian = Newtonian(),  # noqa: B008
    /,
    *,
    constants: Any = default_constants,
) -> AbstractPotential:
    """Return the potential itself when it is the Newtonian solution, else solve.

    See the main rule for the conditions.
    """
    pot = source.potential
    if is_poisson_solution(pot):
        return _with_constants(pot, constants)
    return solve.invoke(AbstractDensity, type(solver), Newtonian)(
        source, solver, law, constants=constants
    )


def _with_constants(pot: AbstractPotential, constants: Any, /) -> AbstractPotential:
    """``pot`` with ``constants``, converted as its constructor does; parts too."""
    new = ImmutableMap({k: _jax_constant(v, pot.units) for k, v in constants.items()})
    if isinstance(pot, CompositePotential):
        parts = {k: _with_constants(p, constants) for k, p in pot.items()}
        where = lambda c: (c._data, c.constants)  # noqa: SLF001
        return eqx.tree_at(where, pot, (parts, new))  # type: ignore[no-any-return]
    return eqx.tree_at(lambda p: p.constants, pot, new)  # type: ignore[no-any-return]
