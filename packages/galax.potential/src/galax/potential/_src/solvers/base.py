"""Solvers: a density and a numerical method give a potential."""

__all__ = [
    "AbstractPotentialSolver",
    "AbstractSolvedPotential",
    "PotentialProblem",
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
from dataclassish.converters import Optional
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

    `galax.potential.solve` takes a `galax.potential.PotentialProblem`, which
    holds the density and the force law
    (`galax.potential.solvers.AbstractForceLaw`), and a method. A method solves
    the problems it has a kernel for, and `galax.potential.solve` raises for
    the rest. A new method registers a `galax.potential.solve` rule for a
    `galax.potential.PotentialProblem` and its own type. That rule gets every
    problem, known solutions included, so it solves them itself instead of
    returning their closed-form potentials.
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

    `galax.potential.solve` builds it from a `galax.potential.PotentialProblem`
    after checking that the method supports the source and the law. The units
    are the source's and $G$ is in ``constants``. The potential runs the
    method's kernel at every call, and the gradient and Hessian are automatic
    derivatives of it. Under a `Newtonian` law the density is the source's own,
    exactly. Under other laws it is $\nabla^2 \Phi / 4 \pi G$, the density a
    Newtonian potential would need, which differs from the source. Built
    directly, without `solve`, it skips those checks.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> src = gp.TransformedDensity(rho, gp.ops.ZStretch(q_z=0.6))
    >>> pot = gp.solve(gp.PotentialProblem(src), gp.solvers.EllipsoidalQuadrature())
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


class PotentialProblem(eqx.Module):
    r"""The problem of finding the potential of a density under a force law.

    `galax.potential.solve` solves it. The unknown is the potential $\Phi$, and
    the data are the density $\rho$, the force law and its constants. Under the
    law `galax.potential.solvers.Newtonian`, the default, the equation is
    Poisson's,

    $$
    \nabla^2 \Phi = 4 \pi G \rho ,
    $$

    with $\Phi \to 0$ far away, which makes the solution unique. When the mass
    grows at least as fast as $r$, as for a logarithmic potential, $\Phi$ does
    not go to 0 and is defined only up to a constant. $G$ is
    ``constants["G"]``, galax's value by default.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> src = gp.TransformedDensity(rho, gp.ops.ZStretch(0.6))
    >>> problem = gp.PotentialProblem(src)
    >>> problem.law
    Newtonian()
    >>> pot = gp.solve(problem, gp.solvers.EllipsoidalQuadrature())
    >>> type(pot).__name__
    'SolvedPotential'

    """

    density: AbstractDensity
    r"""The density $\rho$."""

    law: AbstractForceLaw = Newtonian()
    """The force law."""

    _: KW_ONLY
    # `None`, not galax's constants: their G is a StaticQuantity, which can't be
    # an argument of a jitted function. The potential that `solve` builds
    # converts it.
    constants: ImmutableMap[str, u.AbstractQuantity] | None = eqx.field(
        default=None, converter=Optional(ImmutableMap)
    )
    """The constants of the force law, $G$ among them. `None` means galax's."""


@dispatch
def solve(
    problem: PotentialProblem, solver: AbstractPotentialSolver, /
) -> AbstractPotential:
    r"""Solve a `galax.potential.PotentialProblem` with a numerical method.

    The problem states the question, and the solver sets only how accurately
    and at what cost it is answered.

    Parameters
    ----------
    problem : `galax.potential.PotentialProblem`
        The density, the force law and its constants.
    solver : `galax.potential.solvers.AbstractPotentialSolver`
        The method.

    Returns
    -------
    `galax.potential.AbstractPotential`
        Usually a `galax.potential.SolvedPotential`. A `Newtonian` problem with
        a known solution returns the potential with no numerical solve. For a
        density class paired with a potential class, such as
        `galax.potential.NFWDensity` and `galax.potential.NFWPotential`, it is
        that potential class, with the same parameter objects and units and
        with the problem's constants. For `galax.potential.DensityOf` a
        potential that `galax.potential.solvers.is_poisson_solution` accepts,
        it is that potential with the problem's constants in place of its own
        and its parts': its density does not depend on $G$. Either result keeps
        its own type, parameters and derivatives, and has no ``source`` or
        ``solver``. To solve such a density numerically, stretch it, for
        example by `galax.potential.ops.ZStretch` with ratio 1.

    Raises
    ------
    NotImplementedError
        When no rule solves this density with this method under this law.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                             units="galactic")
    >>> solver = gp.solvers.EllipsoidalQuadrature()
    >>> type(gp.solve(gp.PotentialProblem(gp.DensityOf(pot)), solver)).__name__
    'HernquistPotential'

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> type(gp.solve(gp.PotentialProblem(rho), solver)).__name__
    'HernquistPotential'

    A density with no rule raises. `galax.potential.ZhaoDensity` is not paired
    with `galax.potential.ZhaoPotential`, and the quadrature takes only a
    stretched density:

    >>> rho = gp.ZhaoDensity(m=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), alpha=1,
    ...                      beta=3, gamma=1, units="galactic")
    >>> try:
    ...     gp.solve(gp.PotentialProblem(rho), solver)
    ... except NotImplementedError as e:
    ...     print(e)
    No rule solves a ZhaoDensity with EllipsoidalQuadrature under Newtonian().

    """
    constants = default_constants if problem.constants is None else problem.constants
    return _solve_density(problem.density, solver, problem.law, constants=constants)


# Each method's rules pick on the density's type, which plum does not see
# inside a `PotentialProblem`, so they dispatch here, until beartype/plum#311
# allows a rule on `PotentialProblem[SomeDensity]`.
@dispatch
def _solve_density(
    source: Any,  # not checked by `PotentialProblem`: raise the same error
    solver: AbstractPotentialSolver,
    law: Any,
    /,
    *,
    constants: Any,  # noqa: ARG001
) -> AbstractPotential:
    """Raise: no rule solves this density with this method under this law."""
    raise _no_rule(source, solver, law)


def _no_rule(source: Any, solver: Any, law: Any, /) -> NotImplementedError:
    msg = (
        f"No rule solves a {type(source).__name__} with {type(solver).__name__} "
        f"under {law}."
    )
    return NotImplementedError(msg)


@dispatch
def _solve_density(
    source: AbstractSingleDensity,
    solver: AbstractPotentialSolver,
    law: Newtonian,
    /,
    *,
    constants: Any,
) -> AbstractPotential:
    """Return the paired potential class, else raise.

    See `galax.potential.solve` for the conditions.
    """
    pot_cls = next((p for p, d in _DENSITY_CLASSES.items() if d is type(source)), None)
    if pot_cls is None:
        raise _no_rule(source, solver, law)
    return pot_cls(**source.param_objs, units=source.units, constants=constants)


@dispatch
def _solve_density(
    source: DensityOf,
    solver: AbstractPotentialSolver,
    law: Newtonian,
    /,
    *,
    constants: Any,
) -> AbstractPotential:
    """Return the potential itself when it is the Newtonian solution, else raise.

    See `galax.potential.solve` for the conditions.
    """
    pot = source.potential
    if not is_poisson_solution(pot):
        raise _no_rule(source, solver, law)
    return _with_constants(pot, constants)


def _with_constants(pot: AbstractPotential, constants: Any, /) -> AbstractPotential:
    """``pot`` with ``constants``, converted as its constructor does; parts too."""
    new = ImmutableMap({k: _jax_constant(v, pot.units) for k, v in constants.items()})
    if isinstance(pot, CompositePotential):
        parts = {k: _with_constants(p, constants) for k, p in pot.items()}
        where = lambda c: (c._data, c.constants)  # noqa: SLF001
        return eqx.tree_at(where, pot, (parts, new))  # type: ignore[no-any-return]
    return eqx.tree_at(lambda p: p.constants, pot, new)  # type: ignore[no-any-return]
