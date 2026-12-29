"""Force laws: the Green's function that turns a density into a potential."""

__all__ = ["AbstractForceLaw", "AbstractLinearForceLaw", "Newtonian"]

from typing import final

import equinox as eqx


class AbstractForceLaw(eqx.Module):
    """The law that gives the potential of a density.

    A force law is the physics, the Green's function. A solver
    (`galax.potential.solvers.AbstractPotentialSolver`) is a numerical method
    and supports the laws it has a kernel for. `galax.potential.solve` takes
    the law as its third argument and dispatches on its type.
    """


class AbstractLinearForceLaw(AbstractForceLaw):
    """A force law whose potential is linear in the density.

    Linearity is read from this type, never from values: rules that solve a
    sum part by part, or pull a scale out of a solve, are to apply only to
    these laws.
    """


@final
class Newtonian(AbstractLinearForceLaw):
    r"""Newtonian gravity: $\nabla^2 \Phi = 4 \pi G \rho$.

    The potential goes to 0 far away, except when the mass grows at least as
    fast as $r$, as for a logarithmic potential, and it is then defined only up
    to a constant.

    The gravitational constant $G$ is kept in the ``constants`` of the
    potential a solve returns.

    Examples
    --------
    >>> import galax.potential as gp
    >>> gp.solvers.Newtonian()
    Newtonian()

    """
