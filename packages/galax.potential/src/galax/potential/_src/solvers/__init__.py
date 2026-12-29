"""Solvers: a density and a numerical method give a potential. Private API.

See the public API in `galax.potential.solvers`.
"""

__all__ = [
    "AbstractForceLaw",
    "AbstractLinearForceLaw",
    "AbstractPotentialSolver",
    "AbstractSolvedPotential",
    "EllipsoidalQuadrature",
    "Newtonian",
    "PotentialProblem",
    "SolvedPotential",
    "ellipsoidal_psi",
    "ellipsoidal_quadrature",
    "identity_psi",
    "is_poisson_solution",
    "solve",
]

from .base import (
    AbstractPotentialSolver,
    AbstractSolvedPotential,
    PotentialProblem,
    SolvedPotential,
    is_poisson_solution,
    solve,
)
from .ellipsoidal import (
    EllipsoidalQuadrature,
    ellipsoidal_psi,
    ellipsoidal_quadrature,
    identity_psi,
)
from .laws import AbstractForceLaw, AbstractLinearForceLaw, Newtonian
