r"""`galax.potential.solvers`: from a density to a potential.

A force law (`Newtonian`) is the physics, and a solver is a numerical method.
`galax.potential.solve` takes a `galax.potential.PhiBVP` and a solver
and returns the potential. The problem holds a density and a law, by default
`Newtonian`:

>>> import unxt as u
>>> import galax.potential as gp

>>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
...                           units="galactic")
>>> src = gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.6))
>>> pot = gp.solve(gp.PhiBVP(src), gp.solvers.EllipsoidalQuadrature())
>>> type(pot).__name__
'SolvedPotential'

The kernels are functions of bare arrays: `ellipsoidal_quadrature` takes
$\Psi$, the integral of the density over the squared radius, which
`ellipsoidal_psi` gives for a base density (or `identity_psi` builds from a
spherical potential function).
"""

__all__ = [
    "AbstractForceLaw",
    "AbstractLinearForceLaw",
    "AbstractPotentialSolver",
    "AbstractSolvedPotential",
    "EllipsoidalQuadrature",
    "Newtonian",
    "ellipsoidal_psi",
    "ellipsoidal_quadrature",
    "identity_psi",
    "is_poisson_solution",
]

from ._src.solvers import (
    AbstractForceLaw,
    AbstractLinearForceLaw,
    AbstractPotentialSolver,
    AbstractSolvedPotential,
    EllipsoidalQuadrature,
    Newtonian,
    ellipsoidal_psi,
    ellipsoidal_quadrature,
    identity_psi,
    is_poisson_solution,
)
