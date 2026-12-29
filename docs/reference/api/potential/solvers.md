---
description:
  Solve a density for its potential with galax.potential.solve and the methods
  in galax.potential.solvers.
---

# Solvers

`galax.potential.solve` takes a `PotentialProblem` and a solver, and returns the
potential of the problem's density. The problem holds the density, the force law
and its constants, and the solver is the numerical method, which sets only the
accuracy and the cost. The law defaults to Newtonian gravity, for now the only
one. The result is a `SolvedPotential`, which keeps the density, the solver and
the law it came from. A known solution comes back as its potential class, with
the problem's constants and no numerical solve: a density class paired with a
potential class, such as `NFWDensity`, gives that class, `NFWPotential`, and the
density of a potential that `galax.potential.solvers.is_poisson_solution`
accepts gives that potential. `galax.potential.density_of` goes the other way.
To solve such a density numerically, stretch it, for example by
`galax.potential.ops.ZStretch(1.0)`. `EllipsoidalQuadrature` solves a spherical
density stretched by `galax.potential.ops.Stretch` or
`galax.potential.ops.ZStretch`.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`solve`][galax.potential.solve] | Solve a `galax.potential.PotentialProblem` with a numerical method. |
| [`PotentialProblem`][galax.potential.PotentialProblem] | The problem of finding the potential of a density under a force law. |
| [`SolvedPotential`][galax.potential.SolvedPotential] | The potential of a density, ``source``, by a method, ``solver``, for a ``law``. |
| [`AbstractSolvedPotential`][galax.potential.AbstractSolvedPotential] | A potential solved from a density, its ``source``, by a ``solver``. |
| [`solvers.AbstractPotentialSolver`][galax.potential.solvers.AbstractPotentialSolver] | A numerical method that turns a density into a potential. |
| [`solvers.EllipsoidalQuadrature`][galax.potential.solvers.EllipsoidalQuadrature] | Newtonian potential of a stretched spherical density, by quadrature. |
| [`solvers.AbstractForceLaw`][galax.potential.solvers.AbstractForceLaw] | The law that gives the potential of a density. |
| [`solvers.AbstractLinearForceLaw`][galax.potential.solvers.AbstractLinearForceLaw] | A force law whose potential is linear in the density. |
| [`solvers.Newtonian`][galax.potential.solvers.Newtonian] | Newtonian gravity: $\nabla^2 \Phi = 4 \pi G \rho$. |
| [`solvers.is_poisson_solution`][galax.potential.solvers.is_poisson_solution] | Whether ``pot`` is the Newtonian potential of its own density. |
| [`solvers.ellipsoidal_psi`][galax.potential.solvers.ellipsoidal_psi] | Return ``(psi, p, support)`` for a spherical base density at time ``t``. |
| [`solvers.ellipsoidal_quadrature`][galax.potential.solvers.ellipsoidal_quadrature] | Chandrasekhar's integral for the potential of a stretched spherical density. |
| [`solvers.identity_psi`][galax.potential.solvers.identity_psi] | $\Psi$ from a spherical potential, by the identity. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
