---
description:
  Solve a density for its potential with galax.potential.solve and the methods
  in galax.potential.solvers.
---

# Solvers

`galax.potential.solve` takes a density and a solver and returns the potential
of that density. The solver is a numerical method, and it holds the force law,
for now always Newtonian gravity. The result is a `SolvedPotential`, which keeps
the density and the solver it came from. For the density of a potential that is
already the Newtonian solution, `solve` returns that potential, with the solve's
constants. `EllipsoidalQuadrature` solves a spherical density stretched by
`galax.potential.ops.Stretch` or `galax.potential.ops.ZStretch`.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`solve`][galax.potential.solve] | Solve a density for its potential with a numerical method. |
| [`SolvedPotential`][galax.potential.SolvedPotential] | The potential of a density, ``source``, from a method, ``solver``. |
| [`AbstractSolvedPotential`][galax.potential.AbstractSolvedPotential] | A potential solved from a density, its ``source``, by a ``solver``. |
| [`solvers.AbstractPotentialSolver`][galax.potential.solvers.AbstractPotentialSolver] | A numerical method that turns a density into a potential. |
| [`solvers.EllipsoidalQuadrature`][galax.potential.solvers.EllipsoidalQuadrature] | Newtonian potential of a stretched spherical density, by quadrature. |
| [`solvers.AbstractForceLaw`][galax.potential.solvers.AbstractForceLaw] | The law that gives the potential of a density. |
| [`solvers.AbstractLinearForceLaw`][galax.potential.solvers.AbstractLinearForceLaw] | A force law whose potential is linear in the density. |
| [`solvers.Newtonian`][galax.potential.solvers.Newtonian] | Newtonian gravity: $\nabla^2 \Phi = 4 \pi G \rho$, with $\Phi \to 0$ far away. |
| [`solvers.is_poisson_solution`][galax.potential.solvers.is_poisson_solution] | Whether ``pot`` is the Newtonian potential of its own density. |
| [`solvers.ellipsoidal_psi`][galax.potential.solvers.ellipsoidal_psi] | Return ``(psi, p, support)`` for a spherical base density at time ``t``. |
| [`solvers.ellipsoidal_quadrature`][galax.potential.solvers.ellipsoidal_quadrature] | Chandrasekhar's integral for the potential of a stretched spherical density. |
| [`solvers.identity_psi`][galax.potential.solvers.identity_psi] | $\Psi$ from a spherical potential, by the identity. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
