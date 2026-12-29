---
description:
  galax.integrate, for solving differential equations with units, and the order
  in which the groups of a simulation run.
---

# galax.integrate

`galax.integrate` solves differential equations whose times and states may have
units. A field holds the right-hand side: `CustomField` makes one from a
function, and other galax packages subclass `AbstractField`, such as
`HamiltonianField` in `galax.orbits`. `integrate_field` solves a field with an
adaptive `diffrax.Dopri8` by default. For another solver, give it a
`diffraxtra.DiffEqSolver` with a step-size controller. `Leapfrog` works with
fields that have separate terms for positions and velocities, such as
`HamiltonianField`.

It also has the first pieces for simulations with several kinds of objects, such
as galaxies that pull on each other and star clusters that feel all of them. The
groups run in stages. A `Plan` works out the stages from what each group needs,
or takes the order you give it, and can be saved to a file and loaded again.
There is no simulation to run yet. Until there is, `galax.nbody` and
`galax.orbits` solve each part on its own.

`galax.integrate` depends on no other galax package.

## Reference

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`AbstractField`][galax.integrate.AbstractField] | Abstract base class for fields. |
| [`CustomField`][galax.integrate.CustomField] | A field built from a function, without subclassing. |
| [`integrate_field`][galax.integrate.integrate_field] | Integrate a trajectory on a field. |
| [`parse_time_specification`][galax.integrate.parse_time_specification] | Construct and return an array of times. |
| [`AbstractSolver`][galax.integrate.AbstractSolver] | ABC for solvers. |
| [`SolveState`][galax.integrate.SolveState] | State of the solver. |
| [`Leapfrog`][galax.integrate.Leapfrog] | Leapfrog (velocity Verlet) symplectic integrator. |
| [`Plan`][galax.integrate.Plan] | The stages of a simulation, in the order they run. |
| [`Result`][galax.integrate.Result] | What a simulation returns. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->

## Tutorials and guides

- Tutorial: [integrate a field](../../../tutorials/integrate-a-field.md).
- How-to: [how to choose a solver](../../../how-to/choose-a-solver.md) and
  [how to choose Leapfrog's steps adaptively](../../../how-to/adaptive-leapfrog.md).

## Not yet written

- How to follow clusters in a moving Milky Way.
