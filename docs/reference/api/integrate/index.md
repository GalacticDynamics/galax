---
description:
  galax.integrate, for solving differential equations with units, and the order
  in which the groups of a simulation run.
---

# galax.integrate

`galax.integrate` solves differential equations whose times and states may have
units. A field holds the right-hand side: `CustomField` makes one from a
function, and other galax packages subclass `AbstractField`, such as
`HamiltonianField` in `galax.orbits`. An `IVP` is a field with a start and a
stretch of time, and `solve` solves it.

The solver is the second argument of `solve`. It is a `diffraxtra.DiffEqSolver`,
or a diffrax scheme such as `diffrax.Tsit5()`, which runs with the other
settings of `default_solver`. That default is `diffrax.Dopri8` with adaptive
steps and a tolerance of 1e-8. `n_steps=1000` takes that many equal steps
instead. An N-body field from `galax.nbody` needs it, or a solver that picks its
own steps, and it needs `jax_enable_x64` on. `Leapfrog` works with fields that
have separate terms for positions and velocities, such as `HamiltonianField`.

`integrate_field` is the low-level call under `solve`. Use it inside your own
compiled code, or to go on from a saved solver state.

It also has the first pieces for simulations with several kinds of objects, such
as galaxies that pull on each other and star clusters that feel all of them. The
groups run in stages. A `Plan` works out the stages from what each group needs,
or takes the order you give it, and can be saved to a file and loaded again.
There is no simulation to run yet. Until there is, `galax.nbody` and
`galax.orbits` solve each part on its own.

`galax.integrate` depends on no other galax package.

## Problems

`solve` is the same function in every galax package, and the problem decides
what it does:

| Problem                                                   | What `solve` returns                                                        |
| --------------------------------------------------------- | --------------------------------------------------------------------------- |
| [`galax.integrate.IVP`][galax.integrate.IVP]              | A `diffrax.Solution`. A cluster's mass-loss rate stops where the mass is 0. |
| [`galax.orbits.OrbitProblem`](../orbits/orbit-problem.md) | The orbit through a phase-space point, a `galax.orbits.Orbit`.              |
| [`galax.potential.PhiBVP`](../potential/PhiBVP.md)        | The potential of a mass density under a force law, by default Newton's.     |
| [`galax.df.CuddefordProblem`](../df/CuddefordProblem.md)  | The distribution function of a tracer, a `galax.df.SphericalDF`.            |

## Reference

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`AbstractField`][galax.integrate.AbstractField] | Abstract base class for fields. |
| [`CustomField`][galax.integrate.CustomField] | A field built from a function, without subclassing. |
| [`IVP`][galax.integrate.IVP] | An initial-value problem: a field, a start and a stretch of time. |
| [`solve`][galax.integrate.solve] | Solve a problem. |
| `galax.integrate.default_solver` | |
| [`integrate_field`][galax.integrate.integrate_field] | Integrate a field from ``t0`` to ``t1``: the low-level call. |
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
