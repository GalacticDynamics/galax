---
description:
  galax.simulation, the interface for simulations of galaxies, clusters and
  streams, and the order in which their groups run.
---

# galax.simulation

`galax.simulation` is for simulations with several kinds of objects, such as
galaxies that pull on each other and star clusters that feel all of them. The
groups run in stages. A `Plan` works out the stages from who feels whom, or
takes the order you give it, and can be saved to a file and loaded again.

So far the package has the plan and the interface that every simulation follows,
but no simulation to run. Until it does, `galax.nbody` and `galax.orbits` solve
each part on its own.

## Reference

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`AbstractSimulation`][galax.simulation.AbstractSimulation] | The interface of every simulation. |
| [`Plan`][galax.simulation.Plan] | The stages of a simulation, in the order they run. |
| [`Span`][galax.simulation.Span] | The times a simulation covers. |
| [`Result`][galax.simulation.Result] | What a simulation returns. |
| [`Path`][galax.simulation.Path] | The path of one group, as arrays in the simulation's units. |
| [`Info`][galax.simulation.Info] | How a simulation went. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->

## Not yet written

- How to follow clusters in a moving Milky Way.
