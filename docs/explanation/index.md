---
description: Background on how galax works and why.
---

# Explanation

These pages explain how `galax` works and why it is built the way it is. For
steps to follow, see the [how-to guides](../how-to/index.md); for the API, see
the [reference](../reference/index.md).

- [How a potential is built](how-a-potential-is-built.md): the class, its
  parameters and its kernel module of plain functions, and why every method
  takes arrays, quantities and coordinates.
- [Parameters as callables of time](parameters-as-callables.md): why every
  potential parameter is an object called at a time, what a value becomes when
  it is passed to a potential, and what that means for units, JAX transforms and
  time symmetry.
- [Precision](precision.md): how `galax` follows the dtype of its inputs, and
  when float32 is not enough.
- [Tidal and far-field expansions](tidal-and-far-field-expansions.md): what
  `FarField` and `TidalExpansion` compute, where each converges, and what they
  leave out.
- [The multipole expansion](multipole-expansion.md): how
  `MultipoleProfilePotential` expands a density in spherical harmonics, solves
  and continues each radial term, what limits its accuracy and cost, and where
  it differs from Agama's `Multipole`.
- [What an orbit holds](what-an-orbit-holds.md): what an `Orbit` stores, how its
  arrays are shaped, and how the pericenter, apocenter, eccentricity, maximum
  height and period are estimated from its samples.
- [Batches of orbits](batches-of-orbits.md): how `OrbitSolver` integrates a
  batch of orbits, as one system or orbit by orbit, and when to choose each.
- [The spherical Jeans equation](spherical-jeans-equation.md): how `galax.df`
  solves it and projects the solution on the sky, which anisotropies a tracer
  can have, when the solution converges, and how accurate it is.
- [The axisymmetric Jeans equations](axisymmetric-jeans-equations.md): how
  `galax.df` predicts the motions of a flattened, rotating population, how the
  sky is oriented, when the model breaks down, and how accurate it is.
- [Jeans models and distribution functions](jeans-models-and-distribution-functions.md):
  what each one gives, when to use which, when a distribution function exists,
  and why the integrals use fixed grids.
- [How the Milky Way models were fit](how-the-milky-way-models-were-fit.md): the
  measurements behind `galax.potential.MilkyWayPotential` and
  `galax.potential.MilkyWayPotential2022`, and the fits that set some of their
  parameters.

## Interoperability

- [EXP expansions in galax](exp-conventions.md): how `galax.interop.expcode`
  maps EXP's spherical and disk expansions onto galax potentials, and how
  closely the result matches EXP.

## Not yet written

- The limits of the variational equations and Lyapunov exponents.
- Densities and solvers: a density and a solver give a potential.
- Transforms and symmetry.
- Stream solve options.
- Action-angle methods.
- The conventions `galax` follows.
- Hamiltonians in rotating reference frames, once `galax` can integrate orbits
  in them.
