---
description: Steps for specific tasks in galax.
---

# How-to guides

These are recipes for tasks. They assume you have `galax` installed and know the
basics.

If you are new to `galax`, start with
[your first orbit](../tutorials/first-orbit.md). For the full description of a
function or class, look in the [reference](../reference/index.md).

## Setup

- [How to install galax](install.md): with `pip` or from source.
- [How to upgrade from galax v0.1](upgrade-from-v0.1.md): the names that
  changed, and the new order of the axes of a batch of orbits.

## Potentials

- [How to combine potentials](combine-potentials.md): add components into one
  model, start from a Milky Way model, and replace or remove a component.
- [How to give a potential time-dependent parameters](time-dependent-parameters.md):
  constants, functions, tables, and your own parameter classes.
- [How to call a potential's functions in `jax.jit` and `jax.vmap`](call-potential-functions.md):
  the plain functions of a potential, on bare arrays.
- [How to define your own density](define-a-density.md): subclass
  `AbstractDensity` and check the result against a potential.
- [How to define your own potential](define-a-potential.md): subclass
  `AbstractSinglePotential`, write `_potential`, and check the autodiff density
  and gradient against a closed form.
- [How to plot the contours of a potential](plot-potential-contours.md):
  equipotential and density contours in a plane, filled or as lines, on your own
  axes, with a log norm or at a given time.
- [How to add a tidal field](add-a-tidal-field.md): expand a host about a
  satellite, choose the frame and degrees, and tabulate the tide.
- [How to choose the quadrature order of a Gaussian potential](choose-a-quadrature-order.md):
  the error and cost of each `integration_order`, and a check on your own model.
- [How to add a far field](add-a-far-field.md): replace a mass by its multipole
  expansion outside a sphere, from a density or from particles, and pair it with
  an inner expansion.
- [How to expand a density in multipoles](expand-a-density-in-multipoles.md):
  turn a density or a potential's density into a `MultipoleProfilePotential`,
  check its accuracy, and choose `l_max`, the radial grid and the symmetry.
- [How to rotate a tabulated bar](rotate-a-tabulated-bar.md): turn a
  `CylindricalBasisPotential` through its coefficients, at a constant or a
  changing pattern speed, or with a rotation operator, and let it grow.

## Orbits

- [How to choose a solver](choose-a-solver.md): the default, its tolerance,
  fixed steps with leapfrog, and solvers for fields.
- [How to summarize an orbit](summarize-an-orbit.md): the pericenter, apocenter,
  eccentricity, maximum height and period, and how the sampling sets their
  accuracy.
- [How to compute variational equations and Lyapunov exponents](variational-equations.md):
  the state-transition matrix, deviation vectors, and the Lyapunov spectrum.
- [How to save and differentiate a fixed-step orbit](fixed-step-orbit-hessians.md):
  `ScanAdjoint`, saving every k-th step with `saveat=`, and Hessians with
  respect to the initial conditions.
- [How to choose Leapfrog's steps adaptively](adaptive-leapfrog.md): an error
  tolerance in place of a fixed step, when it beats a fixed step, saving between
  steps, and batches of orbits.

## N-body

- [How to run an N-body integration](run-an-n-body-integration.md): massive
  particles and tracers, alone or in a background potential, and how to check
  the time step.
- [How to evolve rigid bodies with dynamical friction](evolve-rigid-bodies-with-dynamical-friction.md):
  galaxies such as the Milky Way and the LMC as rigid potentials, with the
  coupling, the Coulomb logarithm, the velocity dispersion and a mass that
  changes with time.
- [How to follow the LMC in a moving Milky Way](follow-the-lmc-in-a-moving-milky-way.md):
  move the bodies' potentials along their solved paths with `moving_potential`,
  and integrate a tracer in them, in the frame of the paths or centred on the
  Milky Way.

## Distribution functions

- [How to choose an anisotropy model](choose-an-anisotropy-model.md): the
  anisotropy models for the spherical Jeans equation, their limits, your own,
  and whether a distribution function exists.

## Interoperability

- [How to load an EXP expansion](load-an-exp-expansion.md): a spherical or disk
  basis-function expansion from EXP as a galax potential, with its units and
  snapshot times.
- [How to convert potentials to and from gala and galpy](convert-potentials.md):
  pass a galax potential to gala or galpy and back with
  `gp.io.convert_potential`, check it at a point, and see what does not convert.
- [How to put a prior on any parameter](put-a-prior-on-any-parameter.md):
  numpyro priors on parameters of a potential, its time-dependent parts, its
  constants, a transformed potential, or a potential inside another object.
- [How to use an orbit in a likelihood](use-an-orbit-in-a-likelihood.md):
  correct gradients, rejecting failed solves, fixed steps, and running several
  chains.

## Not yet written

- How to solve a density for its potential.
- How to place and rotate a potential with transforms.
- How to choose the solve options for streams, once the `galax.streams` guides
  are written.
- How to follow clusters in a moving Milky Way.
- How to compute actions and angles.
- How to fit Jeans model parameters with gradients.
