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

## Potentials

- [How to give a potential time-dependent parameters](time-dependent-parameters.md):
  constants, functions, tables, and your own parameter classes.
- [How to call a potential's functions in `jax.jit` and `jax.vmap`](call-potential-functions.md):
  the plain functions of a potential, on bare arrays.

## Orbits

- [How to compute variational equations and Lyapunov exponents](variational-equations.md):
  the state-transition matrix, deviation vectors, and the Lyapunov spectrum.

## Not yet written

- How to choose a solver for orbits and fields.
- How to combine potentials.
- How to define your own potential, as functions first and then a class that
  calls them.
- How to run an N-body integration.
- How to solve a density for its potential, once densities and solvers land.
- How to place and rotate a potential with transforms.
- How to choose the solve options for orbits and streams, once `galax.streams`
  lands.
- How to compute actions and angles.
