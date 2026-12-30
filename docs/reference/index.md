---
description: Technical description of the galax API.
---

# Reference

This section describes `galax` as it is: the contracts, the tables, and the API.
It does not teach; for that, see the [tutorials](../tutorials/index.md).

## Distribution functions

- [`galax.df`](api/df/index.md): the package hub.
- [`SphericalTracer`](api/df/SphericalTracer.md): a population of stars, which
  the velocity dispersions take.
- [`CuddefordProblem`](api/df/CuddefordProblem.md): states which distribution
  function of a tracer you want, for `galax.df.solve`.
- [`Eddington`](api/df/Eddington.md): the method that solves it.
- [Anisotropy models](api/df/anisotropy.md): `galax.df.anisotropy`, the velocity
  anisotropy models.

## Orbits

- [Orbit summaries](api/orbits/summaries.md): `pericenter`, `apocenter`, `zmax`,
  `eccentricity` and `estimate_period`, with the `AbstractOrbit` methods that
  call them.
- [Dynamical friction](api/orbits/dynamical-friction.md):
  `galax.orbits.dynamical_friction`, Chandrasekhar's formula with its Coulomb
  logarithms and a velocity dispersion. The rest of `galax.orbits` has no page
  yet.

## N-body

- [`galax.nbody`](api/nbody/index.md): the package hub.
- [Rigid bodies with dynamical friction](api/nbody/rigid-body-field.md):
  `RigidBodyField`, `ChandrasekharFriction` and `moving_potential`. The rest of
  `galax.nbody` has no page yet.

## Fields and simulations

- [`galax.integrate`](api/integrate/index.md): fields, which are differential
  equations with units, the functions that solve them, and the plan of a
  simulation's stages.

## Interoperability

- [`galax.interop.expcode`](api/interop/expcode/index.md): load the
  basis-function expansions of the EXP N-body code.
- [`galax.interop.numpyro`](api/interop/numpyro/index.md): put numpyro priors on
  any parameter, and turn posterior draws back into galax objects.

## Potentials

- [`galax.potential`](api/potential/index.md): the hub, with links to every page
  about potentials and to the area pages, which link each object's page.
- [Kernel module contract](potential/kernel-contract.md): the plain-function
  modules next to each potential class.
- [Potentials from papers](potential/papers.md): `galax.potential.papers`.

## General

- [Glossary](glossary.md): terms used in the documentation.

## Not yet written

The API reference is generated from the docstrings, one page per public object.
It is added package by package, as each package's docstrings move from reST to
Markdown: `galax.coordinates`, `galax.interop.astropy`, `galax.interop.galpy`
and `galax.interop.matplotlib` first, then `galax.nbody` (all but
`RigidBodyField` and `ChandrasekharFriction`), `galax.streams`,
`galax.interop.gala`, `galax.orbits` (all but its summaries and dynamical
friction), `galax.actionangle` and `galax.dynamics`. `galax.potential` objects
get their pages as their docstrings move to Markdown; each area page of the
[hub](api/potential/index.md) lists which are still to come.
