---
description: Technical description of the galax API.
---

# Reference

This section describes `galax` as it is: the contracts, the tables, and the API.
It does not teach; for that, see the [tutorials](../tutorials/index.md).

## Distribution functions

- [`galax.df`](api/df/index.md): the package hub.
- [Spherical Jeans equation](api/df/spherical-jeans.md):
  `galax.df.spherical_jeans`, velocity moments from the spherical Jeans
  equation.
- [Anisotropy models](api/df/anisotropy.md): `galax.df.anisotropy`, the velocity
  anisotropy models the Jeans equation takes.

## Orbits

- [Orbit summaries](api/orbits/summaries.md): `pericenter`, `apocenter`, `zmax`,
  `eccentricity` and `estimate_period`, with the `AbstractOrbit` methods that
  call them.
- [Dynamical friction](api/orbits/dynamical-friction.md):
  `galax.orbits.dynamical_friction`, Chandrasekhar's formula with its Coulomb
  logarithms and a velocity dispersion. The rest of `galax.orbits` has no page
  yet.

## Potentials

- [Kernel module contract](potential/kernel-contract.md): the plain-function
  modules next to each potential class.
- [Potentials from papers](potential/papers.md): `galax.potential.papers`.
- [Mass models and densities](api/potential/mass-models.md):
  `AbstractMassModel`, `AbstractDensity`, `DensityOf`, `SpatialSymmetry` and
  `TimeSymmetry`.
- [Operators](api/potential/ops.md): `galax.potential.ops`, with a page for
  [`FarField`](api/potential/ops/FarField.md).
- Potential kernel modules, one page each:
  [`harmonicoscillator`](api/potential/harmonicoscillator.md),
  [`henonheiles`](api/potential/henonheiles.md),
  [`lmj09logarithmic`](api/potential/lmj09logarithmic.md),
  [`logarithmic`](api/potential/logarithmic.md),
  [`mn3exponential`](api/potential/mn3exponential.md),
  [`mn3sech2`](api/potential/mn3sech2.md), [`null`](api/potential/null.md) and
  [`triaxialhernquist`](api/potential/triaxialhernquist.md). The other kernel
  modules get theirs when `galax.potential` moves to Markdown docstrings.

## General

- [Glossary](glossary.md): terms used in the documentation.

## Not yet written

The API reference is generated from the docstrings, one page per public module.
It is added package by package, as each package's docstrings move from reST to
Markdown: `galax.coordinates`, `galax.fields`, `galax.interop.astropy`,
`galax.interop.galpy` and `galax.interop.matplotlib` first, then `galax.nbody`,
`galax.streams`, `galax.interop.gala`, `galax.orbits` (all but its summaries and
dynamical friction), `galax.actionangle`, `galax.dynamics`, `galax.potential`,
and `galax.interop.expcode`.
