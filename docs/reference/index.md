---
description: Technical description of the galax API.
---

# Reference

This section describes `galax` as it is: the contracts, the tables, and the API.
It does not teach; for that, see the [tutorials](../tutorials/index.md).

## Orbits

- [Orbit summaries](api/orbits/summaries.md): `pericenter`, `apocenter`, `zmax`,
  `eccentricity` and `estimate_period`, with the `AbstractOrbit` methods that
  call them. The rest of `galax.orbits` has no page yet.

## Potentials

- [Kernel module contract](potential/kernel-contract.md): the plain-function
  modules next to each potential class.
- [Potentials from papers](potential/papers.md): `galax.potential.papers`.
- [Mass models and densities](api/potential/mass-models.md):
  `AbstractMassModel`, `AbstractDensity`, `DensityOf` and `Symmetry`.
- Potential kernel modules, one page each:
  [`harmonicoscillator`](api/potential/harmonicoscillator.md),
  [`henonheiles`](api/potential/henonheiles.md),
  [`lmj09logarithmic`](api/potential/lmj09logarithmic.md),
  [`logarithmic`](api/potential/logarithmic.md),
  [`mn3exponential`](api/potential/mn3exponential.md),
  [`mn3sech2`](api/potential/mn3sech2.md), [`null`](api/potential/null.md),
  [`triaxialhernquist`](api/potential/triaxialhernquist.md) and
  [`vogelsberger08triaxialnfw`](api/potential/vogelsberger08triaxialnfw.md). The
  other kernel modules get theirs when `galax.potential` moves to Markdown
  docstrings.

## General

- [Glossary](glossary.md): terms used in the documentation.

## Not yet written

The API reference is generated from the docstrings, one page per public module.
It is added package by package, as each package's docstrings move from reST to
Markdown: `galax.coordinates`, `galax.fields`, `galax.interop.astropy`,
`galax.interop.galpy` and `galax.interop.matplotlib` first, then `galax.nbody`,
`galax.interop.gala`, `galax.orbits` (all but its summaries),
`galax.actionangle`, `galax.dynamics`, and `galax.potential`.
