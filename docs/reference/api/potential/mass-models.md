---
description:
  The base classes of potentials and densities, and symmetry in space and time,
  in galax.potential.
---

# Mass models and densities

Potentials and densities in `galax.potential` share the base class
`AbstractMassModel`. This page lists that base, the abstract potential and
density classes built on it, two ways to turn a potential into a density, and
`SpatialSymmetry` and `TimeSymmetry`, which both kinds of model declare.
Subclass `AbstractDensity` or `AbstractSinglePotential` to write your own model.

`DensityOf` is a class that wraps any potential and reads its density.
`density_of` is a function: for a built-in potential paired with a density
class, such as `NFWPotential` with `NFWDensity`, it returns that class with the
same parameters, and for any other potential it returns a `DensityOf`.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`AbstractMassModel`][galax.potential.AbstractMassModel] | Abstract base class for potentials and densities, f(x, t). |
| [`AbstractDensity`][galax.potential.AbstractDensity] | Abstract base class for mass densities. |
| [`AbstractSingleDensity`][galax.potential.AbstractSingleDensity] | Abstract base class for densities with parameters. |
| `galax.potential.AbstractPotential` | |
| [`AbstractSinglePotential`][galax.potential.AbstractSinglePotential] | Abstract base class for all potential objects. |
| [`AbstractCompositePotential`][galax.potential.AbstractCompositePotential] | Base class for composite potentials. |
| [`DensityOf`][galax.potential.DensityOf] | The density of a potential, read from the potential's own ``_density``. |
| [`density_of`][galax.potential.density_of] | Return the density of a potential, as its paired density class if any. |
| [`SpatialSymmetry`][galax.potential.SpatialSymmetry] | The symmetry a potential or density asserts about itself. |
| [`TimeSymmetry`][galax.potential.TimeSymmetry] | The symmetry in time a potential or density asserts about itself. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
