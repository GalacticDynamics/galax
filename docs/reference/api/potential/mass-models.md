---
description:
  The base class of potentials and densities, densities, and symmetry in space
  and time, in galax.potential.
---

# Mass models and densities

Potentials and densities in `galax.potential` share the base class
`AbstractMassModel`. This page describes that base, the density classes,
`SpatialSymmetry` and `TimeSymmetry`, which both kinds of model declare.

<!-- prettier-ignore-start -->
::: galax.potential.AbstractMassModel
    options:
      show_root_heading: true

::: galax.potential.AbstractDensity
    options:
      show_root_heading: true
      inherited_members: true
      members:
        - density
        - _density

::: galax.potential.DensityOf
    options:
      show_root_heading: true
      members:
        - potential
        - units
        - spatial_symmetry
        - time_symmetry

::: galax.potential.SpatialSymmetry
    options:
      show_root_heading: true

::: galax.potential.TimeSymmetry
    options:
      show_root_heading: true
<!-- prettier-ignore-end -->
