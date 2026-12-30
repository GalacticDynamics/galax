# Composites and transforms

Most of these mass models are made from others: sums of potentials, and
potentials and densities moved, rotated or reshaped by a transform. The
exception is `UniformAccelerationPotential`, the fictitious force of a frame
that accelerates, such as a frame centred on a moving body.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`CompositePotential`][galax.potential.CompositePotential] | Composite Potential. |
| [`AbstractTransformed`][galax.potential.AbstractTransformed] | A mass model moved by a coordinate operator, ``f(x, t) = f_base(F_t^-1(t, x))``. |
| [`AbstractTransformedPotential`][galax.potential.AbstractTransformedPotential] | ABC for transformations of a potential. |
| [`TransformedPotential`][galax.potential.TransformedPotential] | A potential moved by a coordinate operator. |
| [`TransformedDensity`][galax.potential.TransformedDensity] | A density moved by a coordinate operator. |
| [`TranslatedPotential`][galax.potential.TranslatedPotential] | Translate a potential along the x, y, and z axes. |
| [`UniformAccelerationPotential`][galax.potential.UniformAccelerationPotential] | A spatially uniform acceleration. |
| [`ScaledPotential`][galax.potential.ScaledPotential] | A potential multiplied by a dimensionless function of time. |
| [`FlattenedInThePotential`][galax.potential.FlattenedInThePotential] | Flattening in the Potential (not density). |
| [`TriaxialInThePotential`][galax.potential.TriaxialInThePotential] | Triaxiality in the Potential (not density). |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
