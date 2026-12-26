# Functions of a potential

These functions take a potential and a position, or a phase-space point, and
return a quantity: the potential, its gradient, density, Hessian and so on. The
functions of a position accept raw arrays, `unxt` quantities and `coordinax`
vectors; `potential_energy` and `total_energy` take a phase-space point. The
methods of a potential call these functions.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`potential`][galax.potential.potential] | Compute the potential energy at the given position(s). |
| [`gradient`][galax.potential.gradient] | Compute the gradient of the potential at the given position(s). |
| `galax.potential.laplacian` | |
| [`density`][galax.potential.density] | Compute the density at the given position(s). |
| [`hessian`][galax.potential.hessian] | Compute the hessian of the potential at the given position(s). |
| [`acceleration`][galax.potential.acceleration] | Compute the acceleration due to the potential at the given position(s). |
| `galax.potential.tidal_tensor` | |
| [`local_circular_velocity`][galax.potential.local_circular_velocity] | Estimate the circular velocity at the given position. |
| [`spherical_mass_enclosed`][galax.potential.spherical_mass_enclosed] | Compute the mass enclosed within a spherical shell, assuming spherical symmetry. |
| `galax.potential.potential_energy` | |
| `galax.potential.total_energy` | |
| [`dpotential_dr`][galax.potential.dpotential_dr] | Compute the radial derivative of the potential at the given position(s). |
| [`d2potential_dr2`][galax.potential.d2potential_dr2] | Compute the second radial derivative of the potential. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
