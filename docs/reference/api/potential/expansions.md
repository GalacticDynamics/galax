# Expansions

These potentials are built from series: multipole expansions inside a radius,
outside it, or both, multipole expansions of a density, self-consistent-field
(SCF) expansions, and spherical and cylindrical basis expansions, with the
functions that build them.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| `galax.potential.AbstractMultipolePotential` | |
| `galax.potential.MultipoleInnerPotential` | |
| `galax.potential.MultipoleOuterPotential` | |
| `galax.potential.MultipolePotential` | |
| `galax.potential.AbstractMultipoleProfilePotential` | |
| `galax.potential.MultipoleProfilePotential` | |
| [`SCFPotential`][galax.potential.SCFPotential] | Self-Consistent Field (SCF) basis function expansion potential. |
| `galax.potential.SphericalBasisPotential` | |
| [`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential] | Azimuthal-harmonic expansion whose meridional basis is tabulated. |
| `galax.potential.AbstractSphericalHarmonicExpansionPotential` | |
| `galax.potential.AbstractRadialBasisExpansionPotential` | |
| [`multipole_profile.build_expansion`][galax.potential.multipole_profile.build_expansion] | Project, solve, and fit — the whole build in one jitted call. |
| `galax.potential.multipole_profile.expansion_density` | |
| `galax.potential.multipole_profile.expansion_potential` | |
| [`scf.compute_coeffs_discrete`][galax.potential.scf.compute_coeffs_discrete] | Compute SCF coefficients from samples of a density distribution. |
| [`scf.phi_nl`][galax.potential.scf.phi_nl] | Radial potential expansion terms. |
| [`scf.rho_nl`][galax.potential.scf.rho_nl] | Radial density expansion terms. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
