---
description:
  galax.df, equilibrium models of tracers in a galaxy potential, with Jeans
  moments, distribution functions and anisotropy models.
---

# galax.df

`galax.df` holds equilibrium models of a tracer population in a potential. It
gives the radial, line-of-sight and aperture velocity dispersions of a spherical
tracer from the Jeans equation, with constant or radially varying velocity
anisotropy, and the distribution function of a spherical tracer by Eddington
inversion. Each method has its own public module. Among the galax packages it
depends only on `galax.coordinates` and `galax.potential`, and `galax.dynamics`
installs it without re-exporting its names.

## Distribution functions

A distribution function (DF) is an object, and these functions take it with the
potential it lives in. A DF does not store its potential, so
[`eddington.check_potential`](eddington/check_potential.md) checks that the two
belong together.

| Name                                                                  | Description                                                         |
| --------------------------------------------------------------------- | ------------------------------------------------------------------- |
| [`distribution_function`](distribution_function.md)                   | The distribution function $f$ at points in phase space.             |
| [`density`](density.md)                                               | The density $\nu = \int f \, d^3v$.                                 |
| [`radial_velocity_dispersion`](radial_velocity_dispersion.md)         | $\sigma_r$ of a spherical distribution function.                    |
| [`tangential_velocity_dispersion`](tangential_velocity_dispersion.md) | $\sigma_\theta = \sigma_\phi$ of a spherical distribution function. |
| [`SphericalDF`](SphericalDF.md)                                       | A tabulated constant, Osipkov-Merritt or Cuddeford DF.              |
| [`AbstractSphericalDF`](AbstractSphericalDF.md)                       | Base class of the DFs $f(E, L)$ of spherical systems.               |
| [`AbstractDF`](AbstractDF.md)                                         | Base class of the DFs.                                              |

## Modules

- [Spherical Jeans equation](spherical-jeans.md): `galax.df.spherical_jeans`,
  velocity moments of a tracer in a spherical potential.
- [Eddington inversion](eddington.md): `galax.df.eddington`, the distribution
  function of a tracer with a given density and anisotropy.
- [Anisotropy models](anisotropy.md): `galax.df.anisotropy`, the velocity
  anisotropy $\beta(r)$. The inversion takes `Constant`, `OsipkovMerritt` and
  `Cuddeford`.

## Tutorials, guides and background

- Tutorial:
  [the velocity dispersion of a tracer in a halo](../../../tutorials/velocity-dispersion-of-a-tracer.md).
- How-to:
  [how to choose an anisotropy model](../../../how-to/choose-an-anisotropy-model.md).
- Explanation:
  [the spherical Jeans equation](../../../explanation/spherical-jeans-equation.md),
  which anisotropies a tracer can have, its convergence condition and its
  accuracy limits.
- Explanation:
  [Jeans models and distribution functions](../../../explanation/jeans-models-and-distribution-functions.md),
  when to use which.

## Not yet written

- How to use a tracer density that differs from the potential's own.
- How to fit Jeans model parameters with gradients.
