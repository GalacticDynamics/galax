---
description:
  galax.df, equilibrium models of tracers in a galaxy potential, with Jeans
  moments, distribution functions and anisotropy models.
---

# galax.df

`galax.df` holds equilibrium models of a population of stars in a potential. A
[`SphericalTracer`](SphericalTracer.md) describes the stars by their density and
velocity anisotropy, and each quantity has one function. Among the galax
packages it depends only on `galax.coordinates` and `galax.potential`, and
`galax.dynamics` installs it without re-exporting its names.

## The stars

| Name                                    | Description                                                           |
| --------------------------------------- | --------------------------------------------------------------------- |
| [`SphericalTracer`](SphericalTracer.md) | A spherical population of stars: its density and velocity anisotropy. |
| [Anisotropy models](anisotropy.md)      | `galax.df.anisotropy`, models of the velocity anisotropy $\beta(r)$.  |

## Velocity dispersions

These functions take the potential and then the stars. The type of the second
argument picks the method: a tracer uses the Jeans equation, and a distribution
function its own integrals over velocity. The table shows which types each
function takes.

| Name                                                                  | Description                                    | Tracer | DF  |
| --------------------------------------------------------------------- | ---------------------------------------------- | ------ | --- |
| [`radial_velocity_dispersion`](radial_velocity_dispersion.md)         | $\sigma_r$ at a radius.                        | yes    | yes |
| [`tangential_velocity_dispersion`](tangential_velocity_dispersion.md) | $\sigma_\theta = \sigma_\phi$ at a radius.     | yes    | yes |
| [`projected_velocity_dispersion`](projected_velocity_dispersion.md)   | $\sigma_{\rm los}$ at a projected radius.      | yes    | no  |
| [`aperture_velocity_dispersion`](aperture_velocity_dispersion.md)     | $\sigma_{\rm los}$ inside a circular aperture. | yes    | no  |

## Distribution functions

A [`CuddefordProblem`](CuddefordProblem.md) states which distribution function
(DF) of a tracer you want, and [`solve`](solve.md) finds it with a method, which
is [`Eddington`](Eddington.md). A DF does not store its potential, so the
functions take both, and [`check_potential`](check_potential.md) checks that the
two belong together.

| Name                                                | Description                                                       |
| --------------------------------------------------- | ----------------------------------------------------------------- |
| [`CuddefordProblem`](CuddefordProblem.md)           | The problem of finding an isotropic or other Cuddeford (1991) DF. |
| [`solve`](solve.md)                                 | The distribution function that solves the problem.                |
| [`Eddington`](Eddington.md)                         | Eddington inversion, a method for `solve`.                        |
| [`distribution_function`](distribution_function.md) | The distribution function $f$ at points in phase space.           |
| [`density`](density.md)                             | The density $\nu = \int f \, d^3v$.                               |
| [`check_potential`](check_potential.md)             | Raise an error if a DF was made for another potential.            |
| [`SphericalDF`](SphericalDF.md)                     | A tabulated constant, Osipkov-Merritt or Cuddeford DF.            |
| [`AbstractSphericalDF`](AbstractSphericalDF.md)     | Base class of the DFs $f(E, L)$ of spherical systems.             |
| [`AbstractDF`](AbstractDF.md)                       | Base class of the DFs.                                            |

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

- How to fit Jeans model parameters with gradients.
