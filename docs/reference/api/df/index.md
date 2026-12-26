---
description:
  galax.df, equilibrium models of tracers in a galaxy potential, with Jeans
  moments and anisotropy models.
---

# galax.df

`galax.df` holds equilibrium models of a tracer population in a potential. It
gives the radial, line-of-sight and aperture velocity dispersions of a spherical
tracer from the Jeans equation, with constant or radially varying velocity
anisotropy. Each method has its own public module. Among the galax packages it
depends only on `galax.coordinates` and `galax.potential`, and `galax.dynamics`
installs it without re-exporting its names.

## Reference

- [Spherical Jeans equation](spherical-jeans.md): `galax.df.spherical_jeans`,
  velocity moments of a tracer in a spherical potential.
- [Anisotropy models](anisotropy.md): `galax.df.anisotropy`, the velocity
  anisotropy $\beta(r)$ that the Jeans equation takes.

## Tutorials, guides and background

- Tutorial:
  [the velocity dispersion of a tracer in a halo](../../../tutorials/velocity-dispersion-of-a-tracer.md).
- How-to:
  [how to choose an anisotropy model](../../../how-to/choose-an-anisotropy-model.md).
- Explanation:
  [the spherical Jeans equation](../../../explanation/spherical-jeans-equation.md),
  which anisotropies a tracer can have, its convergence condition and its
  accuracy limits.

## Not yet written

- How to use a tracer density that differs from the potential's own.
- How to fit Jeans model parameters with gradients.
