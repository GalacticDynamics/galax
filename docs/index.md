---
description: galax is a JAX library for galactic dynamics.
---

# galax

Galactic Dynamics is the study of the formation, history, and evolution of
galaxies using the _orbits_ of objects — numerically-integrated trajectories of
stars, dark matter particles, star clusters, or galaxies themselves.

`galax` is a Python package that aims to provide efficient tools for performing
common tasks needed in Galactic Dynamics research. This library is written in
JAX, a Python library for high-performance automatic differentiation and
numerical computation. Common operations include gravitational potential and
force evaluations, [orbit integrations](tutorials/first-orbit.md), and
[chaos indicators for nonlinear dynamics](how-to/variational-equations.md).
`galax` uses [unxt](https://unxt.readthedocs.io) for quantities with units and
[coordinax](https://coordinax.readthedocs.io) for coordinates.

This package is being actively developed in
[a public repository on GitHub](https://github.com/GalacticDynamics/galax), and
we are always looking for new contributors! No contribution is too small, so if
you have any trouble with this code, find a typo, or have requests for new
content (tutorials or features), please
[open an issue on GitHub](https://github.com/GalacticDynamics/galax/issues).

## Where to go

The documentation has four parts, each for a different need.

- **[Tutorials](tutorials/index.md)** are lessons. Start with
  [your first orbit](tutorials/first-orbit.md) if you are new to `galax`.
- **[How-to guides](how-to/index.md)** are recipes for a task you already have
  in mind, such as [installing galax](how-to/install.md) or giving a potential
  [time-dependent parameters](how-to/time-dependent-parameters.md).
- **[Explanation](explanation/index.md)** is background: why `galax` works the
  way it does.
- **[Reference](reference/index.md)** describes the API, for looking things up.

[About](about/index.md) has the contributor guides, the citation, and the
authors.
