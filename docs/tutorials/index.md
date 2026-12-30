---
description: Lessons that walk you through galax from the start.
---

# Tutorials

Each tutorial is a lesson that starts from nothing and ends with something you
have run and seen work. Follow its steps in order.

If you already know what you want to do and need the steps for it, the
[how-to guides](../how-to/index.md) are quicker. If you want the details of a
function or class, look in the [reference](../reference/index.md).

1. [Your first orbit](first-orbit.md): build a Milky Way potential and integrate
   the orbit of a star near the Sun.
2. [A Milky Way model from a disk, a bulge and a halo](a-first-potential.md):
   build a galaxy model from three potentials, evaluate it at the Sun, and plot
   its rotation curve and density.
3. [Orbits in an NFW halo](orbits-in-an-nfw-halo.md): build a dark-matter halo,
   integrate an orbit in it, then a thousand orbits in one call.
4. [An orbit in a rotating bar](an-orbit-in-a-rotating-bar.md): give a Milky Way
   model a rotating bar and follow a star that goes around with it.
5. [Integrating fields](integrate-a-field.md): integrate any vector field
   $dy/dt = f(t, y)$, from exponential decay to an orbit.
6. [The density of a Milky Way model](density-of-a-potential.md): take the mass
   density of a potential and evaluate it near the Sun.
7. [A star cluster in its host's tide](star-cluster-in-a-tide.md): run a star in
   a cluster's own frame under its host's tide, and check it against the full
   calculation.
8. [Orbits around a flattened galaxy, with its far field](orbits-with-a-far-field.md):
   replace a galaxy's stars by their far field, see where it works, and
   integrate orbits in it.
9. [Build your own parameter](build-your-own-parameter.md): give a halo a mass
   that grows, first with a function and then with a class of your own, and
   watch a star's orbit shrink in it.
10. [The orbit of Draco](the-orbit-of-draco.md): integrate the orbit of a Milky
    Way satellite galaxy from its measured position and velocity, and see how
    its measurement errors spread the orbit's pericenter, apocenter and
    eccentricity.
11. [The velocity dispersion of a tracer in a halo](velocity-dispersion-of-a-tracer.md):
    compute the radial velocity dispersion of a halo and of the stars in it with
    the spherical Jeans equation, and the dispersion of the stars that a
    telescope would measure.
12. [The orbits of Kepler-444 and the Sun](the-orbits-of-kepler-444-and-the-sun.md):
    integrate the orbit of a star from Gaia data next to the Sun's, and compare
    them with the orbits of 100 nearby stars.
13. [A potential from tables on an (R, z) grid](tabulate-a-potential.md):
    tabulate a disk, check it against the closed form, and add a bar.
14. [Fit a potential with numpyro](fit-a-potential-with-numpyro.md): fit the
    mass and scale radius of a halo to the orbits of two stars, and draw orbits
    from the posterior.

## Not yet written

We are porting
[gala's tutorials](https://gala.adrian.pw/en/latest/tutorials.html) to `galax`,
one at a time. These are still to come; the one on EXP is not from gala:

- The orbit from [An orbit in a rotating bar](an-orbit-in-a-rotating-bar.md),
  integrated in the rotating frame, which turns with the bar, from the first
  half of gala's "Integrating orbits in a barred galaxy potential", once `galax`
  can integrate orbits in a rotating frame.
- A first stellar stream, from gala's mock-stream tutorials, once the
  `galax.streams` guides are written.
- The circular restricted three-body problem, once `galax` can integrate orbits
  in a rotating frame.
- A potential from a density, with spherical splines and with SCF, once `galax`
  has spherical-spline potentials and SCF coefficients from a density function.
- Orbits in an EXP run whose centre moves, with
  [`galax.interop.expcode`](../reference/api/interop/expcode/index.md).
- Diffusion of orbits and the phase spiral, once `galax` has stochastic
  integration.
