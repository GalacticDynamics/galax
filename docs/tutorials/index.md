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
2. [Integrating fields](integrate-a-field.md): integrate any vector field
   $dy/dt = f(t, y)$, from exponential decay to an orbit.

If you are interested in contributing a tutorial, or requesting a tutorial about
material that is not covered here, please
[open an issue on GitHub](https://github.com/GalacticDynamics/galax/issues).

## Not yet written

We are porting
[gala's tutorials](https://gala.adrian.pw/en/latest/tutorials.html) to `galax`,
one at a time. These are still to come:

- Orbits in an NFW halo, from gala's "Integrating and plotting an orbit in an
  NFW potential".
- An orbit in a rotating bar, from gala's "Integrating orbits in a barred galaxy
  potential".
- The orbit of the Milky Way satellite galaxy Draco from its measurement errors,
  and the orbit of the star Kepler-444 next to the Sun's. Draco needs the
  pericenter, apocenter and eccentricity of an orbit, and Kepler-444 needs the
  eccentricity and the greatest height above the disk; `galax` computes none of
  these yet.
- A first stellar stream, from gala's mock-stream tutorials, once
  `galax.streams` lands.
- The circular restricted three-body problem, once `galax` can integrate orbits
  in a rotating frame.
- A potential from a density, with spherical splines and with SCF, once
  densities and solvers land.
- Diffusion of orbits and the phase spiral, once `galax` has stochastic
  integration.
