---
description:
  RigidBodyField, ChandrasekharFriction and moving_potential in galax.nbody, for
  rigid galaxies whose centres move under each other's gravity with dynamical
  friction.
---

# Rigid bodies with dynamical friction

`RigidBodyField` moves the centres of a few rigid potentials under each other's
gravity, and you choose which body feels which. Other forces go in its `forces`.
`ChandrasekharFriction` is one of them: it adds dynamical friction on one body
from another, built on
[`galax.orbits.dynamical_friction`](../orbits/dynamical-friction.md). The state
is two `(N, 3)` arrays, so `galax.orbits.OrbitSolver` integrates it, and the
field jits, vmaps and differentiates. The
[how-to](../../../how-to/evolve-rigid-bodies-with-dynamical-friction.md) shows
how to choose the coupling, the Coulomb logarithm and the velocity dispersion,
and how to add your own force. `moving_potential` turns the solved paths into a
potential whose bodies move along them, as in
[how to follow the LMC in a moving Milky Way](../../../how-to/follow-the-lmc-in-a-moving-milky-way.md).

::: galax.nbody.RigidBodyField

::: galax.nbody.ChandrasekharFriction

::: galax.nbody.moving_potential
