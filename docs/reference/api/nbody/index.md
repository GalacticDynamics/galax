---
description:
  galax.nbody, N-body dynamics of point masses and of rigid bodies with
  dynamical friction.
---

# galax.nbody

`galax.nbody` holds N-body dynamics. `NBodyField` gives the forces on softened
point masses and massless tracers, with direct-summation and Barnes–Hut tree
force backends. A `RigidBodyField` moves the centres of a few rigid potentials,
such as the Milky Way and the LMC, under each other's gravity, with
Chandrasekhar dynamical friction, and `moving_potential` moves their potentials
along the solved paths. Among the galax packages it depends on
`galax.integrate`, `galax.orbits` and `galax.potential`. `galax.dynamics.nbody`
re-exports its names.

## Reference

- [Rigid bodies with dynamical friction](rigid-body-field.md): `RigidBodyField`,
  `ChandrasekharFriction` and `moving_potential`.

## Tutorials, guides and background

- How-to:
  [how to run an N-body integration](../../../how-to/run-an-n-body-integration.md),
  [how to evolve rigid bodies with dynamical friction](../../../how-to/evolve-rigid-bodies-with-dynamical-friction.md)
  and
  [how to follow the LMC in a moving Milky Way](../../../how-to/follow-the-lmc-in-a-moving-milky-way.md).

## Not yet written

- Reference pages for the rest of `galax.nbody`, such as `NBodyField`, `System`,
  `evolve`, the force backends, the softening kernels and the gradient policies.
