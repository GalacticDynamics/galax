---
description: Background on how galax works and why.
---

# Explanation

These pages explain how `galax` works and why it is built the way it is. For
steps to follow, see the [how-to guides](../how-to/index.md); for the API, see
the [reference](../reference/index.md).

- [Precision](precision.md): how `galax` follows the dtype of its inputs, and
  when float32 is not enough.
- [Densities and potentials](mass-models.md): why `galax` has densities as well
  as potentials, and why the two share a base class.

## Not yet written

- Potential parameters as callables of time.
- The limits of the variational equations and Lyapunov exponents.
- The multipole expansion and where it differs from Agama.
- Solvers: how a density, a force law and a solver give a potential, once
  solvers land.
- Transforms and symmetry.
- Stream solve options.
- Action-angle methods.
- How the Milky Way models were fit, for `MilkyWayPotential` and
  `MilkyWayPotential2022`.
- What an orbit holds, once `galax` computes pericenters, apocenters and
  eccentricities.
- The conventions `galax` follows.
- Hamiltonians in rotating reference frames, once `galax` can integrate orbits
  in them.
