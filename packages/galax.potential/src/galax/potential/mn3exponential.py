r"""MN3 disk potential, an exponential vertical profile.

The sum of three Miyamoto-Nagai disk potentials that approximates the potential
of an exponential disk with an exponential vertical profile (Smith et al. 2015).
The masses, the scale lengths and the thickness of the three components are
fitted functions of `h_z / h_R`. `positive_density` chooses between a density
that is positive everywhere for a thin disk (checked up to
`h_z / h_R = 0.5`) and a better fit out to 7 or 8 disk scale lengths.
The full description and the reference are in
`galax.potential.MN3ExponentialPotential`.

**Functions**

- `galax.potential.MN3ExponentialPotential`: the potential class, with
  parameters `m_tot`, `h_R`, `h_z` and the static `positive_density`
- `potential(p, xyz, *, positive_density=False)`,
  `density(p, xyz, *, positive_density=False)`: the potential and the density
- `laplacian(p, xyz, *, positive_density=False)`: the Laplacian of the
  potential, which is $4 \pi G$ times the density
- `gradient(p, xyz, *, positive_density=False)`,
  `hessian(p, xyz, *, positive_density=False)`: the gradient, shape `(3,)`, and
  the Hessian, shape `(3, 3)`, by automatic differentiation of `potential`

**Units and shapes**

The functions take bare arrays in the unit system of the potential, and
`pot.params(t)` returns the dictionary `p` in that system, `G` included. They
evaluate one point at a time, so `xyz` has shape `(3,)`; use `jax.vmap` to
evaluate many points. The [kernel module
contract](../../potential/kernel-contract.md) describes the contract, the units,
the rule at the origin and the float32 limits. `positive_density` is a
keyword-only static argument of `jax.jit`.
"""

__all__ = [
    "MN3ExponentialPotential",
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

from ._src.builtin.mn3exponential import (
    MN3ExponentialPotential,
    density,
    gradient,
    hessian,
    laplacian,
    potential,
)
