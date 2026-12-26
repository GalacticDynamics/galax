r"""Uniform acceleration.

The potential is $\Phi = -\mathbf{a}(t) \cdot \mathbf{x}$, so every point
accelerates by the same vector `a`. The density and the Laplacian are
zero.

**Functions**

- `galax.potential.UniformAccelerationPotential`: the potential class, with
  parameter `a`
- `potential(p, xyz)`, `density(p, xyz)`, `laplacian(p, xyz)`: the potential,
  and the density and Laplacian, which are zero
- `gradient(p, xyz)`, `hessian(p, xyz)`: the gradient, shape `(3,)`, which is
  $-\mathbf{a}$, and the Hessian, shape `(3, 3)`, which is zero, by automatic
  differentiation of `potential`

**Units and shapes**

The functions take bare arrays in the unit system of the potential, and
`pot.params(t)` returns the dictionary `p` in that system. They evaluate one
point at a time, so `xyz` has shape `(3,)`; use `jax.vmap` to evaluate many
points. The [kernel module contract](../../potential/kernel-contract.md)
describes the contract, the units, the rule at the origin and the float32
limits.
"""

__all__ = [
    "UniformAccelerationPotential",
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

from ._src.builtin.uniformacceleration import (
    UniformAccelerationPotential,
    density,
    gradient,
    hessian,
    laplacian,
    potential,
)
