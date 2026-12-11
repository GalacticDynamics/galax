r"""Henon-Heiles potential.

The potential is a harmonic term plus a cubic term in $x$ and $y$,
divided by the square of a timescale $t_s$,

$$
\Phi = \frac{1}{t_s^2} \left[ \frac{1}{2} (x^2 + y^2)
       + \lambda (x^2 y - y^3 / 3) \right],
$$

where $\lambda$ is `coeff`. It does not depend on $z$. The
Laplacian is $2 / t_s^2$ and the density is that divided by $4 \pi
G$, both uniform in space.

**Functions**

- `galax.potential.HenonHeilesPotential`: the potential class, with parameters
  `coeff`, `timescale`
- `potential(p, xyz)`, `density(p, xyz)`: the potential and the density
- `laplacian(p, xyz)`: the Laplacian of the potential, which is $4 \pi G$ times
  the density
- `gradient(p, xyz)`, `hessian(p, xyz)`: the gradient, shape `(3,)`, and the
  Hessian, shape `(3, 3)`, by automatic differentiation of `potential`

**Units and shapes**

The functions take bare arrays in the unit system of the potential, and
`pot.params(t)` returns the dictionary `p` in that system, `G` included. They
evaluate one point at a time, so `xyz` has shape `(3,)`; use `jax.vmap` to
evaluate many points. The [kernel module
contract](../../potential/kernel-contract.md) describes the contract, the units,
the rule at the origin and the float32 limits.

The full expressions are in `galax.potential.HenonHeilesPotential`.
"""

__all__ = [
    "HenonHeilesPotential",
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

from ._src.builtin.henonheiles import (
    HenonHeilesPotential,
    density,
    gradient,
    hessian,
    laplacian,
    potential,
)
