r"""Triaxial NFW potential after Vogelsberger et al. (2008).

The NFW potential evaluated at the radius $\tilde{r} = (r_a + r)\, r_e /
(r_a + r_e)$, where $r_e = \sqrt{x^2 + y^2/q_1^2 + z^2/q_2^2}$ with
$q_2^2 = 3 - q_1^2$, $r_a = a_r r_s$ and $r$ is the spherical
radius. The isopotential surfaces are ellipsoids inside $r_a$ and near
spheres outside it. The density is $\nabla^2 \Phi / (4 \pi G)$ of this
expression, found by automatic differentiation. Evaluate it away from the
origin, where the Hessian and the Laplacian are set by the floor of the square
root. The full expressions are in
`galax.potential.Vogelsberger08TriaxialNFWPotential`.

This is not the paper's parametrization (arXiv:0711.1105 v1, Eqs. 35-36): the
paper has axes $(a, b, c)$ with $a^2 + b^2 + c^2 = 3$ and a free scale $r_a$,
and its example takes $r_a = r_s$. Here $a = 1$, $b = q_1$, $c = q_2$ with
$q_2^2 = 3 - q_1^2$ and $r_a = a_r r_s$, so $a^2 + b^2 + c^2 = 4$ here, not 3,
and the paper's sphere $q_1 = q_2 = 1$ cannot be reached. The default `q1 = 1`
gives $q_2 = \sqrt{2}$, so the default is not spherical.

**Functions**

- `galax.potential.Vogelsberger08TriaxialNFWPotential`: the potential class,
  with parameters `m`, `r_s`, `q1`, `a_r`
- `potential(p, xyz)`, `density(p, xyz)`: the potential and the density, the
  latter by automatic differentiation
- `laplacian(p, xyz)`: the Laplacian of the potential, the trace of its Hessian
- `gradient(p, xyz)`, `hessian(p, xyz)`: the gradient, shape `(3,)`, and the
  Hessian, shape `(3, 3)`, by automatic differentiation of `potential`

**Units and shapes**

The functions take bare arrays in the unit system of the potential, and
`pot.params(t)` returns the dictionary `p` in that system, `G` included. They
evaluate one point at a time, so `xyz` has shape `(3,)`; use `jax.vmap` to
evaluate many points. The [kernel module
contract](../../potential/kernel-contract.md) describes the contract, the units,
the rule at the origin and the float32 limits.
"""

__all__ = [
    "Vogelsberger08TriaxialNFWPotential",
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

from ._src.builtin.nfw.vogelsberger08 import (
    Vogelsberger08TriaxialNFWPotential,
    density,
    gradient,
    hessian,
    laplacian,
    potential,
)
