---
description:
  Choose integration_order for the Gaussian potentials, and check it on your own
  model.
---

# How to choose the quadrature order of a Gaussian potential

`TriaxialGaussianPotential` and `AxisymmetricGaussianPotential` have no closed
form. They evaluate their potential by Gauss-Legendre quadrature of order
`integration_order`, 50 by default. A lower order is faster. A strongly
flattened model needs a higher order to reach float64 accuracy.

```pycon
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Look up the order

The table gives, for each order, the largest relative error of the potential,
gradient and Hessian in float64 that we measured from $10^{-3}$ to $10^4\,r_s$,
rounded up, against the closed form or a 40-digit mpmath integral. The first
error column is for the spherical model and axis ratios of (0.5, 0.3), and the
second for (0.2, 0.1). The errors are test tolerances at $10^{-3}$, $0.1$ and
$10^4\,r_s$. The time is that of the potential, the gradient and the Hessian on
one CPU core in float64, as a multiple of that of the plain order-50 rule of
earlier versions, rounded up from measurements on a busy machine. The operation
counts come from XLA and are the steadier comparison. The
[kernel module contract](../reference/potential/kernel-contract.md#quadrature-order)
says more about how they were measured.

| `integration_order` | error, spherical and (0.5, 0.3) | error, (0.2, 0.1) | time        | operations    |
| ------------------- | ------------------------------- | ----------------- | ----------- | ------------- |
| 10                  | 6e-3                            | 0.3               | 0.5, 1, 0.5 | 0.4, 0.3, 0.3 |
| 20                  | 7e-7                            | 4e-2              | 1, 1.5, 1   | 0.7, 0.6, 0.5 |
| 30                  | 1e-10                           | 4e-3              | 1, 2.5, 1   | 1.0, 0.8, 0.8 |
| 40                  | 3e-14                           | 3e-4              | 1.5, 1.5, 1 | 1.4, 1.6, 1.3 |
| 50 (default)        | 3e-14                           | 2e-5              | 3, 2, 1.5   | 1.7, 1.9, 1.6 |
| 64                  | 3e-14                           | 3e-7              | 2.5, 2, 2   | 2.2, 2.4, 2.0 |
| 80                  | 3e-14                           | 3e-9              | 2.5, 2, 2   | 2.8, 3.0, 2.5 |
| 100                 | 1e-13                           | 2e-11             | 3, 3, 2.5   | 3.5, 3.8, 3.1 |

For a model no flatter than (0.5, 0.3), order 30 gives 1e-10 at about the cost
of the old rule, and order 40 reaches round-off. For a model as flat as (0.2,
0.1) the error is largest inside about $0.1\,r_s$, and order 100 is needed for
2e-11. The axisymmetric model is the triaxial one with $q_1 = 1$, so the same
table applies to it.

## Set the order

`integration_order` is a field of the class. It is static: each new value
compiles the functions again.

```pycon
>>> def halo(order):
...     return gp.TriaxialGaussianPotential(
...         m_tot=u.Q(1e11, "Msun"),
...         r_s=u.Q(1.0, "kpc"),
...         q1=0.2,
...         q2=0.1,
...         integration_order=order,
...         units="galactic",
...     )
...
```

The plain functions in `galax.potential.triaxialgaussian` and
`galax.potential.axisymmetricgaussian` take it as the keyword-only argument
`integration_order`.

## Check the order on your own model

Your model may have other axis ratios, or you may care about other radii than
those in the table. Compare the order you chose with a higher one at the points
that matter to you. Here the Hessian of the flattened model about $0.06\,r_s$
from the centre is compared with order 128:

```pycon
>>> x = u.Q([0.05, 0.03, 0.01], "kpc")
>>> t = u.Q(0.0, "Myr")
>>> ref = halo(128).hessian(x, t)
>>> def error(order):
...     diff = halo(order).hessian(x, t) - ref
...     return float(jnp.max(jnp.abs(diff)) / jnp.max(jnp.abs(ref)))
...
>>> error(50) < 2e-5
True
>>> error(100) < 2e-11
True
```

Order 50 is off by about 1e-5 here, and order 100 by about 1e-11, as the table
says for this flattening.

## See also

- The notes of `TriaxialGaussianPotential` have the same table.
- `TriaxialNFWPotential` uses a different rule, with `integration_order` nodes
  on each of 13 panels. Its table is in the
  [kernel module contract](../reference/potential/kernel-contract.md#quadrature-order)
  and in its notes.
