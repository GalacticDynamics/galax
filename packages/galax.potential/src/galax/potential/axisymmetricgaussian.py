r"""Axisymmetric Gaussian potential.

The axisymmetric Gaussian model is a flattened (oblate) or elongated (prolate)
mass distribution of finite total mass, with a density that is a Gaussian in
the spheroidal radius :math:`\xi`. The parameter ``m_tot`` is the total mass,
``r_s`` the width along :math:`x` and :math:`y`, and ``q2`` the axis ratio
:math:`z / R`. The density is finite and positive everywhere. The potential has
no closed form and is a one-dimensional integral.

The density is

.. math::

    \rho(R, z) = \rho_0 \exp\left(-\frac{\xi^2}{2 r_s^2}\right),
    \qquad \rho_0 = \frac{m_{\mathrm{tot}}}{q_2 (2 \pi)^{3/2} r_s^3},

where :math:`\xi^2 = R^2 + z^2 / q_2^2`. The full expressions, limits and
references are in :class:`~galax.potential.AxisymmetricGaussianPotential`.

.. rubric:: Functions

.. list-table::
    :widths: 45 55

    * - :class:`~galax.potential.AxisymmetricGaussianPotential`
      - the potential class, with parameters ``m_tot``, ``r_s``, ``q2``
    * - ``potential(p, xyz, *, integration_order=50, adaptive_nodes=False)``
      - the potential, by Gauss-Legendre quadrature of order ``integration_order``;
        ``adaptive_nodes=True`` keeps it accurate far out, at a cost
    * - ``density(p, xyz)``, ``laplacian(p, xyz)``
      - the density and the Laplacian of the potential, ``4 pi G`` times the density
    * - ``rho0_of_m(p)``
      - the central density from the mass parameter
    * - ``gradient(p, xyz)``, ``hessian(p, xyz)``
      - the gradient, shape ``(3,)``, and the Hessian, shape ``(3, 3)``,
        by automatic differentiation of ``potential``

``gradient`` and ``hessian`` also take the keyword-only ``integration_order``
and ``adaptive_nodes``.

.. rubric:: Units and shapes

The functions take bare arrays in the unit system of the potential, and
``pot.params(t)`` returns the dictionary ``p`` in that system, ``G`` included.
They evaluate one point at a time, so ``xyz`` has shape ``(3,)``; use
``jax.vmap`` to evaluate many points. The page `kernel module contract`__
describes the contract, the units and the float32 limits. The order of the
quadrature and ``adaptive_nodes`` are keyword-only static arguments, so they are
not traced by ``jax.jit``.

__ https://galax.readthedocs.io/en/latest/reference/potential/kernel-contract/

.. rubric:: References

Chandrasekhar (1969) and Merritt & Fridman (1996) give the integral for the
potential. The reference list is in the docstring of
:class:`~galax.potential.AxisymmetricGaussianPotential`.
"""

__all__ = [
    "AxisymmetricGaussianPotential",
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
    "rho0_of_m",
]

from ._src.builtin.gaussian.axisymmetric import (
    AxisymmetricGaussianPotential,
    density,
    gradient,
    hessian,
    laplacian,
    potential,
    rho0_of_m,
)
