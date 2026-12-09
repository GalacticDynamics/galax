r"""Plummer potential.

The Plummer model is spherical, with a constant-density core and a finite total
mass. The density is flat inside the scale radius ``r_s`` and falls as
:math:`r^{-5}` far outside it. The parameter ``m_tot`` is the total mass.

The density is

.. math::

    \rho(r) = \frac{3 m_{\mathrm{tot}}}{4 \pi r_s^3}
    \left(1 + \frac{r^2}{r_s^2}\right)^{-5/2},

where :math:`r` is the distance from the centre. The full expressions, limits
and references are in :class:`~galax.potential.PlummerPotential`.

.. rubric:: Functions

.. list-table::
    :widths: 45 55

    * - :class:`~galax.potential.PlummerPotential`
      - the potential class, with parameters ``m_tot``, ``r_s``
    * - :class:`~galax.potential.PlummerDensity`
      - the density class, with the same parameters as the potential class
    * - ``potential(p, r)``, ``density(p, r)``, ``laplacian(p, r)``
      - the potential, the density and the Laplacian of the potential
    * - ``mass_enclosed(p, r)``
      - the mass inside radius ``r``
    * - ``dpotential_dr(p, r)``, ``d2potential_dr2(p, r)``
      - the first and second radial derivatives of the potential
    * - ``gradient(p, xyz)``, ``hessian(p, xyz)``
      - the gradient, shape ``(3,)``, and the Hessian, shape ``(3, 3)``

.. rubric:: Units and shapes

The functions take bare arrays in the unit system of the potential, and
``pot.params(t)`` returns the dictionary ``p`` in that system, ``G`` included.
They evaluate one point at a time, so ``r`` is a scalar and ``xyz`` has shape
``(3,)``; use ``jax.vmap`` to evaluate many points. The page
`kernel module contract`__ describes the contract, the units, the rule at the
origin and the float32 limits.

__ https://galax.readthedocs.io/en/latest/reference/potential/kernel-contract/

.. rubric:: References

Plummer (1911) introduced the density law to fit observations of globular
clusters. The reference list is in the docstring of
:class:`~galax.potential.PlummerPotential`.
"""

__all__ = [
    "PlummerPotential",
    "PlummerDensity",
    "d2potential_dr2",
    "density",
    "dpotential_dr",
    "gradient",
    "hessian",
    "laplacian",
    "mass_enclosed",
    "potential",
]

from ._src.builtin.plummer import (
    PlummerDensity,
    PlummerPotential,
    d2potential_dr2,
    density,
    dpotential_dr,
    gradient,
    hessian,
    laplacian,
    mass_enclosed,
    potential,
)
