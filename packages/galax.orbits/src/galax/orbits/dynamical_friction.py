r"""Dynamical friction on a satellite moving through a host.

Plain functions for Chandrasekhar's dynamical friction and its ingredients. They
know nothing about bodies, fields or potentials, so any model of a satellite
and its host can call them.

**Functions**

- `chandrasekhar(dv, *, mass, density, sigma, coulomb_log, G)`: the friction
  acceleration, shape `(3,)`
- Coulomb logarithms of the separation `r`: `log_ratio(r, b_min)` and
  `sqrt_log_ratio(r, b_min)`. A constant Coulomb logarithm needs no function.
- `jethwa2016_b_min(r_s)`: the minimum impact parameter of Jethwa et al. (2016)
- `zentner_bullock2003_sigma(r, r_s, v_max)`: the velocity dispersion of an NFW
  halo from Zentner & Bullock (2003)

**Units and shapes**

The functions take bare arrays in one consistent unit system, except
`jethwa2016_b_min`, whose coefficients assume kpc. They evaluate one point at a
time, so `r` is a scalar and `dv` has shape `(3,)`; use `jax.vmap` to evaluate
many points.

**References**

- Chandrasekhar S., 1943, ApJ, 97, 255
- Correa Magnus L., Vasiliev E., 2022, MNRAS, 511, 2610 (arXiv:2110.00018)
- Jethwa P., Erkal D., Belokurov V., 2016, MNRAS, 461, 2212 (arXiv:1603.04420)
- Vasiliev E., 2024, MNRAS, 527, 437 (arXiv:2306.04837)
- Zentner A. R., Bullock J. S., 2003, ApJ, 598, 49 (arXiv:astro-ph/0304292)
"""

__all__ = [
    "chandrasekhar",
    "jethwa2016_b_min",
    "log_ratio",
    "sqrt_log_ratio",
    "zentner_bullock2003_sigma",
]

from ._src.dynamical_friction import (
    chandrasekhar,
    jethwa2016_b_min,
    log_ratio,
    sqrt_log_ratio,
    zentner_bullock2003_sigma,
)
