r"""Velocity anisotropy models for the Jeans equation.

The anisotropy $\beta(r) = 1 - (\sigma_\theta^2 + \sigma_\phi^2) / (2 \sigma_r^2)$
is 0 for isotropic orbits, 1 for purely radial orbits and negative for
tangentially biased orbits. Pass a model as `beta` to
`galax.df.spherical_jeans.radial_velocity_dispersion`.

**Models**

- `Constant(beta)`: $\beta(r) = \beta$
- `OsipkovMerritt(r_a)`: $\beta(r) = r^2 / (r^2 + r_a^2)$
- `Cuddeford(beta_0, r_a)`: $\beta(r) = (\beta_0 r_a^2 + r^2) / (r_a^2 + r^2)$
- `BaesVanHese(beta_0, beta_inf, r_a, delta)`:
  $\beta(r) = (\beta_0 + \beta_\infty x) / (1 + x)$ with $x = (r / r_a)^{2\delta}$

**Functions**

- `beta(model, r)`: the anisotropy $\beta(r)$
- `log_jeans_factor(model, r)`: $\ln g(r)$, with $g = \exp \int 2\beta / r \, dr$
"""

__all__ = [
    "AbstractAnisotropy",
    "BaesVanHese",
    "Constant",
    "Cuddeford",
    "OsipkovMerritt",
    "beta",
    "log_jeans_factor",
]

from ._src.anisotropy import (
    AbstractAnisotropy,
    BaesVanHese,
    Constant,
    Cuddeford,
    OsipkovMerritt,
)
from ._src.api import beta, log_jeans_factor
