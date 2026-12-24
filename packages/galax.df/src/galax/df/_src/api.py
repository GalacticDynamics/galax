"""The abstract functions of `galax.df`, with their docstrings.

The models register their methods with `plum.dispatch` in their own modules.
"""

__all__ = ["beta", "log_jeans_factor"]

from typing import TYPE_CHECKING, Any

from plum import dispatch

if TYPE_CHECKING:
    from .anisotropy import AbstractAnisotropy


@dispatch.abstract
def beta(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the anisotropy $\beta(r)$ of `model` at radius `r`.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc"))
    >>> gdf.anisotropy.beta(model, u.Q([1.0, 2.0, 4.0], "kpc"))
    Array([0.2, 0.5, 0.8], dtype=float64)

    """


@dispatch.abstract
def log_jeans_factor(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the log of the Jeans integrating factor of `model` at radius `r`.

    $g(r) = \exp \int 2 \beta(r) / r \, dr$, so that the spherical Jeans
    equation reads $d(g \nu \sigma_r^2)/dr = -g \nu \, d\Phi/dr$. $\ln g$ is
    defined up to an additive constant, which depends on the model (and, for
    `Constant`, on the length unit), so only its differences are meaningful.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    For `OsipkovMerritt`, $g(r) = r^2 + r_a^2$:

    >>> import jax.numpy as jnp
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(2.0)
    >>> lng = gdf.anisotropy.log_jeans_factor(model, jnp.array([1.0, 2.0]))
    >>> jnp.exp(lng[1] - lng[0])
    Array(1.6, dtype=float64)

    """
