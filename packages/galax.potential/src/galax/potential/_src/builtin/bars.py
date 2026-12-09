r"""Two analytic bar densities, as multipole expansions."""

__all__ = ["cylindrically_cut_bar", "x_shaped_bar"]

import functools as ft
import math

from collections.abc import Callable
from typing import Any, Final

import quaxed.numpy as jnp
import unxt as u

import galax.potential.custom_types as gt
from .multipole_profile import MultipoleProfilePotential
from galax.potential._src.base import default_constants
from galax.potential._src.symmetry import Symmetry
from galax.potential._src.utils import ustrip_float

DEFAULT_R_MIN: Final = u.Q(1e-2, "kpc")
DEFAULT_R_MAX: Final = u.Q(100.0, "kpc")

# exp(80) is finite in float32. A cut this large already makes the density 0.
_MAX_LOG_CUT: Final = 80.0


def _log_sech(x: gt.Sz0, /) -> gt.Sz0:
    """Log of ``sech`` that does not overflow at large ``|x|``."""
    out: gt.Sz0 = math.log(2.0) - jnp.logaddexp(x, -x)
    return out


def _abs_pow(x: gt.Sz0, p: gt.Sz0, /) -> gt.Sz0:
    """``|x| ** p`` for ``p > 0``, with a finite gradient at ``x = 0``.

    For ``p < 1`` the slope of the power is infinite at 0. The gradient with
    respect to ``p`` and to the length ``x`` is divided by is then NaN at the
    nodes of the quadrature that lie on an axis.
    """
    ax = jnp.abs(x)
    pos = ax > 0
    out: gt.Sz0 = jnp.where(pos, jnp.where(pos, ax, 1.0) ** p, 0.0)
    return out


def _cut(ratio: gt.Sz0, p: gt.Sz0, /) -> gt.Sz0:
    """``ratio ** p`` for ``ratio >= 0``, capped so it cannot overflow.

    The cap keeps the gradient finite in float32, where a large power of a small
    ratio is ``inf``. The density is ``exp(-cut)``, which is 0 at the cap.
    """
    out: gt.Sz0 = jnp.exp(jnp.minimum(p * jnp.log(ratio), _MAX_LOG_CUT))
    return out


def _x_shaped_log_density(
    p: dict[str, Any], xyz: gt.BBtSz3, t: gt.BBtSz0, /
) -> gt.BBtSz0:
    """Log of the X-shaped bar's density; see `x_shaped_bar`.

    ``p`` holds the arguments of `x_shaped_bar` as bare arrays in one unit
    system. ``t`` is ignored.
    """
    del t
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r2 = x**2 + y**2 + z**2
    a = (
        (_abs_pow(x / p["x0"], p["c_perp"]) + _abs_pow(y / p["y0"], p["c_perp"]))
        ** (p["c_par"] / p["c_perp"])
        + _abs_pow(z / p["z0"], p["c_par"])
    ) ** (1 / p["c_par"])
    a_p = jnp.hypot((x + p["c"] * z) / p["x_c"], y / p["y_c"])
    a_m = jnp.hypot((x - p["c"] * z) / p["x_c"], y / p["y_c"])
    out: gt.BBtSz0 = (
        jnp.log(p["rho0"])
        + _log_sech(a ** p["m_sech"])
        + jnp.log1p(
            p["alpha"] * (jnp.exp(-(a_p ** p["n"])) + jnp.exp(-(a_m ** p["n"])))
        )
        - r2 / p["r_cut"] ** 2
    )
    return out


def _cut_bar_log_density(
    p: dict[str, Any], xyz: gt.BBtSz3, t: gt.BBtSz0, /
) -> gt.BBtSz0:
    """Log of the cylindrically cut bar's density; see `cylindrically_cut_bar`.

    ``p`` holds the arguments of `cylindrically_cut_bar` as bare arrays in one
    unit system. ``t`` is ignored.
    """
    del t
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    R = jnp.hypot(x, y)
    a = (_abs_pow(x / p["x0"], p["c_perp"]) + _abs_pow(y / p["y0"], p["c_perp"])) ** (
        1 / p["c_perp"]
    )
    # At R = 0 the second cut is at its cap, so the density is 0.
    cut = _cut(R / p["r_out"], p["n_out"]) + _cut(p["r_in"] / R, p["n_in"])
    out: gt.BBtSz0 = jnp.log(p["rho0"]) - a ** p["n"] - cut + 2 * _log_sech(z / p["z0"])
    return out


def _expand(
    log_density: Callable[..., Any],
    values: dict[str, tuple[str, Any]],
    *,
    r_min: Any,
    r_max: Any,
    n_r: int,
    l_max: int,
    n_theta: int | None,
    n_phi: int | None,
    units: Any,
    constants: Any,
) -> MultipoleProfilePotential:
    """Strip ``values`` (``name: (dimension, value)``) and expand the density."""
    usys = u.unitsystem(units)
    p = {k: ustrip_float(usys, dim, v) for k, (dim, v) in values.items()}
    out: MultipoleProfilePotential = MultipoleProfilePotential.from_density(
        log_rho=ft.partial(log_density, p),
        r_min=ustrip_float(usys, "length", r_min),
        r_max=ustrip_float(usys, "length", r_max),
        n_r=n_r,
        l_max=l_max,
        n_theta=n_theta,
        n_phi=n_phi,
        symmetry=Symmetry.PLANE_REFLECTION,
        units=usys,
        constants=constants,
    )
    return out


def x_shaped_bar(
    *,
    rho0: Any,
    x0: Any,
    y0: Any,
    z0: Any,
    c_par: Any,
    c_perp: Any,
    m_sech: Any,
    r_cut: Any,
    alpha: Any,
    c: Any,
    n: Any,
    x_c: Any,
    y_c: Any,
    l_max: int = 12,
    n_r: int = 128,
    n_theta: int | None = None,
    n_phi: int | None = None,
    r_min: Any = DEFAULT_R_MIN,
    r_max: Any = DEFAULT_R_MAX,
    units: Any,
    constants: Any = default_constants,
) -> MultipoleProfilePotential:
    r"""Bar with an X-shaped bulge, as a multipole expansion.

    The density is that of Sormani et al. (2022, Eq. 2): a generalized
    ellipsoid, :math:`\mathrm{sech}(a^{m})`, with two lobes added in the
    :math:`(x, z)` plane that make the X, and a Gaussian cutoff in the
    spherical radius :math:`r`,

    .. math::

        \rho = \rho_0\,\mathrm{sech}\left(a^{m}\right)
               \left[1 + \alpha\left(e^{-a_+^n} + e^{-a_-^n}\right)\right]
               e^{-(r/r_\mathrm{cut})^2},

    with

    .. math::

        a = \left\{\left[\left(\frac{|x|}{x_0}\right)^{c_\perp}
            + \left(\frac{|y|}{y_0}\right)^{c_\perp}\right]^{c_\parallel/c_\perp}
            + \left(\frac{|z|}{z_0}\right)^{c_\parallel}\right\}^{1/c_\parallel},
        \qquad
        a_\pm = \sqrt{\left(\frac{x \pm c z}{x_c}\right)^2
                + \left(\frac{y}{y_c}\right)^2}.

    The bar's long axis is along :math:`x`. The density is symmetric under
    :math:`x \to -x`, :math:`y \to -y` and :math:`z \to -z`. ``alpha`` sets the
    strength of the X and ``c`` its slope in the :math:`(x, z)` plane. To
    orient the bar, wrap it in a `TransformedPotential` with a rotation.

    The potential has no closed form, so the density is expanded with
    `MultipoleProfilePotential.from_density`, keeping the even-:math:`l`,
    even-:math:`m` modes of `Symmetry.PLANE_REFLECTION`. The returned
    potential's ``density`` is the expansion's reconstructed density, which is
    consistent with its potential and only meaningful between ``r_min`` and
    ``r_max``.

    Parameters
    ----------
    rho0 : Quantity['mass density']
        Central amplitude :math:`\rho_0`.
    x0, y0, z0 : Quantity['length']
        Scale lengths along the three axes.
    c_par, c_perp : float
        Exponents of the generalized ellipsoid, in :math:`z` and in the
        :math:`(x, y)` plane.
    m_sech : float
        Exponent of the sech, :math:`m` above.
    r_cut : Quantity['length']
        Gaussian cutoff radius.
    alpha, c, n : float
        Strength of the X, its slope in the :math:`(x, z)` plane, and the
        exponent of its lobes.
    x_c, y_c : Quantity['length']
        Widths of the lobes along :math:`x` and :math:`y`.
    l_max : int, optional
        Maximum multipole order (default 12); only even orders are nonzero.
    n_r : int, optional
        Number of log-spaced radial knots (default 128).
    n_theta, n_phi : int, optional
        Angular quadrature nodes (default: the expansion's own rule for
        ``l_max``). A thin bar needs more than that rule gives, even for the
        monopole.
    r_min, r_max : Quantity['length'], optional
        Radial range of the expansion (default 0.01 to 100 kpc). Beyond
        ``r_max`` each mode continues as a power law, which is exact if the
        bar has no mass out there.
    units : AbstractUnitSystem
        Unit system.
    constants : Mapping, optional
        Physical constants (default from `default_constants`).

    Every argument except ``l_max``, ``n_r``, ``n_theta``, ``n_phi``, ``units``
    and ``constants`` may be a `jax.jit` argument; those set array shapes or
    are static.

    References
    ----------
    - Sormani, M. C., Gerhard, O., Portail, M., Vasiliev, E., & Clarke, J.
      2022, MNRAS, 514, L1,
      `arXiv:2204.13114 <https://arxiv.org/abs/2204.13114>`_.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> bar = gp.x_shaped_bar(
    ...     rho0=u.Q(1e9, "Msun/kpc3"), x0=u.Q(0.5, "kpc"), y0=u.Q(0.4, "kpc"),
    ...     z0=u.Q(0.25, "kpc"), c_par=2.0, c_perp=2.0, m_sech=1.0,
    ...     r_cut=u.Q(4.0, "kpc"), alpha=0.5, c=1.3, n=2.0,
    ...     x_c=u.Q(0.75, "kpc"), y_c=u.Q(0.5, "kpc"),
    ...     l_max=2, n_r=16, n_theta=16, n_phi=16, units="galactic")

    The potential is deeper along the bar's long axis than across it:

    >>> t = u.Q(0, "Gyr")
    >>> along = bar.potential(u.Q([2.0, 0, 0], "kpc"), t)
    >>> across = bar.potential(u.Q([0, 2.0, 0], "kpc"), t)
    >>> bool(along < across)
    True
    >>> bar.symmetry
    <Symmetry.PLANE_REFLECTION: 'plane_reflection'>
    """
    return _expand(
        _x_shaped_log_density,
        {
            "rho0": ("mass density", rho0),
            "x0": ("length", x0),
            "y0": ("length", y0),
            "z0": ("length", z0),
            "c_par": ("dimensionless", c_par),
            "c_perp": ("dimensionless", c_perp),
            "m_sech": ("dimensionless", m_sech),
            "r_cut": ("length", r_cut),
            "alpha": ("dimensionless", alpha),
            "c": ("dimensionless", c),
            "n": ("dimensionless", n),
            "x_c": ("length", x_c),
            "y_c": ("length", y_c),
        },
        r_min=r_min,
        r_max=r_max,
        n_r=n_r,
        l_max=l_max,
        n_theta=n_theta,
        n_phi=n_phi,
        units=units,
        constants=constants,
    )


def cylindrically_cut_bar(
    *,
    rho0: Any,
    x0: Any,
    y0: Any,
    z0: Any,
    c_perp: Any,
    n: Any,
    r_out: Any,
    n_out: Any,
    r_in: Any,
    n_in: Any,
    l_max: int = 12,
    n_r: int = 128,
    n_theta: int | None = None,
    n_phi: int | None = None,
    r_min: Any = DEFAULT_R_MIN,
    r_max: Any = DEFAULT_R_MAX,
    units: Any,
    constants: Any = default_constants,
) -> MultipoleProfilePotential:
    r"""Bar with cuts in the cylindrical radius, as a multipole expansion.

    The density is that of Sormani et al. (2022, Eq. 6): a bar with a
    generalized elliptical cross-section, a :math:`\mathrm{sech}^2` vertical
    profile, and two power-law cuts in the cylindrical radius :math:`R`,

    .. math::

        \rho = \rho_0\,e^{-a^n}\,\mathrm{sech}^2\left(\frac{z}{z_0}\right)
               e^{-(R/R_\mathrm{out})^{n_\mathrm{out}}}
               e^{-(R_\mathrm{in}/R)^{n_\mathrm{in}}},

    with

    .. math::

        a = \left[\left(\frac{|x|}{x_0}\right)^{c_\perp}
            + \left(\frac{|y|}{y_0}\right)^{c_\perp}\right]^{1/c_\perp},
        \qquad
        R = \sqrt{x^2 + y^2}.

    A positive ``n_out`` cuts the bar off outside ``r_out`` and a negative one
    cuts it off inside ``r_out``. A positive ``n_in`` cuts it off inside
    ``r_in``. The paper's long bar has a negative ``n_out``.

    The bar's long axis is along :math:`x`. The density is symmetric under
    :math:`x \to -x`, :math:`y \to -y` and :math:`z \to -z`. To orient the bar,
    wrap it in a `TransformedPotential` with a rotation.

    The potential has no closed form, so the density is expanded with
    `MultipoleProfilePotential.from_density`, keeping the even-:math:`l`,
    even-:math:`m` modes of `Symmetry.PLANE_REFLECTION`. The returned
    potential's ``density`` is the expansion's reconstructed density, which is
    consistent with its potential and only meaningful between ``r_min`` and
    ``r_max``.

    Parameters
    ----------
    rho0 : Quantity['mass density']
        Amplitude :math:`\rho_0`.
    x0, y0, z0 : Quantity['length']
        Scale lengths along the three axes.
    c_perp : float
        Exponent of the cross-section in the :math:`(x, y)` plane (2 is an
        ellipse).
    n : float
        Exponent of the radial decay :math:`e^{-a^n}`.
    r_out, r_in : Quantity['length']
        Radii of the two cuts, :math:`R_\mathrm{out}` and :math:`R_\mathrm{in}`.
    n_out, n_in : float
        Exponents of the two cuts.
    l_max : int, optional
        Maximum multipole order (default 12); only even orders are nonzero.
    n_r : int, optional
        Number of log-spaced radial knots (default 128).
    n_theta, n_phi : int, optional
        Angular quadrature nodes (default: the expansion's own rule for
        ``l_max``). A thin bar needs more than that rule gives, even for the
        monopole.
    r_min, r_max : Quantity['length'], optional
        Radial range of the expansion (default 0.01 to 100 kpc). Beyond
        ``r_max`` each mode continues as a power law, which is exact if the
        bar has no mass out there.
    units : AbstractUnitSystem
        Unit system.
    constants : Mapping, optional
        Physical constants (default from `default_constants`).

    Every argument except ``l_max``, ``n_r``, ``n_theta``, ``n_phi``, ``units``
    and ``constants`` may be a `jax.jit` argument; those set array shapes or
    are static.

    References
    ----------
    - Sormani, M. C., Gerhard, O., Portail, M., Vasiliev, E., & Clarke, J.
      2022, MNRAS, 514, L1,
      `arXiv:2204.13114 <https://arxiv.org/abs/2204.13114>`_.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> bar = gp.cylindrically_cut_bar(
    ...     rho0=u.Q(1e9, "Msun/kpc3"), x0=u.Q(2.0, "kpc"), y0=u.Q(0.5, "kpc"),
    ...     z0=u.Q(0.3, "kpc"), c_perp=2.0, n=2.0,
    ...     r_out=u.Q(4.0, "kpc"), n_out=8.0, r_in=u.Q(0.5, "kpc"), n_in=2.0,
    ...     l_max=2, n_r=16, n_theta=16, n_phi=16, units="galactic")

    The potential is deeper along the bar's long axis than across it:

    >>> t = u.Q(0, "Gyr")
    >>> along = bar.potential(u.Q([3.0, 0, 0], "kpc"), t)
    >>> across = bar.potential(u.Q([0, 3.0, 0], "kpc"), t)
    >>> bool(along < across)
    True
    >>> bar.symmetry
    <Symmetry.PLANE_REFLECTION: 'plane_reflection'>
    """
    return _expand(
        _cut_bar_log_density,
        {
            "rho0": ("mass density", rho0),
            "x0": ("length", x0),
            "y0": ("length", y0),
            "z0": ("length", z0),
            "c_perp": ("dimensionless", c_perp),
            "n": ("dimensionless", n),
            "r_out": ("length", r_out),
            "n_out": ("dimensionless", n_out),
            "r_in": ("length", r_in),
            "n_in": ("dimensionless", n_in),
        },
        r_min=r_min,
        r_max=r_max,
        n_r=n_r,
        l_max=l_max,
        n_theta=n_theta,
        n_phi=n_phi,
        units=units,
        constants=constants,
    )
