"""Sormani et al. (2022): the Milky Way's bar."""

__all__ = ["doi_10_1093_mnrasl_slac046"]

import functools as ft
import math

from collections.abc import Callable
from typing import Any, Final

import quaxed.numpy as jnp
import unxt as u

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.builtin.multipole_profile import MultipoleProfilePotential
from galax.potential._src.composite import CompositePotential
from galax.potential._src.symmetry import Symmetry
from galax.potential._src.utils import ustrip_float

# exp(80) is finite in float32. A cut this large already makes the density 0.
_MAX_LOG_CUT: Final = 80.0


def _log_sech(x: gt.Sz0, /) -> gt.Sz0:
    """Log of ``sech`` that does not overflow at large ``|x|``."""
    out: gt.Sz0 = math.log(2.0) - jnp.logaddexp(x, -x)
    return out


# Every parameter is dimensionless except these.
_DIMENSION = {
    "rho0": "mass density",
    **dict.fromkeys(
        ("x0", "y0", "z0", "r_cut", "x_c", "y_c", "r_out", "r_in"), "length"
    ),
}


def _abs_pow(x: gt.Sz0, p: gt.Sz0, /) -> gt.Sz0:
    """``|x| ** p`` for ``p > 0``, with a finite gradient at ``x = 0``.

    For ``p < 1`` the slope of the power is infinite at 0, so the gradient with
    respect to ``p``, and to the length that ``x`` is divided by, is NaN at the
    quadrature nodes that lie on an axis.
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
    r"""Log of the X-shaped bar's density, Eq. 2 of Sormani et al. (2022).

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

    ``p`` holds the 13 parameters (``rho0``, ``x0``, ``y0``, ``z0``, ``c_par``,
    ``c_perp``, ``m_sech``, ``r_cut``, ``alpha``, ``c``, ``n``, ``x_c``,
    ``y_c``) as bare arrays in one unit system. In the paper's notation,
    :math:`\rho_0, x_0, y_0, z_0` are :math:`\rho_1, x_1, y_1, z_1` of the first
    component, and ``m_sech`` is :math:`m`. The long axis is along :math:`x`, and
    the density is symmetric under :math:`x \to -x`, :math:`y \to -y` and
    :math:`z \to -z`. ``t`` is ignored.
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
    r"""Log of the cylindrically cut bar's density, Eq. 6 of Sormani et al. (2022).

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
    ``r_in``. ``p`` holds the 10 parameters (``rho0``, ``x0``, ``y0``, ``z0``,
    ``c_perp``, ``n``, ``r_out``, ``n_out``, ``r_in``, ``n_in``) as bare arrays
    in one unit system. In the paper's notation, :math:`\rho_0, x_0, y_0, z_0`,
    :math:`c_\perp, n` and :math:`R_\mathrm{out}, n_\mathrm{out},
    R_\mathrm{in}, n_\mathrm{in}` are :math:`\rho_i, x_i, y_i, z_i`,
    :math:`c_{\perp,i}, n_i` and :math:`R_{i,\mathrm{out}}, n_{i,\mathrm{out}},
    R_{i,\mathrm{in}}, n_{i,\mathrm{in}}` of one component, :math:`i = 2` or
    :math:`3`. The long axis is along :math:`x`, and the density is symmetric
    under :math:`x \to -x`, :math:`y \to -y` and :math:`z \to -z`. ``t`` is
    ignored.
    """
    del t
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    R = jnp.hypot(x, y)
    a = (_abs_pow(x / p["x0"], p["c_perp"]) + _abs_pow(y / p["y0"], p["c_perp"])) ** (
        1 / p["c_perp"]
    )
    # At R = 0 the cut is at its cap, so the density is 0.
    cut = _cut(R / p["r_out"], p["n_out"]) + _cut(p["r_in"] / R, p["n_in"])
    out: gt.BBtSz0 = jnp.log(p["rho0"]) - a ** p["n"] - cut + 2 * _log_sech(z / p["z0"])
    return out


_R_MIN: Final = u.Q(1e-2, "kpc")
_R_MAX: Final = u.Q(100.0, "kpc")


def _expand(
    log_density: Callable[..., Any], values: dict[str, Any], **kw: Any
) -> MultipoleProfilePotential:
    """Strip ``values`` (``name: value``) and expand the density.

    ``kw`` is what `MultipoleProfilePotential.from_density` takes after the radii:
    ``n_r``, ``l_max``, ``n_theta``, ``n_phi``, ``units`` and ``constants``.
    """
    usys = u.unitsystem(kw["units"])
    p = {
        k: ustrip_float(usys[_DIMENSION.get(k, "dimensionless")], v)
        for k, v in values.items()
    }
    out: MultipoleProfilePotential = MultipoleProfilePotential.from_density(
        log_rho=ft.partial(log_density, p),
        r_min=_R_MIN,
        r_max=_R_MAX,
        symmetry=Symmetry.PLANE_REFLECTION,
        **kw,
    )
    return out


_KPC: Final = "kpc"
_RHO: Final = "Msun/kpc3"

# Table 1, at the precision of the authors' own implementation (Agama's
# ``py/example_mw_bar_potential.py``), which rounds to every entry of the table.
_BAR_1: Final = {  # Eq. 2
    "rho0": u.Q(3.16273226e09, _RHO),
    "x0": u.Q(4.90209137e-01, _KPC),
    "y0": u.Q(3.92017253e-01, _KPC),
    "z0": u.Q(2.29482096e-01, _KPC),
    "c_par": 1.99110223e00,
    "c_perp": 2.23179266e00,
    "m_sech": 8.73227940e-01,
    "r_cut": u.Q(4.36983774e00, _KPC),
    "alpha": 6.25670015e-01,
    "c": 1.34152138e00,
    "n": 1.94025114e00,
    "x_c": u.Q(7.50504078e-01, _KPC),
    "y_c": u.Q(4.68875471e-01, _KPC),
}
_BAR_2: Final = {  # Eq. 6, i = 2
    "rho0": u.Q(4.95381575e08, _RHO),
    "x0": u.Q(5.36363324e00, _KPC),
    "y0": u.Q(9.58522229e-01, _KPC),
    "z0": u.Q(6.10542494e-01, _KPC),
    "n": 3.05125124e00,
    "c_perp": 9.69645220e-01,
    "r_out": u.Q(3.19043585e00, _KPC),
    "r_in": u.Q(5.58255674e-01, _KPC),
    "n_out": 1.67310332e01,
    "n_in": 3.19575493e00,
}
_LONG_BAR: Final = {  # Eq. 6, i = 3
    "rho0": u.Q(1.74304936e13, _RHO),
    "x0": u.Q(4.77961423e-01, _KPC),
    "y0": u.Q(2.66853061e-01, _KPC),
    "z0": u.Q(2.51516920e-01, _KPC),
    "n": 9.80136710e-01,
    "c_perp": 1.87882599e00,
    "r_out": u.Q(2.20415408e00, _KPC),
    "r_in": u.Q(7.60708626e00, _KPC),
    "n_out": -2.72907665e01,
    "n_in": 1.62966434e00,
}

_M_TOT: Final = u.Q(1.8252e10, "Msun")
"""Total mass of the three components, by direct integration."""


def doi_10_1093_mnrasl_slac046(
    m_tot: Any = _M_TOT,
    /,
    *,
    l_max: int = 24,
    n_r: int = 128,
    n_theta: int = 96,
    n_phi: int = 128,
    units: Any,
    constants: Any = default_constants,
) -> CompositePotential:
    r"""Milky Way bar of Sormani et al. (2022).

    An analytic fit to the stellar density of the made-to-measure bar of
    Portail et al. (2017), and the bar of the Milky Way potential of Hunter et
    al. (2024). The density is the sum of the three barred components of
    Sormani et al. (2022, Eqs. 2-8), with the parameters of their Table 1. In
    their words the first two together are the X-shaped boxy bar and the third
    is the long bar. Their axisymmetric disc (Eq. 9) is not part of the bar and
    is not included.

    The paper gives the density and no closed-form potential: its potential is
    the one Agama computes from the density. Here each component is a multipole
    expansion of its own density, Eq. 2 for the first component and Eq. 6 for
    the second and for the long bar, made with
    `galax.potential.MultipoleProfilePotential.from_density`, keeping the
    even-:math:`l`, even-:math:`m` modes of `galax.potential.Symmetry.PLANE_REFLECTION`.
    The result is a `galax.potential.CompositePotential` of them, with keys
    ``"bar_1"``, ``"bar_2"`` and ``"long_bar"``. The bar is static and its long
    axis is along :math:`x`. To orient it, wrap the result in a
    `galax.potential.TransformedPotential` with a rotation.

    **Mass.** The parameters give component masses of 1.277, 0.333 and 0.215
    :math:`\times 10^{10}\,M_\odot`, which round to the paper's 1.28, 0.33 and
    0.22, and :math:`1.825 \times 10^{10}\,M_\odot` in total. The paper quotes
    only the component masses, which sum to 1.83
    :math:`\times 10^{10}\,M_\odot`. The rounded Table 1 values give 1.274, 0.337
    and 0.217. The default ``m_tot`` of 1.8252 :math:`\times 10^{10}\,M_\odot` is
    the integral of the three densities with the parameters of Agama's example,
    and ``m_tot`` rescales all three densities by the same factor so that they
    total ``m_tot``.

    Parameters
    ----------
    m_tot : Quantity['mass'], optional
        Total mass of the bar (default 1.8252e10 Msun). May be a `jax.jit`
        argument or be differentiated through.
    l_max, n_r, n_theta, n_phi : int, optional
        Order, radial knots and angular nodes of each expansion (defaults 24,
        128, 96 and 128). The thin long bar sets them: even for the monopole,
        galax's default angular rule for ``l_max = 4`` has 10 x 18 nodes and
        gets the total mass about 8% short (the long bar alone is about 75% short),
        where these get it to within 3e-4.
        At the four long-bar points of the force test, the in-plane force at
        ``l_max = 24`` is within 1% of direct summation of the density and the
        total force is within 6%. At 200 random points over the long bar (x
        from 0.3 to 8.5 kpc, :math:`|y| < 1.6` kpc, :math:`|z| < 0.9` kpc) the
        in-plane error was below 1% and the total error below 5%, mostly from
        the vertical force. The total error is largest on a thin ridge near
        x = 4 to 4.4 kpc, :math:`|y| < 0.25` kpc, z = 0.1 to 0.2 kpc, where
        the series rings: 48 points there reached 5.8%, with the in-plane
        error still below 1%. The direct summation changed by less than
        1.5e-3 when its grid spacing was halved or its box enlarged.
        ``l_max = 16`` is less accurate there and builds in about the same
        time, because the angular rule sets the cost. Outside the bar the
        expansion converges quickly.
    units : AbstractUnitSystem
        Unit system.
    constants : Mapping, optional
        Physical constants (default from `default_constants`).

    Notes
    -----
    The expansion's own density, the Laplacian of the potential, is close to
    the analytic one from 0.03 to 2 kpc. At the origin itself the first
    component's density is about 2.7 times too large and the Laplacian is NaN;
    from 1e-6 kpc outward the density is within 3%. Around the thin long bar
    it rings, by tens of percent at these ``l_max``. The components'
    ``density`` is only meaningful between 0.01 and 100 kpc.

    The three expansions at the default ``l_max = 24`` take under a minute to
    build, and the first gradient takes under 20 s more to compile.

    With ``jax_enable_x64`` off, ``units="galactic"`` works in float32, but
    ``units="si"`` gives NaN. Use 64-bit floats for SI units.

    References
    ----------
    - Sormani, M. C., Gerhard, O., Portail, M., Vasiliev, E., & Clarke, J.
      2022, MNRAS, 514, L1,
      `doi:10.1093/mnrasl/slac046 <https://doi.org/10.1093/mnrasl/slac046>`_,
      `arXiv:2204.13114 <https://arxiv.org/abs/2204.13114>`_.
    - Portail, M., Gerhard, O., Wegg, C., & Ness, M. 2017, MNRAS, 465, 1621,
      `doi:10.1093/mnras/stw2819 <https://doi.org/10.1093/mnras/stw2819>`_.
    - Hunter, G. H., Sormani, M. C., Beckmann, J. P., et al. 2024, A&A, 692,
      A216,
      `doi:10.1051/0004-6361/202450000 <https://doi.org/10.1051/0004-6361/202450000>`_,
      `arXiv:2403.18000 <https://arxiv.org/abs/2403.18000>`_.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    A coarse build keeps the example fast; the defaults are much finer.

    >>> bar = gp.papers.doi_10_1093_mnrasl_slac046(
    ...     l_max=2, n_r=16, n_theta=16, n_phi=16, units="galactic")
    >>> list(bar)
    ['bar_1', 'bar_2', 'long_bar']

    The potential is deeper along the bar's long axis, x, than along y:

    >>> t = u.Q(0, "Gyr")
    >>> x, y = u.Q([3.0, 0, 0], "kpc"), u.Q([0, 3.0, 0], "kpc")
    >>> bool(bar.potential(x, t) < bar.potential(y, t))
    True

    ``m_tot`` rescales it:

    >>> heavy = gp.papers.doi_10_1093_mnrasl_slac046(
    ...     u.Q(2e10, "Msun"), l_max=2, n_r=16, n_theta=16, n_phi=16,
    ...     units="galactic")
    """
    scale = u.ustrip("Msun", m_tot) / u.ustrip("Msun", _M_TOT)
    kw = {
        "l_max": l_max,
        "n_r": n_r,
        "n_theta": n_theta,
        "n_phi": n_phi,
        "units": units,
        "constants": constants,
    }

    def scaled(p: dict[str, Any]) -> dict[str, Any]:
        return {**p, "rho0": p["rho0"] * scale}

    return CompositePotential(
        bar_1=_expand(_x_shaped_log_density, scaled(_BAR_1), **kw),
        bar_2=_expand(_cut_bar_log_density, scaled(_BAR_2), **kw),
        long_bar=_expand(_cut_bar_log_density, scaled(_LONG_BAR), **kw),
    )
