r"""A flattened generalized-NFW halo."""

__all__ = ["flattened_gnfw_halo", "log_density"]

import functools as ft

from typing import Any, Final

import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .multipole_profile import MultipoleProfilePotential
from galax.potential._src.base import default_constants
from galax.potential._src.symmetry import Symmetry
from galax.potential._src.utils import ustrip_float

DEFAULT_R_Q: Final = u.Q(30.0, "kpc")
DEFAULT_R_CUT: Final = u.Q(500.0, "kpc")
DEFAULT_R_MIN: Final = u.Q(1e-2, "kpc")
DEFAULT_R_MAX: Final = u.Q(2e3, "kpc")


def log_density(p: dict[str, Any], xyz: gt.BBtSz3, t: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""Log of the flattened generalized-NFW density.

    .. math::

        \rho = \frac{\rho_0}{(\mu/r_s)^\gamma (1 + \mu/r_s)^{\beta - \gamma}}
               \exp\left[-(\mu / r_\mathrm{cut})^2\right],
        \qquad
        \mu^2 = x^2 + y^2 + \frac{z^2}{q(r)^2},
        \qquad
        \rho_0 = \frac{m_\mathrm{s}}{4\pi r_s^3},

    with the axis ratio changing with the spherical radius :math:`r` as

    .. math::

        q(r) = \frac{q_\mathrm{in} + q_\mathrm{out} (r / r_q)^2}
                    {1 + (r / r_q)^2}.

    ``p`` holds ``m`` (:math:`m_\mathrm{s}`), ``r_s``, ``gamma``, ``beta``,
    ``q_in``, ``q_out``, ``r_q`` and ``r_cut`` as bare arrays in one unit
    system; ``xyz`` has shape ``(..., 3)`` and ``t`` is ignored. The flattened
    radius is written as :math:`\ln \mu = \ln r + \tfrac12 \ln[1 + (q^{-2} - 1)
    z^2 / r^2]` and the density as a sum of logs, as
    `MultipoleProfilePotential.from_density` recommends for derivatives.
    """
    del t
    r2 = jnp.sum(xyz**2, axis=-1)

    # The axis ratio q(r) = (q_in + q_out (r / r_q)^2) / (1 + (r / r_q)^2) written
    # as q_in + (q_out - q_in) r^2 / (r^2 + r_q^2): q_in at the centre, q_out far
    # out, and the halfway value at r = r_q.
    q = p["q_in"] + (p["q_out"] - p["q_in"]) * r2 / (r2 + p["r_q"] ** 2)

    # ln mu = ln r + 1/2 ln[1 + (q^-2 - 1) z^2 / r^2], which is
    # ln sqrt(x^2 + y^2 + z^2 / q^2). The ratio z^2 / r^2 is 0/0 at the origin, so
    # it is set to 0 there. Dividing by safe_r2 instead of r2 keeps the unused
    # branch of the where finite, so the gradient of this ratio has no NaN. The
    # ln r term is -inf at the origin, which the expansion never samples.
    safe_r2 = jnp.where(r2 > 0, r2, 1.0)
    log_m = 0.5 * jnp.log(r2) + 0.5 * jnp.log1p(
        (q**-2 - 1) * jnp.where(r2 > 0, xyz[..., 2] ** 2 / safe_r2, 0.0)
    )

    # Work with s = mu / r_s and rho_0 = m / (4 pi r_s^3), all in logs:
    #   ln rho = ln rho_0 - gamma ln s - (beta - gamma) ln(1 + s) - (mu / r_cut)^2.
    # Summing logs keeps the large dynamic range of the density finite and
    # differentiable; logaddexp(0, ln s) is ln(1 + s).
    log_s = log_m - jnp.log(p["r_s"])
    log_rho0 = jnp.log(p["m"]) - jnp.log(4 * jnp.pi) - 3 * jnp.log(p["r_s"])
    out: gt.BBtSz0 = (
        log_rho0
        - p["gamma"] * log_s
        - (p["beta"] - p["gamma"]) * jnp.logaddexp(0.0, log_s)
        - jnp.exp(2 * (log_m - jnp.log(p["r_cut"])))
    )
    return out


def flattened_gnfw_halo(
    m: Any,
    r_s: Any,
    /,
    *,
    gamma: Any = 1.0,
    beta: Any = 3.0,
    q_in: Any = 1.0,
    q_out: Any = 1.0,
    r_q: Any = DEFAULT_R_Q,
    r_cut: Any = DEFAULT_R_CUT,
    l_max: int = 12,
    n_r: int = 128,
    r_min: Any = DEFAULT_R_MIN,
    r_max: Any = DEFAULT_R_MAX,
    units: Any,
    constants: Any = default_constants,
) -> MultipoleProfilePotential:
    r"""Generalized-NFW halo flattened along :math:`z`, as a multipole expansion.

    The density is `log_density`: a generalized NFW with a Gaussian cutoff,
    flattened in the *density* along :math:`z` with an axis ratio that changes
    with radius by the changeover of Vasiliev, Belokurov & Erkal (2021, Eq. 8)
    (only the changeover, not their density). ``q < 1`` is oblate and ``q > 1``
    prolate; ``q_in == q_out`` is a constant flattening.
    With ``gamma = 1``, ``beta = 3``, ``q_in = q_out = 1`` and ``r_cut ->
    inf`` it is `NFWPotential` with the same ``m`` and ``r_s``. To tilt the
    halo, wrap it in a `TransformedPotential` with a rotation, as
    `galax.potential.papers.doi_10_1093_mnras_stad551` does.

    There is no closed-form potential in elementary functions. For a constant
    axis ratio the potential is a one-dimensional integral over a family of
    similar spheroids (Chandrasekhar's formula for a stratified spheroid, in
    Binney & Tremaine, *Galactic Dynamics*), and the integrand involves the
    density integrated from the centre out to each spheroid, which has no
    elementary form for this cutoff. A
    radius-dependent axis ratio has no such formula, because the surfaces of
    constant density are not similar spheroids. So the density is expanded with
    `MultipoleProfilePotential.from_density`, keeping even :math:`l` and
    :math:`m = 0` (``Symmetry.ZROTATION_ZREFLECTION``). The returned
    potential's ``density`` is the expansion's reconstructed density, which is
    consistent with its potential.

    Accuracy is set mostly by ``l_max``, and ``n_r`` matters much less. The
    expansion is least accurate where the flattening is strongest, which for a
    constant axis ratio is near the symmetry axis at large radii, so raise
    ``l_max`` for a strongly flattened halo: at ``q = 0.3`` the default 12 leaves
    the reconstructed density far from converged on the axis at large radii,
    although the potential there is much better. The tests
    check Poisson's equation against the closed-form density at a few
    positions between 0.37 and 180 kpc; the residual falls steeply with
    ``l_max``. The build is compiled once per ``l_max``, grid shape, unit system,
    constants and input dtype. Inputs that are weakly typed (a Python float, or
    ``jnp.array(0.7)``) and strongly typed (an array computed in float64, or a
    float32) count as different inputs. Building again with new parameter values
    of the same kind reuses the compiled build.

    Parameters
    ----------
    m : Quantity['mass']
        Characteristic mass :math:`4 \pi \rho_0 r_s^3`, as in `gNFWPotential`
        and `NFWPotential`; not the total mass.
    r_s : Quantity['length']
        Scale radius.
    gamma, beta : float, optional
        Inner and outer slopes (defaults 1 and 3, the NFW values).
    q_in, q_out : float, optional
        Positive axis ratio along :math:`z` well inside and well outside ``r_q``
        (default 1, spherical).
    r_q : Quantity['length'], optional
        Radius where the axis ratio is halfway between ``q_in`` and ``q_out``
        (default 30 kpc).
    r_cut : Quantity['length'], optional
        Gaussian cutoff radius (default 500 kpc).
    l_max : int, optional
        Maximum multipole order (default 12); only even orders are nonzero.
    n_r : int, optional
        Number of radial knots (default 128).
    r_min, r_max : Quantity['length'], optional
        Radial range of the expansion (default 0.01 to 2000 kpc). Outside it
        the potential continues as a fitted power law per mode; see
        `MultipoleProfilePotential`.
    units : AbstractUnitSystem
        Unit system.
    constants : Mapping, optional
        Physical constants (default from `default_constants`).

    Every argument except ``l_max``, ``n_r``, ``units`` and ``constants`` may
    be a `jax.jit` argument or be differentiated through; those four set array
    shapes or are static.

    References
    ----------
    - Vasiliev, E., Belokurov, V., & Erkal, D. 2021, MNRAS, 501, 2279,
      `arXiv:2009.10726 <https://arxiv.org/abs/2009.10726>`_.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    The spherical, uncut limit is the NFW potential:

    >>> halo = gp.flattened_gnfw_halo(u.Q(5.4e11, "Msun"), u.Q(15.0, "kpc"),
    ...     r_cut=u.Q(1e8, "kpc"), units="galactic")
    >>> nfw = gp.NFWPotential(m=u.Q(5.4e11, "Msun"), r_s=u.Q(15.0, "kpc"),
    ...                       units="galactic")
    >>> x = u.Q([8.0, 0.0, 1.0], "kpc")
    >>> err = u.ustrip("", halo.potential(x, 0) / nfw.potential(x, 0) - 1)
    >>> bool(abs(err) < 1e-6)
    True
    >>> halo.symmetry
    <Symmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>
    """
    usys = u.unitsystem(units)

    p = {
        "m": ustrip_float(usys, "mass", m),
        "r_s": ustrip_float(usys, "length", r_s),
        "gamma": ustrip_float(usys, "dimensionless", gamma),
        "beta": ustrip_float(usys, "dimensionless", beta),
        "q_in": ustrip_float(usys, "dimensionless", q_in),
        "q_out": ustrip_float(usys, "dimensionless", q_out),
        "r_q": ustrip_float(usys, "length", r_q),
        "r_cut": ustrip_float(usys, "length", r_cut),
    }
    out: MultipoleProfilePotential = _build(
        p,
        ustrip_float(usys, "length", r_min),
        ustrip_float(usys, "length", r_max),
        n_r=n_r,
        l_max=l_max,
        units=usys,
        constants=ImmutableMap(constants),
    )
    return out


@ft.partial(jax.jit, static_argnames=("n_r", "l_max", "units", "constants"))
def _build(
    p: dict[str, Any],
    r_min: Any,
    r_max: Any,
    /,
    *,
    n_r: int,
    l_max: int,
    units: u.AbstractUnitSystem,
    constants: ImmutableMap[str, Any],
) -> MultipoleProfilePotential:
    """Expand the density; jitted so a rebuild with new values is cached.

    ``constants`` is static: galax builds its constants as static quantities,
    which cannot hold traced values.
    """
    # The expansion takes the dtype of its radial bracket, and the default bracket
    # is weakly typed: promote it with the parameters, so a float32 halo stays
    # float32 under x64.
    dtype = jnp.result_type(*p.values(), r_min, r_max)
    r_min, r_max = jnp.asarray(r_min, dtype=dtype), jnp.asarray(r_max, dtype=dtype)
    return MultipoleProfilePotential.from_density(
        log_rho=ft.partial(log_density, p),
        r_min=r_min,
        r_max=r_max,
        n_r=n_r,
        l_max=l_max,
        symmetry=Symmetry.ZROTATION_ZREFLECTION,
        units=units,
        constants=constants,
    )
