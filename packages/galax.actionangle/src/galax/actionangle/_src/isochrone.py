"""Analytic action-angle-frequency transform for the isochrone potential.

Follows the formulae of gala's ``isochrone_xv_to_aa`` (Binney & Tremaine 2008,
Sec. 3.5.2, with the erratum to Eq. 3.225) as pure single-point `jax.numpy`,
with ``psi`` and ``theta_phi`` rewritten (no ``sin(theta)`` in a denominator;
``theta_phi`` through the longitude of the ascending node) and NaN-safe guards
(double ``where``) at every singular point.
"""

__all__: list[str] = []

import functools as ft

from jaxtyping import Array
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from plum import dispatch

import unxt as u

import galax.coordinates as gc
from ._parse import parse_qpt, parse_w, wrap_result
from ._utils import G_in_units, mod_2pi, safe_sqrt
from .result import ActionsAnglesFrequencies
from galax.potential import IsochronePotential

_HALF_PI: Final = jnp.pi / 2
# Angles need c > _C_TOL b, with c = GM / (-2E) - b (c = 0 only at the origin
# at rest), and 1 - e^2 > _Q_TOL for the orbital plane (L > 0).
_C_TOL: Final = 1e-30
_Q_TOL: Final = 1e-30
# eta = atan2(ey, ex) needs (ex, ey) = c e (cos, sin)(eta) with e > 1e-12.
_ETA_TOL: Final = 1e-24
# Planar orbits: inclination < 1e-10, i.e. sin^2(i) = L_xy^2 / L^2 <= 1e-20.
_PLANAR_TOL: Final = 1e-20
# Stand-in for lanes outside the domain of the angle formulas (unbound, or the
# origin at rest): a generic bound point in units of b and sqrt(GM / b).
_X0: Final = np.array([1.0, 0.5, 0.3])
_V0: Final = np.array([0.1, 0.4, 0.2])


def _F(x: Array, y: Array) -> Array:
    """Gala's ``F``; each branch sees an in-domain argument (NaN-free grads)."""
    hi, lo = y > _HALF_PI, y < -_HALF_PI
    mid = ~(hi | lo)
    y_hi = jnp.where(hi, y, jnp.pi)
    y_lo = jnp.where(lo, y, -jnp.pi)
    y_mid = jnp.where(mid, y, 0.0)
    return jnp.where(
        hi,
        _HALF_PI - jnp.arctan(jnp.tan(_HALF_PI - 0.5 * y_hi) / x),
        jnp.where(
            lo,
            -_HALF_PI + jnp.arctan(jnp.tan(_HALF_PI + 0.5 * y_lo) / x),
            jnp.arctan(x * jnp.tan(0.5 * y_mid)),
        ),
    )


def _delta_energy(GM: Array, b: Array, xyz: Array, v: Array) -> Array:
    """``E - Phi(0) >= 0``, without the cancellation of ``E + GM / 2b``."""
    r2 = xyz @ xyz
    return 0.5 * (v @ v) + GM * r2 / (2 * b * (b + jnp.sqrt(b * b + r2)) ** 2)


def _angles(GM: Array, b: Array, xyz: Array, v: Array) -> Array:
    """Angles of a bound point with ``c > _C_TOL b``."""
    r2 = xyz @ xyz
    s = jnp.sqrt(b * b + r2)
    rdotv = xyz @ v
    Lvec = jnp.cross(xyz, v)
    Lz = Lvec[2]
    L2 = Lvec @ Lvec
    L = safe_sqrt(L2)

    dE = _delta_energy(GM, b, xyz, v)
    D = GM - 2 * b * dE  # = -2 E b > 0
    c = 2 * b * b * dE / D  # = GM / (-2E) - b > 0

    # --- theta_r: finite for every e in [0, 1], incl. radial orbits
    # `where` rather than `clip`: JAX gives `clip` the subgradient 0.5 at a tie,
    # which would halve the gradient at q = 1 (exactly circular orbits).
    q_raw = L2 * (c + b) / (GM * c * c)  # 1 - e^2
    q = jnp.where(q_raw < 0, 0.0, jnp.where(q_raw > 1, 1.0, q_raw))
    circ = q >= 1
    e = jnp.where(circ, 0.0, jnp.sqrt(jnp.where(circ, 0.5, 1 - q)))
    ex = c - r2 / (b + s)  # = b + c - s = c e cos(eta), without cancellation
    ey = rdotv / jnp.sqrt(D / b)  # = c e sin(eta)
    # eta is ill-defined (atan2(0, 0)) for circular orbits; fall back to 0
    eta_ok = (ex * ex + ey * ey) > _ETA_TOL * c * c
    eta = jnp.arctan2(jnp.where(eta_ok, ey, 0.0), jnp.where(eta_ok, ex, 1.0))
    thetar = eta - e * c * jnp.sin(eta) / (c + b)

    # --- orbital plane: undefined for radial orbits (L = 0)
    radial = q <= _Q_TOL
    Ls = jnp.where(radial, 1.0, L)
    qs = jnp.where(radial, 1.0, q)
    # (a1, a2) = sin(i) (sin psi, cos psi), and sin^2(i) = L_xy^2 / L^2, so a
    # planar orbit (inclination < 1e-10) is where psi and the node are both
    # undefined. There psi = pi/2 (gala's convention) and the node is
    # phi - sgn(Lz) pi/2, so theta_phi = phi + sgn(Lz) A is continuous.
    dL = Lvec[0] ** 2 + Lvec[1] ** 2
    planar = radial | (dL <= _PLANAR_TOL * L2)
    # psi = atan2(cos(theta), -sin(theta) r^2 theta_dot / L), written without
    # sin(theta) in a denominator. Continuous in v_theta: gala forces
    # psi = pi/2 for |v_theta| <= 1e-10, so at a z-turning point below the
    # plane this gives -pi/2 where gala gives +pi/2.
    r = jnp.sqrt(jnp.where(r2 > 0, r2, 1.0))
    a1 = xyz[2] / r
    a2 = (r2 * v[2] - xyz[2] * rdotv) / (r * Ls)
    psi = jnp.where(
        planar,
        _HALF_PI,
        jnp.arctan2(jnp.where(planar, 1.0, a1), jnp.where(planar, 0.0, a2)),
    )

    sq = jnp.sqrt(L2 + 4 * GM * b)
    omega_ratio = 0.5 * (1 + L / sq)
    a = (1 + e) / jnp.sqrt(qs)  # sqrt((1 + e) / (1 - e))
    ap = jnp.sqrt((1 + e + 2 * b / c) / (qs / (1 + e) + 2 * b / c))
    A = omega_ratio * thetar - _F(a, eta) - _F(ap, eta) * (L / sq)
    thetaz = psi + A

    # theta_phi = Omega + sgn(Lz) theta_z, Omega the ascending-node longitude
    # (defined on the z axis too). Lz = 0: Omega_phi = 0 and no theta_z term.
    phi_ok = planar & (xyz[0] ** 2 + xyz[1] ** 2 > 0)
    phi = jnp.arctan2(jnp.where(phi_ok, xyz[1], 0.0), jnp.where(phi_ok, xyz[0], 1.0))
    node = jnp.where(
        planar,
        phi - jnp.sign(Lz) * _HALF_PI,
        jnp.arctan2(jnp.where(planar, 0.0, Lvec[0]), jnp.where(planar, 1.0, -Lvec[1])),
    )
    thetap = node + jnp.sign(Lz) * thetaz

    thetaz = jnp.where(radial, 0.0, thetaz)
    thetap = jnp.where(radial, 0.0, thetap)
    return mod_2pi(jnp.stack([thetar, thetap, thetaz]))


def _isochrone_aaf(
    m_tot: Array, b: Array, G: Array, xyz: Array, v: Array
) -> tuple[Array, Array, Array]:
    """Actions, angles and frequencies of one point, scale-free.

    `_isochrone_aaf_unit` forms ``GM r^2`` and ``L^2``, which overflow float32
    in SI units (``r ~ 1e20 m``). So lengths are measured in ``Ls``, the power
    of two nearest ``b``, and velocities in ``Vs``, the one nearest
    ``sqrt(GM / b)``: every quantity is then O(1), and dividing by a power of
    two is exact, so relations like ``x . v = 0`` that the angles of
    near-circular orbits hang on survive the rescaling bit for bit.
    """
    GM = G * m_tot

    def pow2_near(x: Array) -> Array:  # 1 for x <= 0: no scale to take out
        ok = x > 0
        return jnp.where(ok, jnp.exp2(jnp.round(jnp.log2(jnp.where(ok, x, 1.0)))), 1.0)

    Ls = pow2_near(b)
    Vs = pow2_near(jnp.sqrt(jnp.where(GM / b > 0, GM / b, 1.0)))
    actions, angles, freqs = _isochrone_aaf_unit(
        GM / Ls / Vs**2, b / Ls, xyz / Ls, v / Vs
    )
    return actions * (Ls * Vs), angles, freqs * (Vs / Ls)


def _isochrone_aaf_unit(
    GM: Array, b: Array, xyz: Array, v: Array
) -> tuple[Array, Array, Array]:
    """Actions, angles and frequencies of one point in an isochrone potential.

    Unitless. ``b`` is the isochrone scale radius. Angles are in ``[0, 2 pi)``.
    Unbound points (E >= 0) give NaN everywhere except ``J_phi``.

    ``theta_r`` is defined for every bound point except the origin at rest
    (where it is 0); ``theta_z`` and ``theta_phi`` need the orbital plane and
    are 0 for radial orbits (``1 - e^2 <= 1e-30``, i.e. ``L ~ 0``). All
    values and gradients of bound points are finite.
    """
    Lvec = jnp.cross(xyz, v)
    Lz = Lvec[2]
    L2 = Lvec @ Lvec
    L = safe_sqrt(L2)

    dE = _delta_energy(GM, b, xyz, v)
    D = GM - 2 * b * dE  # = -2 E b
    bound = D > 0
    # unbound lanes: stand-in E = -GM / 4b keeps the gradients finite
    Ds = jnp.where(bound, D, 0.5 * GM)
    m2E = Ds / b  # -2E

    # --- actions
    # J_r = GM / sqrt(-2E) - (L + sq) / 2 cancels in the core (both terms ~ s0).
    # Subtracting s0 from each: GM / sqrt(-2E) - s0 = s0 (GM - D) / (sqrt(D)
    # (sqrt(GM) + sqrt(D))) with GM - D = 2 b dE, and sq / 2 - s0 = L^2 / (2
    # (sq + 2 s0)). Rounding can still give J_r ~ -eps on circular orbits.
    s0 = jnp.sqrt(GM * b)
    sq = jnp.sqrt(L2 + 4 * GM * b)
    sD = jnp.sqrt(Ds)
    Jr = (
        s0 * 2 * b * dE / (sD * (jnp.sqrt(GM) + sD))
        - 0.5 * L
        - 0.5 * L2 / (sq + 2 * s0)
    )
    Jr = jnp.where(Jr < 0, 0.0, Jr)
    # J_z = L - |L_z| = (L_x^2 + L_y^2) / (L + |L_z|), without cancellation
    Lp = L + jnp.abs(Lz)
    Jz = (Lvec[0] ** 2 + Lvec[1] ** 2) / jnp.where(Lp > 0, Lp, 1.0)

    # --- angles: c = 2 b^2 dE / D > _C_TOL b (excludes the origin at rest)
    regular = bound & (2 * b * dE > _C_TOL * D)
    # stand-in point cast to the input dtype, so float32 inputs stay float32
    xyz_s = jnp.where(regular, xyz, b * jnp.asarray(_X0, dtype=xyz.dtype))
    v_s = jnp.where(regular, v, jnp.sqrt(GM / b) * jnp.asarray(_V0, dtype=v.dtype))
    angles = jnp.where(regular, _angles(GM, b, xyz_s, v_s), 0.0)

    # --- frequencies
    omega_ratio = 0.5 * (1 + L / sq)
    omega_r = m2E**1.5 / GM
    freqs = jnp.stack(
        [omega_r, jnp.sign(Lz) * omega_ratio * omega_r, omega_ratio * omega_r]
    )

    nan = jnp.nan
    actions = jnp.stack([jnp.where(bound, Jr, nan), Lz, jnp.where(bound, Jz, nan)])
    return actions, jnp.where(bound, angles, nan), jnp.where(bound, freqs, nan)


@ft.partial(jax.jit, inline=True)
def _aaf(
    pot: IsochronePotential, q: Array, p: Array, t: Array
) -> tuple[Array, Array, Array]:
    """Unitless batched transform; ``q``, ``p`` (..., 3) and ``t`` (...)."""
    usys = pot.units
    batch = q.shape[:-1]
    tq = u.Q(t, usys["time"])
    m_tot = jnp.broadcast_to(pot.m_tot(tq, ustrip=usys["mass"]), batch)
    b = jnp.broadcast_to(pot.r_s(tq, ustrip=usys["length"]), batch)
    G = G_in_units(pot)

    def f(m: Array, b_: Array, x: Array, v: Array) -> tuple[Array, Array, Array]:
        return _isochrone_aaf(m, b_, G, x, v)

    for _ in batch:
        f = jax.vmap(f)
    return f(m_tot, b, q, p)


@dispatch
def actions_angles_freqs(
    pot: IsochronePotential, q: Any, p: Any, t: Any, /
) -> ActionsAnglesFrequencies:
    """Exact actions, angles and frequencies in an isochrone potential.

    The batch shapes of ``q``, ``p`` (``shape[:-1]``) and ``t`` broadcast
    together. Angles are in ``[0, 2 pi)``; unbound points give NaN (except
    ``J_phi``). Values and gradients of bound points are finite. Enable
    64-bit floats (``jax_enable_x64``) for precision; the transform is
    scale-free, so float32 works in any unit system that can hold the mass:
    in SI, at most ~1.7e8 Msun (3.4e38 kg).
    ``J_r`` goes through ``E``: near circular orbits its absolute precision
    is ``~ eps L`` (relative ``~ eps / delta^2``, ``delta`` the fractional
    offset from the circular speed). Coordinate singularities:

    - Radial orbits (``L = 0``, numerically ``1 - e^2 <= 1e-30``): ``theta_r``
      is correct; ``theta_z`` and ``theta_phi`` (undefined) are set to 0.
      Near-radial orbits get all three angles.
    - The origin at rest (``E = Phi(0)``): all angles are set to 0.
    - Circular orbits: ``theta_r`` (undefined) is 0.
    - Planar orbits (inclination ``< 1e-10``): ``theta_z`` is undefined (it
      is conjugate to ``J_z = 0``); the value follows gala's convention
      (``psi = pi/2``) and ``theta_phi`` stays continuous.
    - On the z axis ``theta_phi`` is defined (through the longitude of the
      ascending node) whenever the orbit is not planar.
    - ``L_z = 0``: ``Omega_phi = 0`` and ``theta_phi`` is the node longitude
      (no ``theta_z`` term, ``sign(0) = 0``), consistent with the orbit.
    """
    q, p, t, as_quantity = parse_qpt(pot, q, p, t)
    return wrap_result(*_aaf(pot, q, p, t), pot, as_quantity)


@dispatch
def actions_angles_freqs(
    pot: IsochronePotential, w: gc.AbstractPhaseSpaceCoordinate, /
) -> ActionsAnglesFrequencies:
    """Exact actions, angles and frequencies of a coordinate or orbit, as above."""
    q, p, t = parse_w(pot, w)
    return wrap_result(*_aaf(pot, q, p, t), pot, as_quantity=True)
