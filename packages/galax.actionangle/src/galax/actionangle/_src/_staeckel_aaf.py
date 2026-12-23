"""Staeckel-fudge actions, frequencies and angles, over the core's limits.

The quadrature of gala's ``staeckel_fudge.cpp`` (adrn/gala#649), on a flat
(N,) batch: the turning points come from `find_limits`, `attach_tangents`
and `taylor_coeffs_batch`; this module adds nu_min (orbits that do not reach
the plane) and the integrals of Sanders (2012), eqs. A1 and A3-A12.

Each branch is integrated in theta = pi s over [0, pi], with tau = lo cos^2
(theta / 2) + hi sin^2(theta / 2) (Sanders' eq. A13; gala's sine map). F is
written as Qr (tau - lo)(hi - tau) / tau, so that with p^2 = F / (2 (tau -
D2)^2 tau)

    dtau / p = tau |tau - D2| sqrt(2 / Qr) dtheta,
    p dtau   = sqrt(Qr / 2) (tau - lo)(hi - tau) / (tau |tau - D2|) dtheta,

both smooth in theta. On the nu branch from the plane (lo = 0) Qr = F /
(hi - tau): F(0) is not 0 there. Qr is F divided by its vanishing factors
at the Gauss-Legendre nodes, or the core's Taylor series where those apply
(near-shell from the lambda midpoint, near-planar from u = 0), which also
give the shell and planar limits of the 1/p integrals.
"""

__all__ = ["phi_rz", "staeckel_aaf"]

from collections.abc import Callable
from jaxtyping import Array
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax import stop_gradient as sg

from ._staeckel_limits import (
    SNAP_NOISE,
    _over,
    _tang_at,
    attach_tangents,
    chunked_lanes,
    default_phi_inf,
    find_limits,
    taylor_coeffs_batch,
)
from ._staeckel_prolate import IOM, Fset, integrals_of_motion, make_F
from ._utils import chandrupatla, mod_2pi, safe_sqrt

N_GL: Final = 24  # Gauss-Legendre nodes per branch (set by the accuracy tests)
_X, _W = (jnp.asarray(a / 2) for a in np.polynomial.legendre.leggauss(N_GL))
_X = _X + 0.5  # nodes and weights on [0, 1]
_PI: Final = jnp.pi
N_NUMIN_ITER: Final = 32  # Chandrupatla iterations for nu_min


def _integrals(
    Qr_of: Callable[[Array, Array, Array], Array],
    lo: Array,
    hi: Array,
    D2: Array,
    th_end: Array,
    s_amp: Array | float,
) -> Array:
    """(I0, I1, I2, I3)(th_end): the integrals over theta in [0, th_end].

    I0 = int p dtau, I1 = int dtau / (p (tau - D2)), I2 = int dtau / (p (tau
    - D2) tau) and I3 = int dtau / (p (tau - D2)^2), the last minus its
    near-focus part s_amp sin(theta / 2) / (D2 - tau) (s_amp = 0: none).
    ``th_end`` can carry a leading axis. A node with Qr <= 0 or non-finite
    contributes 0, as in gala and agama.
    """
    th = th_end[..., None] * _X
    wt = th_end[..., None] * _W
    sn2, cs2 = jnp.sin(th / 2) ** 2, jnp.cos(th / 2) ** 2
    w = hi - lo
    tau = lo * cs2 + hi * sn2  # accurate near both ends
    Qr = Qr_of(tau, sn2, cs2)
    tmd = tau - D2
    ok = jnp.isfinite(Qr) & (Qr > 0) & (tmd != 0)
    rt = jnp.sqrt(2 / jnp.where(ok, Qr, 1.0))
    atmd = jnp.where(ok, jnp.abs(tmd), 1.0)
    sgn = jnp.sign(tmd)
    pos = tau > 0  # tau = 0 only on a planar lane
    P = jnp.where(pos, w * w * sn2 * cs2 / jnp.where(pos, tau, 1.0), 0.0)
    v = jnp.stack(
        [
            P / (rt * atmd),
            sgn * tau * rt,
            sgn * rt,
            tau * rt / atmd - s_amp * jnp.sqrt(sn2) / atmd,
        ]
    )
    return jnp.sum(jnp.where(ok, v, 0.0) * wt, axis=-1)


def _qr(
    F_of: Callable[[Array], Array], lo: Array, hi: Array
) -> Callable[[Array, Array, Array], Array]:
    """Return the generic Qr = F tau / ((tau - lo)(hi - tau)) at the nodes."""
    w = hi - lo

    def Qr(tau: Array, sn2: Array, cs2: Array) -> Array:
        den = w * w * sn2 * cs2  # (tau - lo)(hi - tau), 0 on a shell or planar lane
        ok = den != 0
        return jnp.where(ok, F_of(tau) * tau / jnp.where(ok, den, 1.0), jnp.nan)

    return Qr


def _theta(tau: Array, lo: Array, hi: Array) -> Array:
    """Theta of the phase point: 2 atan2(sqrt(tau - lo), sqrt(hi - tau))."""
    return 2 * jnp.arctan2(
        safe_sqrt(jnp.maximum(tau - lo, 0.0)), safe_sqrt(jnp.maximum(hi - tau, 0.0))
    )


def _lane(
    phi: Callable[[Array, Array], Array],
    w6: Array,
    D2: Array,
    lmin: Array,
    lmax: Array,
    nmin: Array,
    nmax: Array,
    tay: Any,
    shell: Array,
    planar: Array,
    crossing: Array,
) -> tuple[Array, Array, Array]:
    """(J, theta, Omega) of one lane, (R, phi, z) order, from its final limits."""
    iom: IOM = integrals_of_motion(phi, w6, D2)
    F: Fset = make_F(phi, iom)
    Lz = iom.Lz

    # Qr on each branch: the core's series, or F at the nodes. The unused
    # coefficients (NaN off their lanes) are zeroed: NaN-free gradients.
    ser_l, ser_n = tay.use_l | shell, (tay.use_n | planar) & crossing
    m, c2, c3, c4 = (jnp.where(ser_l, c, 0.0) for c in (tay.m, tay.c2, tay.c3, tay.c4))
    F2, F4 = (jnp.where(ser_n, c, 0.0) for c in (tay.F2, tay.F4))
    Ql_gen, Qn_gen = _qr(F.F_lam, lmin, lmax), _qr(F.F_nu, nmin, nmax)

    def Ql(tau: Array, sn2: Array, cs2: Array) -> Array:
        x, w = tau - m, lmax - lmin
        series = -tau * (c2 + c3 * x + c4 * (x * x + w * w / 4))
        return jnp.where(ser_l, series, Ql_gen(tau, sn2, cs2))

    def Qn(tau: Array, sn2: Array, cs2: Array) -> Array:
        return jnp.where(ser_n, -(F2 + F4 * (nmax + tau)), Qn_gen(tau, sn2, cs2))

    # The near-focus part of the nu-branch I3 (L_z != 0, nu_max -> D2):
    # sqrt(2 nu_max / A) / ((D2 - tau) sqrt(nu_max - tau)) in tau, A = -F'(nu_max)
    dmn = D2 - nmax
    A = -F.dF_nu(nmax)
    sing = crossing & ~planar & (Lz != 0) & (dmn > 0) & jnp.isfinite(A) & (A > 0)
    A_, dmn_ = jnp.where(sing, A, 1.0), jnp.where(sing, dmn, 1.0)
    s_amp = jnp.where(sing, jnp.sqrt(2 / A_) * nmax, 0.0)
    amp = jnp.where(sing, 2 * jnp.sqrt(2 * nmax / A_ / dmn_), 0.0)

    def sing_int(tau_e: Array) -> Array:  # its integral from 0 to tau_e
        return amp * (
            jnp.arctan(safe_sqrt(nmax / dmn_))
            - jnp.arctan(safe_sqrt(jnp.maximum(nmax - tau_e, 0.0) / dmn_))
        )

    th_l = jnp.where(shell, 0.0, _theta(iom.lam, lmin, lmax))
    th_n = jnp.where(planar, 0.0, _theta(iom.absnu, nmin, nmax))
    Il, Sl = _integrals(Ql, lmin, lmax, D2, jnp.stack([_PI, th_l]), 0.0).T
    In, Sn = _integrals(Qn, nmin, nmax, D2, jnp.stack([_PI, th_n]), s_amp).T

    # Actions and their (E, I3, L_z) derivatives (Sanders A1, A4-A9). A lane
    # that does not cross the plane covers [nu_min, nu_max] once per z period.
    cz = jnp.where(crossing, 2.0, 1.0)
    Jr, Jz = Il[0] / _PI, cz * In[0] / _PI
    dJr = jnp.stack([Il[1], -Il[2], -Lz * Il[3]]) / (4 * _PI)
    dJz = cz * jnp.stack([In[1], -In[2], -Lz * (In[3] + sing_int(nmax))]) / (4 * _PI)

    det = dJr[0] * dJz[1] - dJr[1] * dJz[0]
    Om = jnp.stack(
        [
            dJz[1] / det,
            (dJr[1] * dJz[2] - dJr[2] * dJz[1]) / det,
            -dJr[1] / det,
        ]
    )
    dI3dJ = jnp.stack([-dJz[0], -(dJr[0] * dJz[2] - dJr[2] * dJz[0]), dJr[0]]) / det

    # Angles (Sanders A3, A10-A12)
    sl = jnp.where(iom.lamdot >= 0, 1.0, -1.0)
    sn = jnp.where(iom.sigma * iom.sigdot >= 0, 1.0, -1.0)
    # phi, and on the axis the azimuth of v_xy (the C++'s v_R = |v_xy|)
    x, y, z, vx, vy, vz = w6
    R2 = x * x + y * y
    ax = R2 == 0
    px, py = jnp.where(ax, vx, x), jnp.where(ax, vy, y)
    pz = (px == 0) & (py == 0)
    phi_ = jnp.arctan2(jnp.where(pz, 0.0, py), jnp.where(pz, 1.0, px))
    dSdE = (sl * Sl[1] + sn * Sn[1]) / 4
    dSdI3 = -(sl * Sl[2] + sn * Sn[2]) / 4
    dSdLz = phi_ - Lz * (sl * Sl[3] + sn * (Sn[3] + sing_int(iom.absnu))) / 4
    # theta_z = 0 where z crosses the plane upwards
    add_z = jnp.where(crossing & (iom.sigdot < 0), _PI, 0.0)
    # L_z = 0: theta_phi is the longitude of the ascending node, phi or phi +
    # pi by the sense of the motion in the meridional plane (z v_R - R v_z)
    # (a sign only: no gradient)
    xs, ys, zs, vxs, vys, vzs = sg(w6)
    Rs = jnp.sqrt(jnp.where(ax, 1.0, R2))
    vRs = jnp.where(ax, jnp.sqrt(vxs * vxs + vys * vys), (xs * vxs + ys * vys) / Rs)
    Rs = jnp.where(ax, 0.0, Rs)
    node = jnp.where((Lz == 0) & (zs * vRs - Rs * vzs > 0), _PI, 0.0)
    th = dSdE * Om + dSdI3 * dI3dJ + jnp.stack([0.0, dSdLz + node, add_z])
    # Undefined angles follow `isochrone_actions_angles_freqs`, with zero
    # gradient: theta_R = 0 on a shell, theta_z by its psi = pi/2 rule.
    th = th.at[0].set(jnp.where(shell, 0.0, th[0]))
    th = th.at[2].set(jnp.where(planar, sg(th[2]) + _PI / 2, th[2]))

    J = jnp.stack([Jr, Lz, Jz])
    return J, mod_2pi(th), Om


def _limits(
    phi: Callable[..., Array],
    phiz: Callable[..., Array],
    w6: Array,
    D2: Array,
    t: Array,
    phi_inf: Array | None,
) -> tuple[Any, Array, Array]:
    """One lane's limits (simple-root tangents), and F(0), its roundoff."""

    def ph(R: Array, z: Array) -> Array:
        return phi(R, z, t)

    def phz(R: Array, z: Array) -> Array:
        return phiz(R, z, sg(t))

    iom = integrals_of_motion(ph, w6, D2)
    iomz = integrals_of_motion(phz, sg(w6), D2)
    F, Fz = make_F(ph, iom), make_F(phz, iomz)
    pinf = default_phi_inf(phz, iomz) if phi_inf is None else phi_inf
    lim = attach_tangents(find_limits(Fz, iomz, pinf), F, Fz, shell=False)
    F0, n0 = (sg(x) for x in Fz.F_noise(jnp.zeros_like(D2)))
    return lim, F0, n0


def _nu_min(
    phi: Callable[..., Array],
    phiz: Callable[..., Array],
    w6: Array,
    D2: Array,
    t: Array,
) -> Array:
    """nu_min of a lane with F(0) < 0, with its simple-root tangent."""

    def ph(R: Array, z: Array) -> Array:
        return phi(R, z, t)

    def phz(R: Array, z: Array) -> Array:
        return phiz(R, z, sg(t))

    iom = integrals_of_motion(ph, w6, D2)
    iomz = integrals_of_motion(phz, sg(w6), D2)
    F, Fz = make_F(ph, iom), make_F(phz, iomz)
    b = sg(iomz.absnu)
    fa, fb = Fz.F_nu(jnp.zeros_like(b)), Fz.F_nu(b)
    fb = jnp.where(fb < 0, 0.0, fb)  # the phase point is in the allowed region
    nu = chandrupatla(
        Fz.F_nu,
        jnp.zeros_like(b),
        b,
        fa,
        fb,
        jnp.full_like(b, jnp.nan),
        jnp.zeros((), dtype=bool),
        N_NUMIN_ITER,
    )
    return nu - _over(_tang_at(F.F_nu, nu, F.D2, 0.5 * F.D2), sg(Fz.dF_nu(nu)))


def phi_rz(pot: Any) -> Callable[[Array, Array, Array], Array]:
    """``pot``'s potential as phi(R, z, t), in the meridional plane y = 0."""

    def phi(R: Array, z: Array, t: Array) -> Array:
        xyz = jnp.stack([R, jnp.zeros_like(R), z], axis=-1)
        return pot._potential(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001

    return phi


def staeckel_aaf(
    phi: Callable[[Array, Array, Array], Array],
    phiz: Callable[[Array, Array, Array], Array],
    w6: Array,
    D2: Array,
    t: Array,
    phi_inf: Array | None = None,
    size: int | None = None,
) -> tuple[Array, Array, Array]:
    """(J, theta, Omega) of a flat (N,) batch, each (N, 3) in (R, phi, z) order.

    ``phi(R, z, t)`` is the live potential and ``phiz`` the same with its
    parameters stop-gradiented (`phi_rz` of the potential and of
    ``jax.tree.map(stop_gradient, pot)``). ``w6`` (N, 6) and ``D2``, ``t``
    (N,) are bare arrays; ``phi_inf`` is a scalar or (N,), or None for
    `default_phi_inf`. Invalid and unbound lanes give NaN for all but J_phi.
    """
    N = w6.shape[0]
    pinf = None if phi_inf is None else jnp.broadcast_to(phi_inf, (N,))
    lim, F0, n0 = jax.vmap(
        lambda w, d, t_, p: _limits(phi, phiz, w, d, t_, p),
        in_axes=(0, 0, 0, None if pinf is None else 0),
    )(w6, D2, t, pinf)
    tay = taylor_coeffs_batch(phi, w6, D2, lim, size, shell=True, t=t)  # noqa: S604

    # nu_min where the orbit does not reach the plane: F(0) = D2 I3 < 0,
    # beyond F's roundoff (a planar orbit has I3 = 0)
    crossing = lim.planar | ~(-SNAP_NOISE * n0 > F0)
    nmin = chunked_lanes(
        jax.vmap(lambda w, d, t_: _nu_min(phi, phiz, w, d, t_)),
        ~crossing,
        (w6, D2, t),
        jnp.zeros(N, D2.dtype),
        size,
    )

    J, th, Om = jax.vmap(
        lambda w, d, t_, lo, hi, nlo, nhi, ty, sh, pl, cr: _lane(
            lambda R, z: phi(R, z, t_), w, d, lo, hi, nlo, nhi, ty, sh, pl, cr
        )
    )(
        w6,
        D2,
        t,
        tay.lam_min,
        tay.lam_max,
        nmin,
        lim.nu_max,
        tay,
        lim.shell,
        lim.planar,
        crossing,
    )
    bad = ~(
        jnp.isfinite(tay.lam_min)
        & jnp.isfinite(tay.lam_max)
        & jnp.isfinite(lim.nu_max)
        & jnp.isfinite(nmin)
    )[:, None]
    nan = jnp.nan
    J = jnp.where(bad, J.at[:, 0].set(nan).at[:, 2].set(nan), J)
    return J, jnp.where(bad, nan, th), jnp.where(bad, nan, Om)
