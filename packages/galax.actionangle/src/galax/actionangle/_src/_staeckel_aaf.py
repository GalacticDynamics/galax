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
from ._staeckel_prolate import IOM, SAFE_W6, Fset, integrals_of_motion, make_F
from ._utils import chandrupatla, mod_2pi, safe_sqrt

N_GL: Final = 32  # Gauss-Legendre nodes per branch: the mpmath tests need 32
# numpy float64, cast when traced: jax arrays made at import would stay
# float32 if x64 is enabled after import
_X, _W = (a / 2 for a in np.polynomial.legendre.leggauss(N_GL))
_X = _X + 0.5  # nodes and weights on [0, 1]
N_NUMIN_ITER: Final = 32  # Chandrupatla iterations for nu_min


def _integrals(
    Qr_of: Callable[[Array, Array, Array], Array],
    lo: Array,
    hi: Array,
    D2: Array,
    th_end: Array,
    s_amp: Array | float,
) -> Array:
    """(I0, I1, I2, I3)(th_end): the integrals over theta from 0 to th_end.

    I0 = int p dtau, I1 = int dtau / (p (tau - D2)), I2 = int dtau / (p (tau
    - D2) tau) and I3 = int dtau / (p (tau - D2)^2), the last minus its
    near-focus part s_amp sin(theta / 2) / (D2 - tau) (s_amp = 0: none).
    ``th_end`` can carry a leading axis, and is signed: the integrands are
    even in theta, so the integrals are odd in it. A node with Qr <= 0 or
    non-finite contributes 0, as in gala and agama.
    """
    th = th_end[..., None] * _X
    wt = th_end[..., None] * _W
    s = jnp.sin(jnp.abs(th) / 2)  # sqrt(sn2), with a finite slope at th = 0
    sn2, cs2 = s * s, jnp.cos(th / 2) ** 2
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
            tau * rt / atmd - s_amp * s / atmd,
        ]
    )
    return jnp.sum(jnp.where(ok, v, 0.0) * wt, axis=-1)


def _qr(
    F_of: Callable[[Array], Array],
    dF_of: Callable[[Array], Array],
    lo: Array,
    hi: Array,
) -> Callable[[Array, Array, Array], Array]:
    """Return the generic Qr = F tau / ((tau - lo)(hi - tau)) at the nodes.

    Within 1e-8 w of an end it is the limit there, F'(lo) lo / w (lo = 0:
    F(0) / w) or -F'(hi) hi / w, where F/(tau - end) cancels: finite values
    and tangents at a turning point. The full-range nodes stay clear of it.
    """
    w = hi - lo
    ws = jnp.where(w > 0, w, 1.0)
    q_lo = jnp.where(lo > 0, dF_of(lo) * lo, F_of(lo)) / ws
    q_hi = -dF_of(hi) * hi / ws

    def Qr(tau: Array, sn2: Array, cs2: Array) -> Array:
        den = w * w * sn2 * cs2  # (tau - lo)(hi - tau), 0 on a shell or planar lane
        ok = (den != 0) & (jnp.minimum(sn2, cs2) >= 1e-8)
        q = F_of(tau) * tau / jnp.where(ok, den, 1.0)
        q_end = jnp.where(w > 0, jnp.where(sn2 <= cs2, q_lo, q_hi), jnp.nan)
        return jnp.where(ok, q, q_end)

    return Qr


def _theta(
    Qr: Callable[[Array, Array, Array], Array],
    tau: Array,
    uvq: Array,
    lo: Array,
    hi: Array,
) -> Array:
    """Signed theta of the phase point, in (-pi, pi], smooth at the ends.

    tau = lo cos^2(theta / 2) + hi sin^2(theta / 2), and theta has the sign
    of tau-dot. sin(theta) = 2 sqrt((tau - lo)(hi - tau)) / w is formed as
    2 uvq / (w sqrt(Qr(tau))), with ``uvq`` = tau-dot (lam - |nu|) / sqrt(8)
    on the lambda branch and sigma sigma-dot (lam - |nu|) / sqrt(2) on the nu
    branch (uvq^2 = Qr (tau - lo)(hi - tau) at the phase point):
    linear in the velocities at a turning point and at z = 0, where a square
    root of tau - lo or hi - tau has an infinite slope.
    """
    w = hi - lo
    ws = jnp.where(w > 0, w, 1.0)
    sn2 = jnp.clip((tau - lo) / ws, 0.0, 1.0)
    cs2 = jnp.clip((hi - tau) / ws, 0.0, 1.0)
    q = Qr(tau, sn2, cs2)
    q = jnp.where(jnp.isfinite(q) & (q > 0), q, 1.0)
    # w = 0 (shell or planar branch): theta = 0, off arctan2(0, 0), whose
    # partials are 0/0 even when masked
    deg = ~(w > 0)
    th = jnp.arctan2(
        jnp.where(deg, 0.0, 2 * uvq / jnp.sqrt(q)),
        jnp.where(deg, 1.0, hi + lo - 2 * tau),
    )
    # at tau = hi with tau-dot = -0, arctan2 gives -pi: the same point as pi
    return jnp.where(th == -jnp.pi, th + 2 * jnp.pi, th)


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
) -> tuple[Array, Array, Array, Array]:
    """(J, theta, Omega, ok) of one lane, (R, phi, z) order, from its final limits.

    ``ok`` is False where Omega is undefined (det = 0: an orbit held on the
    axis inside the foci, whose lambda stays at D2); the outputs are then
    finite placeholders, for NaN-free gradients once masked.
    """
    iom: IOM = integrals_of_motion(phi, w6, D2)
    F: Fset = make_F(phi, iom)
    Lz = iom.Lz

    # Qr on each branch: the core's series, or F at the nodes. The unused
    # coefficients (NaN off their lanes) are zeroed: NaN-free gradients.
    ser_l, ser_n = tay.use_l | shell, (tay.use_n | planar) & crossing
    m, c2, c3, c4 = (jnp.where(ser_l, c, 0.0) for c in (tay.m, tay.c2, tay.c3, tay.c4))
    F2, F4 = (jnp.where(ser_n, c, 0.0) for c in (tay.F2, tay.F4))
    Ql_gen = _qr(F.F_lam, F.dF_lam, lmin, lmax)
    Qn_gen = _qr(F.F_nu, F.dF_nu, nmin, nmax)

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

    def sing_int(th_e: Array | float) -> Array:  # its integral from 0 to tau(th_e)
        # nu_min = 0 on these lanes, so sqrt(nu_max - tau) = sqrt(nu_max)
        # cos(th / 2): smooth at the turning point, where a sqrt of
        # nu_max - tau has an infinite slope
        # (odd in th_e, as `_integrals`)
        c = safe_sqrt(nmax / dmn_)
        d = jnp.arctan(c) - jnp.arctan(c * jnp.cos(th_e / 2))
        return amp * jnp.sign(th_e) * d

    lmn = iom.lam - iom.absnu
    uv_l = iom.lamdot * lmn / jnp.sqrt(8.0)
    uv_n = iom.sigma * iom.sigdot * lmn / jnp.sqrt(2.0)
    th_l = _theta(Ql, iom.lam, uv_l, lmin, lmax)
    th_n = _theta(Qn, iom.absnu, uv_n, nmin, nmax)
    th_l, th_n = jnp.where(shell, 0.0, th_l), jnp.where(planar, 0.0, th_n)
    # separate calls, so that XLA drops the angle quadrature when only the
    # actions are used
    pi = jnp.asarray(jnp.pi, D2.dtype)
    Il = _integrals(Ql, lmin, lmax, D2, pi, 0.0)
    In = _integrals(Qn, nmin, nmax, D2, pi, s_amp)
    Sl = _integrals(Ql, lmin, lmax, D2, th_l, 0.0)
    Sn = _integrals(Qn, nmin, nmax, D2, th_n, s_amp)

    # Actions and their (E, I3, L_z) derivatives (Sanders A1, A4-A9). A lane
    # that does not cross the plane covers [nu_min, nu_max] once per z period.
    cz = jnp.where(crossing, 2.0, 1.0)
    Jr, Jz = Il[0] / pi, cz * In[0] / pi
    dJr = jnp.stack([Il[1], -Il[2], -Lz * Il[3]]) / (4 * pi)
    dJz = cz * jnp.stack([In[1], -In[2], -Lz * (In[3] + sing_int(pi))]) / (4 * pi)

    det = dJr[0] * dJz[1] - dJr[1] * dJz[0]
    ok = jnp.isfinite(det) & (det != 0)
    det = jnp.where(ok, det, 1.0)
    Om = jnp.stack(
        [
            dJz[1] / det,
            (dJr[1] * dJz[2] - dJr[2] * dJz[1]) / det,
            -dJr[1] / det,
        ]
    )
    dI3dJ = jnp.stack([-dJz[0], -(dJr[0] * dJz[2] - dJr[2] * dJz[0]), dJr[0]]) / det

    # Angles (Sanders A3, A10-A12)
    # phi, and on the axis the azimuth of v_xy (the C++'s v_R = |v_xy|)
    x, y, z, vx, vy, vz = w6
    R2 = x * x + y * y
    ax = R2 == 0
    px, py = jnp.where(ax, vx, x), jnp.where(ax, vy, y)
    pz = (px == 0) & (py == 0)
    phi_ = jnp.arctan2(jnp.where(pz, 0.0, py), jnp.where(pz, 1.0, px))
    dSdE = (Sl[1] + Sn[1]) / 4
    dSdI3 = -(Sl[2] + Sn[2]) / 4
    dSdLz = phi_ - Lz * (Sl[3] + Sn[3] + sing_int(th_n)) / 4
    # theta_z = 0 where z crosses the plane upwards
    # (at rest below the plane, sigma-dot = 0 and _theta's arctan2 gives +pi:
    # z is moving up from there, as for sigma-dot < 0)
    down = (iom.sigdot < 0) | ((iom.sigdot == 0) & (iom.sigma < 0))
    add_z = jnp.where(crossing & down, jnp.pi, 0.0)
    # L_z = 0: theta_phi is the longitude of the ascending node, phi or phi +
    # pi by the sense of the motion in the meridional plane (z v_R - R v_z)
    # (a sign only: no gradient)
    xs, ys, zs, vxs, vys, vzs = sg(w6)
    Rs = jnp.sqrt(jnp.where(ax, 1.0, R2))
    vRs = jnp.where(ax, jnp.sqrt(vxs * vxs + vys * vys), (xs * vxs + ys * vys) / Rs)
    Rs = jnp.where(ax, 0.0, Rs)
    node = jnp.where((Lz == 0) & (zs * vRs - Rs * vzs > 0), jnp.pi, 0.0)
    th = dSdE * Om + dSdI3 * dI3dJ + jnp.stack([0.0, dSdLz + node, add_z])
    # Undefined angles follow `isochrone_actions_angles_freqs`: theta_R = 0
    # on a shell (zero gradient), theta_z by its psi = pi/2 rule (in-plane
    # gradient of the phase, zero out of the plane).
    th = th.at[0].set(jnp.where(shell, 0.0, th[0]))
    th = th.at[2].set(jnp.where(planar, th[2] + jnp.pi / 2, th[2]))

    J = jnp.stack([Jr, Lz, Jz])
    return J, mod_2pi(th), Om, ok


def _fsets(
    phi: Callable[..., Array],
    phiz: Callable[..., Array],
    w6: Array,
    D2: Array,
    t: Array,
) -> tuple[Callable[[Array, Array], Array], IOM, Fset, Fset]:
    """One lane's frozen potential and integrals, and its live and frozen F."""

    def ph(R: Array, z: Array) -> Array:
        return phi(R, z, t)

    def phz(R: Array, z: Array) -> Array:
        return phiz(R, z, sg(t))

    iomz = integrals_of_motion(phz, sg(w6), D2)
    F = make_F(ph, integrals_of_motion(ph, w6, D2))
    return phz, iomz, F, make_F(phz, iomz)


def _limits(
    phi: Callable[..., Array],
    phiz: Callable[..., Array],
    w6: Array,
    D2: Array,
    t: Array,
    phi_inf: Array | None,
) -> tuple[Any, Array, Array]:
    """One lane's limits (simple-root tangents), and F(0), its roundoff."""
    phz, iomz, F, Fz = _fsets(phi, phiz, w6, D2, t)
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
    _, iomz, F, Fz = _fsets(phi, phiz, w6, D2, t)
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
) -> tuple[Array, Array, Array]:
    """(J, theta, Omega) of a flat (N,) batch, each (N, 3) in (R, phi, z) order.

    ``phi(R, z, t)`` is the live potential and ``phiz`` the same with its
    parameters stop-gradiented (`phi_rz` of the potential and of
    ``jax.tree.map(stop_gradient, pot)``). ``w6`` (N, 6) and ``D2``, ``t``,
    ``phi_inf`` (N,) are bare arrays, ``phi_inf`` None for `default_phi_inf`.
    Invalid and unbound lanes give NaN for all but J_phi.
    """
    lim, F0, n0 = jax.vmap(lambda w, d, t_, p: _limits(phi, phiz, w, d, t_, p))(
        w6, D2, t, phi_inf
    )
    tay = taylor_coeffs_batch(phi, w6, D2, lim, None, shell=True, t=t)  # noqa: S604

    # nu_min where the orbit does not reach the plane: F(0) = D2 I3 < 0,
    # beyond F's roundoff (a planar orbit has I3 = 0)
    crossing = lim.planar | ~(-SNAP_NOISE * n0 > F0)
    nmin = chunked_lanes(
        jax.vmap(lambda w, d, t_: _nu_min(phi, phiz, w, d, t_)),
        ~crossing,
        (w6, D2, t),
        jnp.zeros_like(D2),
        None,
    )

    # Lanes without finite limits (unbound, invalid), and orbits held on the
    # axis inside the foci (lambda stays at D2, so Omega is undefined), run on
    # a finite placeholder, so that their masked outputs pass zero, not NaN,
    # back in reverse mode.
    bad = ~(
        jnp.isfinite(tay.lam_min)
        & jnp.isfinite(tay.lam_max)
        & jnp.isfinite(lim.nu_max)
        & jnp.isfinite(nmin)
        & (tay.lam_max > D2)
    )

    def keep(x: Array, safe: float) -> Array:
        return jnp.where(bad, safe, x)

    J, th, Om, ok = jax.vmap(
        lambda w, d, t_, lo, hi, nlo, nhi, ty, sh, pl, cr: _lane(
            lambda R, z: phi(R, z, t_), w, d, lo, hi, nlo, nhi, ty, sh, pl, cr
        )
    )(
        jnp.where(bad[:, None], jnp.asarray(SAFE_W6, w6.dtype), w6),
        keep(D2, 1.0),
        t,
        keep(tay.lam_min, 1.5),
        keep(tay.lam_max, 2.5),
        keep(nmin, 0.0),
        keep(lim.nu_max, 0.5),
        tay._replace(use_l=tay.use_l & ~bad, use_n=tay.use_n & ~bad),
        lim.shell & ~bad,
        lim.planar & ~bad,
        crossing | bad,
    )
    bad = (bad | ~ok)[:, None]
    J = jnp.where(bad, J.at[:, 0].set(jnp.nan).at[:, 2].set(jnp.nan), J)
    # J_phi = L_z from the input: invalid lanes ran on a safe placeholder
    J = J.at[:, 1].set(w6[:, 0] * w6[:, 4] - w6[:, 1] * w6[:, 3])
    return J, jnp.where(bad, jnp.nan, th), jnp.where(bad, jnp.nan, Om)
