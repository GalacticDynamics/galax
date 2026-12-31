"""mpmath Staeckel-fudge actions and frequencies (test reference).

The fudge's integrals for one phase point, from their definitions
(Binney 2012; Sanders 2012, eqs. A1), in ``mpmath`` with no code shared with
`galax.actionangle`. In prolate coordinates with focal distance^2 D2, on the
lambda line (fixed nu) and the nu line (fixed lambda) through the point,

    F(tau) = (E tau - I - Phi(R, z) (tau - tau_other)) (tau - D2) - L_z^2 tau / 2,
    p^2 = F / (2 (tau - D2)^2 tau),

with I = Phi |nu| + K on the lambda line and Phi lambda + K on the nu line,
K = ((z v_phi)^2 + (R v_z - z v_R)^2 + v_z^2 D2) / 2. J_R = (1/pi) int p
dtau between the lambda roots; J_z = (2/pi) int p dtau from 0 to nu_max for
an orbit that crosses the plane (F(0) > 0), else (1/pi) between nu_min and
nu_max. For a Staeckel potential in these coordinates (Kuzmin-Kutuzov with
D2 = a^2 - c^2) these are its exact actions.

The frequencies are the first row of the inverse of d(J_R, J_phi, J_z) /
d(E, I3, L_z), here from central differences of the action integrals (I3
shifts both lines' I alike), so they do not use the derivative integrals
(Sanders A4-A9) of the code under test.
"""

__all__ = ["fudge_mp", "kk_phi_mp"]

from collections.abc import Callable

import mpmath as mp
import numpy as np

DPS = 30


def kk_phi_mp(GM: float, a: float, c: float) -> Callable:
    """Return the Kuzmin-Kutuzov potential Phi(R, z) in mpmath."""
    GM, a2, c2 = mp.mpf(GM), mp.mpf(a) ** 2, mp.mpf(c) ** 2

    def phi(R, z):
        s = mp.sqrt(a2 * c2 + c2 * R * R + a2 * z * z)
        return -GM / mp.sqrt(R * R + z * z + a2 + c2 + 2 * s)

    return phi


def _root(F, lo, hi):
    """Return the root of F in [lo, hi] (F changes sign there), by bisection."""
    flo = F(lo)
    for _ in range(int(3.4 * mp.mp.dps) + 10):
        m = (lo + hi) / 2
        if (F(m) > 0) == (flo > 0):
            lo, flo = m, F(m)
        else:
            hi = m
    return (lo + hi) / 2


def _hump(F, lo, hi, t0):
    """Return (a, b), the roots of F around its maximum on [lo, hi] (grid, then F' = 0).

    An end where F > 0 is its own end.
    """
    grid = sorted([lo + (hi - lo) * k / 100 for k in range(1, 100)] + [t0])
    k = max(range(len(grid)), key=lambda i: F(grid[i]))
    if 0 < k < len(grid) - 1:  # refine on F' = 0 between the grid neighbours
        tm = _root(lambda t: mp.diff(F, t), grid[k - 1], grid[k + 1])
    else:
        tm = grid[k]
    a = lo if F(lo) > 0 else _root(F, lo, tm)
    b = hi if F(hi) > 0 else _root(F, tm, hi)
    return a, b


def _actions(phi, D2, E, Il, In, Lz, pt):
    """(J_R, J_z) for the integrals (E, I_lam, I_nu, L_z) on the lines of pt."""
    lam, absnu, Delta = pt
    dmn = D2 - absnu

    def Fl(t):
        R, z = mp.sqrt((t - D2) * dmn) / Delta, mp.sqrt(t * absnu) / Delta
        return (E * t - Il - phi(R, z) * (t - absnu)) * (t - D2) - Lz**2 * t / 2

    def Fn(t):
        R, z = mp.sqrt((lam - D2) * (D2 - t)) / Delta, mp.sqrt(lam * t) / Delta
        return (E * t - In - phi(R, z) * (t - lam)) * (t - D2) - Lz**2 * t / 2

    def p(F):
        return lambda t: mp.sqrt(max(F(t), 0) / (2 * (t - D2) ** 2 * t))

    hi = 2 * lam
    while Fl(hi) > 0:
        hi *= 2
    lmin, lmax = _hump(Fl, D2, hi, lam)
    JR = mp.quad(p(Fl), [lmin, lmax]) / mp.pi
    if Fn(0) > 0:  # crosses the plane
        numax = _root(Fn, mp.mpf(0), D2)
        Jz = 2 * mp.quad(p(Fn), [0, numax]) / mp.pi
    else:
        numin, numax = _hump(Fn, mp.mpf(0), D2, absnu)
        Jz = mp.quad(p(Fn), [numin, numax]) / mp.pi
    return JR, Jz


def fudge_mp(phi: Callable, w6, D2: float) -> np.ndarray:
    """(J_R, J_z, Omega_R, Omega_phi, Omega_z) of the fudge at one point.

    ``phi(R, z)`` is the potential in mpmath (even in z), ``w6`` = (x, y, z,
    vx, vy, vz) with R > 0 and L_z != 0.
    """
    with mp.workdps(DPS):
        D2 = mp.mpf(D2)
        Delta = mp.sqrt(D2)
        x, y, z, vx, vy, vz = (mp.mpf(float(v)) for v in np.asarray(w6))
        R = mp.sqrt(x * x + y * y)
        vR, Lz = (x * vx + y * vy) / R, x * vy - y * vx
        dif = R * R + z * z - D2
        sqD = mp.sqrt(dif**2 + 4 * R * R * D2)
        lam, absnu = D2 + (sqD + dif) / 2, D2 - (sqD - dif) / 2
        Phi = phi(R, z)
        E = Phi + (vx * vx + vy * vy + vz * vz) / 2
        K = ((z * Lz / R) ** 2 + (R * vz - z * vR) ** 2 + vz * vz * D2) / 2
        Il, In = Phi * absnu + K, Phi * lam + K
        pt = (lam, absnu, Delta)
        JR, Jz = _actions(phi, D2, E, Il, In, Lz, pt)

        # d(J_R, J_z)/d(E, I3, L_z) by central differences, steps 1e-8 of each
        # integral's scale (K for I3); J_phi = L_z
        jac = mp.matrix(3, 3)
        for col, scale in enumerate((abs(E), abs(K), abs(Lz))):
            h = mp.mpf("1e-8") * scale
            d = [h if k == col else 0 for k in range(3)]
            Jp = _actions(phi, D2, E + d[0], Il + d[1], In + d[1], Lz + d[2], pt)
            Jm = _actions(phi, D2, E - d[0], Il - d[1], In - d[1], Lz - d[2], pt)
            jac[0, col] = (Jp[0] - Jm[0]) / (2 * h)
            jac[2, col] = (Jp[1] - Jm[1]) / (2 * h)
        jac[1, 0], jac[1, 1], jac[1, 2] = 0, 0, 1
        inv = jac**-1  # Omega_i = dE/dJ_i: the first row
        return np.array([float(JR), float(Jz), *(float(inv[0, k]) for k in range(3))])
