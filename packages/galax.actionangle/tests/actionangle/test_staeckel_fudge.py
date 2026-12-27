"""Tests for `galax.actionangle.staeckel_fudge` and its quadrature."""

import functools as ft

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.actionangle as ga
import galax.potential as gp
from ._fudge_mp import fudge_mp, kk_phi_mp
from ._helpers import (
    ISO,
    _kk,
    _mn,
    _phi,
    _scales,
    _vc,
    angle_diff,
    assert_cols_close,
    disk_points,
    flops,
    integrate,
    kk_delta,
)
from galax.actionangle._src._staeckel_aaf import staeckel_aaf
from galax.actionangle._src._utils import G_in_units

KK = _kk()
KK_DELTA = kk_delta(KK)  # sqrt(8): KK is a Staeckel potential with this Delta


@ft.cache
def _kk_mp_phi():
    t = u.Q(0.0, "Myr")
    GM = float(G_in_units(KK)) * float(KK.m_tot(t, ustrip="Msun"))
    return kk_phi_mp(GM, float(KK.a(t, ustrip="kpc")), float(KK.c(t, ustrip="kpc")))


def _circ(R, z_kick=0.0, e=0.0):
    """In-plane point at R with v_phi = v_c (1 + e) and v_z = z_kick."""
    vc = float(_vc(_phi(KK), R))
    return [R, 0.0, 0.0, 0.0, vc * (1 + e), z_kick]


# (x, y, z, vx, vy, vz) in kpc and kpc/Myr
KK_LANES = {
    "generic": [8.0, 0.5, 1.2, 0.03, 0.18, 0.05],
    "inner": [3.0, -1.0, -2.0, -0.1, 0.12, 0.2],
    "retrograde_down": [3.0, -1.0, -2.0, -0.1, -0.12, -0.2],
    "outer": [12.0, 0.0, 0.3, 0.01, 0.15, 0.02],
    "near_planar": [8.0, 0.0, 0.0, 0.0, 0.2, 1e-4],
    "near_circular": _circ(8.0, 0.02, 1e-4),
    "near_axis": [0.3, 0.0, 4.0, 0.0, 0.02, 0.05],
    "near_focus": [2.0, 0.0, 2.5, 0.0, 0.05, 0.0],
}


@ft.cache
def _kk_batch():
    """`staeckel_fudge` on all KK lanes in one call (bare arrays)."""
    w = np.asarray(list(KK_LANES.values()))
    res = ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA)
    return {
        k: tuple(np.asarray(x[i]) for x in (res.actions, res.angles, res.freqs))
        for i, k in enumerate(KK_LANES)
    }


@pytest.mark.parametrize("lane", list(KK_LANES))
def test_kk_matches_mpmath(lane):
    """KK at its own Delta: J_R, J_z and Omega against mpmath to rtol 1e-8.

    KK is a Staeckel potential in these coordinates, so the fudge's
    integrals are its exact actions (Sanders & Binney 2016, sec. 4.3.1). The
    reference evaluates them in mpmath from their definitions, with
    frequencies from central differences of the actions (`_fudge_mp`).
    """
    J, _, Om = _kk_batch()[lane]
    ref = fudge_mp(_kk_mp_phi(), KK_LANES[lane], KK_DELTA**2)
    got = np.array([J[0], J[2], *Om])
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=0)
    assert J[1] == pytest.approx(np.cross(KK_LANES[lane][:3], KK_LANES[lane][3:])[2])


SMALL_LZ_LANES = {  # (R, z, v_R, v_z)
    "inner": [1.0, 0.5, 0.05, 0.15],
    "near_axis": [0.3, 4.0, 0.05, 0.05],
    "plunging": [5.0, 1.0, -0.1, 0.1],
}


@pytest.mark.parametrize(  # tol: |got / mpmath - 1| of J_R, J_z, Omega_R, _phi, _z
    ("lane", "lz", "tol"),
    [(k, 0.01, [3e-5, 1e-8, 1e-8, 1e-3, 1e-8]) for k in SMALL_LZ_LANES]
    + [("near_axis", 1e-3, [1e-8, 1e-5, 1e-8, 1e-5, 1e-8])],
)
def test_kk_small_lz(lane, lz, tol):
    """The small-|L_z| limits in the notes: KK against mpmath.

    At L_z = 0.01, J_R and Omega_phi lose accuracy where lambda_min nears D2
    (measured worst 9.2e-6 and 5.5e-4 on these lanes); J_z, Omega_R and
    Omega_z keep rtol 1e-8. Near the axis at L_z = 1e-3, nu_max nears D2
    and J_z and Omega_phi lose accuracy instead (measured 4.5e-6 and 1.8e-6).
    """
    R, z, vR, vz = SMALL_LZ_LANES[lane]
    w6 = np.array([R, 0.0, z, vR, lz / R, vz])
    res = ga.staeckel_fudge(KK, w6[:3], w6[3:], 0.0, KK_DELTA)
    got = np.array([res.actions[0], res.actions[2], *res.freqs], float)
    ref = fudge_mp(_kk_mp_phi(), w6, KK_DELTA**2)
    np.testing.assert_array_less(np.abs(got / ref - 1), np.array(tol))


def _phi_disk_masses(R, z, t=0.0, sqrt=jnp.sqrt):
    """MN disk plus two Plummer masses on the z axis at z = +-1 (G = 1).

    With ``sqrt=mp.sqrt`` it is the mpmath reference (of the same float
    constants).
    """
    disk = -1.0 / sqrt(R * R + (1.0 + sqrt(z * z + 0.01)) ** 2)
    up = -0.5 / sqrt(R * R + (z - 1.0) ** 2 + 0.04)
    return disk + up - 0.5 / sqrt(R * R + (z + 1.0) ** 2 + 0.04)


def _phi_disk_masses_mp(R, z):
    import mpmath as mp

    return _phi_disk_masses(R, z, sqrt=mp.sqrt)


# Orbits around one of the two masses (I3 < 0: they never reach the plane),
# and one that crosses. D2 = 0.5.
NUMIN_LANES = {
    "above": [0.2, 0.0, 1.0, 0.1, 0.3, 0.1],
    "above_down": [0.1, 0.1, 0.9, 0.05, 0.2, -0.2],
    "below": [0.2, 0.0, -1.05, 0.1, 0.3, 0.1],
    "crossing": [0.5, 0.0, 0.3, 0.1, 0.4, 0.6],
}


def _numin_aaf(w):
    """`staeckel_aaf` of the disk plus masses at D2 = 0.5 and t = 0."""
    n = len(w)
    return staeckel_aaf(
        _phi_disk_masses,
        _phi_disk_masses,
        jnp.asarray(w),
        jnp.full(n, 0.5),
        jnp.zeros(n),
    )


@ft.cache
def _numin_batch():
    out = jax.jit(_numin_aaf)(jnp.asarray(list(NUMIN_LANES.values())))
    return {k: tuple(np.asarray(x[i]) for x in out) for i, k in enumerate(NUMIN_LANES)}


@pytest.mark.parametrize("lane", list(NUMIN_LANES))
def test_nu_min_matches_mpmath(lane):
    """Orbits that do not reach the plane: J_z over [nu_min, nu_max], to 1e-8.

    The disk plus two Plummer masses on the z axis has orbits around each
    mass with I3 < 0. Their nu range is [nu_min, nu_max], covered once per
    z period, so J_z = (1/pi) int p dnu. Checked against the mpmath fudge,
    with a plane-crossing lane in the same batch.
    """
    J, _, Om = _numin_batch()[lane]
    ref = fudge_mp(_phi_disk_masses_mp, NUMIN_LANES[lane], 0.5)
    np.testing.assert_allclose(np.array([J[0], J[2], *Om]), ref, rtol=1e-8, atol=0)


def _lane_jac(f, x0, rel):
    """Per-lane jacfwd, jacrev, five-point differences and output scale.

    ``f`` maps (n, k) inputs to (n, m) outputs, lane by lane; each result is
    (lane, output, input). The differences step ``rel`` of each input's
    `_scales` and run as one batch; the scale is each output's largest
    jacfwd entry.
    """
    n, k = x0.shape
    h = rel * np.stack([_scales(x) for x in x0])
    Jf, Jr = (np.asarray(jax.jit(jac(f))(x0)) for jac in (jax.jacfwd, jax.jacrev))
    # lane i's outputs depend on lane i's inputs only
    Jf, Jr = (np.stack([J[i, :, i] for i in range(n)]) for J in (Jf, Jr))
    xs = np.repeat(np.asarray(x0)[:, None, None], k, axis=1).repeat(4, axis=2)
    for j in range(k):
        xs[:, j, :, j] += np.array([2.0, 1.0, -1.0, -2.0]) * h[:, j, None]
    out = np.asarray(jax.jit(f)(jnp.asarray(xs.reshape(-1, k)))).reshape(n, k, 4, -1)
    fd = (-out[:, :, 0] + 8 * out[:, :, 1] - 8 * out[:, :, 2] + out[:, :, 3]) / (
        12 * h[:, :, None]
    )
    scale = np.broadcast_to(np.abs(Jf).max(axis=2, keepdims=True), Jf.shape)
    return Jf, Jr, fd.transpose(0, 2, 1), scale


def _rows3(J, th, Om):
    """J, cos and sin of the angles, and Omega: an angle at 0 or 2 pi is no change."""
    return jnp.concat([J, jnp.cos(th), jnp.sin(th), Om], axis=-1)


def _rows(res):
    return _rows3(res.actions, res.angles, res.freqs)


def test_nu_min_gradients():
    """On the nu_min lanes, jacfwd = jacrev = finite differences.

    In w6, and in a mass scale m on the potential, passed as its time
    argument: `staeckel_aaf` freezes t in ``phiz``, as `staeckel_fudge`
    freezes the potential's parameters, so m takes the same path. J, (cos,
    sin) of the angles and Omega. The five-point differences step 1e-3 of
    |q|, |v| or m and match to 3e-6 of each output's largest entry
    (measured 1.7e-7 in w6). Shorter steps are worse: the angles carry
    round-off of order 1e-10, which a step of 1e-6 turns into errors of
    order 1e-4 in the differences.
    """
    w = np.asarray(list(NUMIN_LANES.values()))
    n = len(w)
    x0 = jnp.asarray(np.concat([w, np.ones((n, 1))], axis=1))  # (w6, m)

    def phi(R, z, m):
        return m * _phi_disk_masses(R, z, 0.0)

    def f(x):
        return _rows3(*staeckel_aaf(phi, phi, x[:, :6], jnp.full(len(x), 0.5), x[:, 6]))

    Jf, Jr, fd, scale = _lane_jac(f, x0, 1e-3)
    assert np.isfinite(Jf).all()
    np.testing.assert_array_less(np.abs(Jf - Jr), 1e-9 * scale + 1e-300)
    np.testing.assert_array_less(np.abs(Jf - fd), 3e-6 * scale + 1e-9)


def test_time_reversal():
    """Reversing v keeps J_R, J_z and Omega and maps theta_R to -theta_R.

    theta_z goes to -theta_z on lanes that do not reach the plane (theta_z =
    0 at nu_min) and to pi - theta_z on one that crosses it (theta_z = 0
    going up). On the disk-plus-masses lanes, with two at rest in the meridional plane
    above and below it (both at turning points: theta_R = pi, theta_z = 0).
    """
    w = np.concat(
        [
            np.asarray(list(NUMIN_LANES.values())),
            [[0.2, 0.0, 1.0, 0.0, 0.3, 0.0], [0.2, 0.0, -1.0, 0.0, 0.3, 0.0]],
        ]
    )
    (Ja, ta, Oa), (Jb, tb, Ob) = (
        _numin_aaf(x) for x in (w, w * np.array([1, 1, 1, -1, -1, -1]))
    )
    np.testing.assert_allclose(
        np.asarray(Jb)[:, ::2], np.asarray(Ja)[:, ::2], rtol=1e-12
    )
    np.testing.assert_allclose(Ob[:, ::2], Oa[:, ::2], rtol=1e-12)
    ta, tb = np.asarray(ta), np.asarray(tb)
    cross = np.array([k == "crossing" for k in NUMIN_LANES] + [False, False])
    np.testing.assert_allclose(angle_diff(tb[:, 0], -ta[:, 0]), 0, atol=1e-12)
    want_z = np.where(cross, np.pi - ta[:, 2], -ta[:, 2])
    np.testing.assert_allclose(angle_diff(tb[:, 2], want_z), 0, atol=1e-12)
    np.testing.assert_allclose(angle_diff(ta[-2:, ::2], [np.pi, 0.0]), 0, atol=1e-12)


# Isochrone lanes, kpc and kpc/Myr. Radial orbits (pericentre inside the
# fallback Delta) are left out: see `staeckel_fudge`'s notes.
ISO_LANES = {
    "generic": [8.0, 0.5, 1.2, 0.03, 0.18, 0.05],
    "inner": [3.0, -1.0, -2.0, -0.1, 0.12, 0.2],
    "retrograde_down": [3.0, -1.0, -2.0, -0.1, -0.12, -0.2],
    "plane_up": [8.0, 0.0, 0.0, 0.0, 0.2, 0.03],
    "plane_down": [8.0, 0.0, 0.0, 0.0, 0.2, -0.03],
    "planar": [8.0, 0.0, 0.0, 0.05, 0.2, 0.0],
    "planar_retrograde": [8.0, 0.0, 0.0, 0.05, -0.2, 0.0],
    "meridional": [8.0, 0.0, 1.0, 0.05, 0.0, 0.1],
    "meridional_down": [8.0, 0.0, 1.0, 0.05, 0.0, -0.1],
    "axis": [0.0, 0.0, 5.0, 0.1, 0.0, 0.0],
}


@ft.cache
def _iso_batch():
    w = np.asarray(list(ISO_LANES.values()))
    q, p = u.Q(w[:, :3], "kpc"), u.Q(w[:, 3:], "kpc/Myr")
    t = u.Q(0.0, "Myr")
    return ga.staeckel_fudge(ISO, q, p, t, u.Q(0.0, "kpc")), (
        ga.isochrone_actions_angles_freqs(ISO, q, p, t)
    )


@pytest.mark.parametrize("i", range(len(ISO_LANES)), ids=list(ISO_LANES))
def test_isochrone_fallback(i):
    """Delta = 0 (the 1e-4 r fallback) against the exact isochrone.

    Actions and frequencies to rtol 1e-6 (of the largest action), angles to
    1e-6 rad, with the isochrone's conventions on its undefined angles:
    theta_z by its psi = pi/2 rule on planar orbits, and theta_phi the
    ascending node's longitude at L_z = 0. The bound is set by the
    fallback's Delta.
    """
    got, ex = _iso_batch()
    J, Jx = (u.ustrip("kpc2/Myr", r.actions[i]) for r in (got, ex))
    assert_cols_close(J, Jx, 1e-6)
    Om, Omx = (u.ustrip("rad/Myr", r.freqs[i]) for r in (got, ex))
    assert_cols_close(Om, Omx, 1e-6)
    dth = angle_diff(*(np.asarray(u.ustrip("rad", r.angles[i])) for r in (got, ex)))
    np.testing.assert_array_less(np.abs(dth), 1e-6)


def test_isochrone_circular_theta_r():
    """theta_R next to and on a circular orbit, as the isochrone's.

    At pericentre (|v| just above v_c) theta_R = 0 and its gradient is the
    isochrone's to 1e-6. On an inclined circular orbit theta_R = 0 with zero
    gradient, the isochrone's convention.
    """
    R = 8.0
    vc = float(_vc(_phi(ISO), R))
    q = jnp.asarray([R, 0.0, 0.0])

    def th_r(p, fn):
        return fn(p).angles[0]

    def fudge(p):
        return ga.staeckel_fudge(ISO, q, p, 0.0, 0.0)

    def exact(p):
        return ga.isochrone_actions_angles_freqs(ISO, q, p, 0.0)

    p = jnp.asarray([0.0, vc, 0.02])
    assert float(th_r(p, fudge)) == 0.0
    np.testing.assert_allclose(
        jax.grad(th_r)(p, fudge), jax.grad(th_r)(p, exact), rtol=1e-6, atol=1e-6
    )
    p = vc * jnp.asarray([0.0, np.cos(0.3), np.sin(0.3)])
    assert float(th_r(p, fudge)) == 0.0
    np.testing.assert_array_equal(jax.grad(th_r)(p, fudge), 0.0)


@pytest.mark.parametrize("lane", ["planar", "planar_retrograde"])
def test_isochrone_planar_theta_z_gradient(lane):
    """theta_z on a planar orbit has the isochrone's gradient in (q, p).

    jacfwd and jacrev to 1e-6: in the plane it follows the orbital phase (as
    five-point differences of theta_z do), out of the plane it is 0.
    """
    w0 = jnp.asarray(ISO_LANES[lane])

    def fudge(w):
        return ga.staeckel_fudge(ISO, w[:3], w[3:], 0.0, 0.0).angles[2]

    def exact(w):
        return ga.isochrone_actions_angles_freqs(ISO, w[:3], w[3:], 0.0).angles[2]

    want = jax.jacfwd(exact)(w0)
    assert np.abs(want).max() > 1  # the in-plane gradient is not 0
    for jac in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jac(fudge)(w0), want, rtol=1e-6, atol=1e-6)


def test_kk_angles_along_orbit():
    """theta(t) - theta(0) - Omega t stays within 1e-6 rad along a KK orbit."""
    w = np.asarray(KK_LANES["generic"])
    q, p, t = integrate(KK, w[:3], w[3:], 2000.0, n=50)
    res = ga.staeckel_fudge(KK, q, p, t, KK_DELTA)
    th, Om = np.asarray(res.angles), np.asarray(res.freqs)
    np.testing.assert_allclose(Om, np.broadcast_to(Om[0], Om.shape), rtol=1e-9)
    drift = angle_diff(th, th[:1] + Om[:1] * t[:, None])
    np.testing.assert_array_less(np.abs(drift), 1e-6)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_delta_gives_nan(bad):
    """A non-finite Delta gives NaN for everything but J_phi = L_z."""
    w = np.asarray(KK_LANES["generic"])
    res = ga.staeckel_fudge(KK, w[:3], w[3:], 0.0, bad)
    J = np.asarray(res.actions)
    assert np.isnan(J[[0, 2]]).all()
    assert J[1] == pytest.approx(w[0] * w[4] - w[1] * w[3])
    assert np.isnan(np.asarray(res.angles)).all()
    assert np.isnan(np.asarray(res.freqs)).all()


def test_nonpositive_delta_is_the_fallback():
    """Delta <= 0 is exactly Delta = 1e-4 r (gala's near-spherical fallback)."""
    w = np.asarray(KK_LANES["generic"])
    r = np.linalg.norm(w[:3])
    a = ga.staeckel_fudge(KK, w[:3], w[3:], 0.0, jnp.asarray([0.0, -1.0, 1e-4 * r]))
    for x in (a.actions, a.angles, a.freqs):
        np.testing.assert_array_equal(x[0], x[2])
        np.testing.assert_array_equal(x[1], x[2])


def test_z_mirror():
    """Mirroring (z, v_z) adds pi to theta_z and leaves the rest alone.

    Including a lane at rest in z below the plane.
    """
    w = np.asarray(
        [KK_LANES[k] for k in ("generic", "inner", "near_focus", "outer")]
        + [[5.0, 0.0, 1.0, 0.0, 0.2, 0.0]]
    )
    m = w * np.array([1, 1, -1, 1, 1, -1])
    a = ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA)
    b = ga.staeckel_fudge(KK, m[:, :3], m[:, 3:], 0.0, KK_DELTA)
    for f in ("actions", "freqs"):
        np.testing.assert_allclose(getattr(b, f), getattr(a, f), rtol=1e-12)
    th_a, th_b = np.asarray(a.angles), np.asarray(b.angles)
    np.testing.assert_allclose(angle_diff(th_b[:, :2], th_a[:, :2]), 0, atol=1e-12)
    np.testing.assert_allclose(
        angle_diff(th_b[:, 2], th_a[:, 2] + np.pi), 0, atol=1e-12
    )


def test_phi_inf():
    """A bound lane ignores phi_inf, and a Quantity phi_inf gives Quantities.

    phi_inf only moves orbits that reach the lambda_max guard; KK's true
    value is 0.
    """
    w = np.asarray(KK_LANES["generic"])
    a = ga.staeckel_fudge(KK, w[:3], w[3:], 0.0, KK_DELTA)
    b = ga.staeckel_fudge(KK, w[:3], w[3:], 0.0, KK_DELTA, phi_inf=0.0)
    for f in ("actions", "angles", "freqs"):
        np.testing.assert_array_equal(getattr(b, f), getattr(a, f))
    c = ga.staeckel_fudge(
        KK, w[:3], w[3:], 0.0, KK_DELTA, phi_inf=u.Q(0.0, "kpc2/Myr2")
    )
    assert str(c.actions.unit) == "kpc2 / Myr"
    np.testing.assert_array_equal(u.ustrip("kpc2/Myr", c.actions), a.actions)


def test_non_axisymmetric_symmetry_raises():
    """A potential declaring a symmetry without z-rotation raises ValueError."""
    pot = gp.TriaxialHernquistPotential(
        m_tot=u.Q(1e11, "Msun"), r_s=u.Q(5.0, "kpc"), q1=0.9, q2=0.8, units="galactic"
    )
    assert pot.spatial_symmetry == gp.SpatialSymmetry.PLANE_REFLECTION
    with pytest.raises(ValueError, match="rotation about z"):
        ga.staeckel_fudge(pot, jnp.ones(3), jnp.ones(3), 0.0, 1.0)


def test_quantities_and_w_overload():
    """Quantity in, Quantity out; the (pot, w) overload agrees bitwise."""
    import galax.coordinates as gc

    w = np.asarray(KK_LANES["generic"])
    q, p = u.Q(w[:3], "kpc"), u.Q(w[3:], "kpc/Myr")
    t, d = u.Q(0.0, "Myr"), u.Q(KK_DELTA, "kpc")
    a = ga.staeckel_fudge(KK, q, p, t, d)
    b = ga.staeckel_fudge(KK, gc.PhaseSpaceCoordinate(q=q, p=p, t=t), d)
    assert str(a.actions.unit) == "kpc2 / Myr"
    assert str(a.angles.unit) == "rad"
    for f in ("actions", "angles", "freqs"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.unit == y.unit
        np.testing.assert_array_equal(u.ustrip(x.unit, x), u.ustrip(y.unit, y))


def _aaf_rows(pot, w6s, delta):
    """`_rows` of `staeckel_fudge` on a batch."""
    return _rows(ga.staeckel_fudge(pot, w6s[:, :3], w6s[:, 3:], 0.0, delta))


GRAD_LANES = ["generic", "inner", "near_planar", "near_circular", "near_axis"]


def test_gradients_match_finite_differences():
    """Jacfwd = jacrev, and both match finite differences, in (w6, Delta).

    On generic, near-planar, near-circular and near-axis KK lanes. The
    five-point differences step 1e-5 of each input's scale (|q|, |v|,
    Delta), and match to 3e-5 of each output's largest entry plus 1e-9
    (near-planar z moves within 1e-3 of the plane). On the near-circular
    lane the bound is 3e-4: there the differences are the inaccurate side.
    Omega_R carries round-off of order 2e-11, which over the velocity step
    of 2e-6 is 1e-5 of its largest derivative, and a longer step would
    cross the near-shell structure in v_R (e v = 2e-5). Its d Omega_R / d v_z
    and d Omega_R / d v_phi agree with five-point differences of the mpmath
    fudge, so the gap is in the float64 differences. When the input is
    jittered by 1e-14, the float64 differences of these two scatter by
    3e-5 of the largest derivative (one standard deviation) and stay within
    1e-4 of it, so 3e-4 leaves a margin of 3.
    jacfwd = jacrev to 1e-9 of each output's largest entry, and to 1e-6 on
    the near-circular lane (e = 1e-4): there Omega_R's derivatives go
    through the near-shell quartic in F, and jacfwd and jacrev split by up
    to 7e-8 (measured for e from 1e-3 to 1e-5).
    """
    w6s = jnp.asarray([KK_LANES[k] for k in GRAD_LANES])
    n = len(w6s)
    d = jnp.full(n, KK_DELTA)

    def f(x):  # x: (n, 7) = (w6, Delta)
        return _aaf_rows(KK, x[:, :6], x[:, 6])

    x0 = jnp.concat([w6s, d[:, None]], axis=-1)
    Jf, Jr, fd, scale = _lane_jac(f, x0, 1e-5)
    assert np.isfinite(Jf).all()
    assert np.isfinite(Jr).all()
    circ = (np.asarray(GRAD_LANES) == "near_circular")[:, None, None]
    np.testing.assert_array_less(
        np.abs(Jf - Jr), np.where(circ, 1e-6, 1e-9) * scale + 1e-300
    )
    np.testing.assert_array_less(
        np.abs(Jf - fd), np.where(circ, 3e-4, 3e-5) * scale + 1e-9
    )


def test_gradient_wrt_potential_parameter():
    """d/dm_tot of the KK actions: jacfwd = jacrev = central differences."""
    w = jnp.asarray(KK_LANES["generic"])

    def f(m):
        pot = _kk(m)
        return _aaf_rows(pot, w[None], jnp.asarray([KK_DELTA]))[0]

    m0 = 1e11
    gf = np.asarray(jax.jit(jax.jacfwd(f))(m0))
    gr = np.asarray(jax.jit(jax.jacrev(f))(m0))
    h = 1e-6 * m0
    fd = (np.asarray(f(m0 + h)) - np.asarray(f(m0 - h))) / (2 * h)
    s = np.abs(gf).max()
    np.testing.assert_array_less(np.abs(gf - gr), 1e-9 * s)
    np.testing.assert_array_less(np.abs(gf - fd), 1e-5 * s)


def _hole_pot():
    """MN disk plus a 4e6 Msun point mass at the centre."""
    return gp.CompositePotential(
        disk=gp.MiyamotoNagaiPotential(
            m_tot=u.Q(6e10, "Msun"),
            a=u.Q(3.0, "kpc"),
            b=u.Q(0.3, "kpc"),
            units="galactic",
        ),
        bh=gp.KeplerPotential(m_tot=u.Q(4e6, "Msun"), units="galactic"),
    )


EDGE_LANES = {  # (pot, w6, delta)
    "shell": (KK, _circ(8.0), KK_DELTA),
    "planar": (KK, [8.0, 0.0, 0.0, 0.05, 0.2, 0.0], KK_DELTA),
    "lz0": (KK, [8.0, 0.0, 1.0, 0.05, 0.0, 0.1], KK_DELTA),
    "axis": (KK, [0.0, 0.0, 4.0, 0.05, 0.0, 0.02], KK_DELTA),
    "axis_hole": (_hole_pot(), [0.0, 0.0, 1.0, 0.0, 0.0, 0.1], 2.0),
    "unbound": (KK, [8.0, 0.0, 1.0, 0.0, 2.0, 0.0], KK_DELTA),
    "nan_delta": (KK, KK_LANES["generic"], np.nan),
}


NAN_LANES = ("axis_hole", "unbound", "nan_delta")


@pytest.mark.parametrize("lane", list(EDGE_LANES))
def test_edge_lanes_finite_gradients(lane):
    """Edge lanes, each batched with a generic lane: finite gradients.

    The NaN lanes (an orbit held on the axis inside the foci, unbound, NaN
    Delta) give NaN for all but J_phi, whose gradient stays finite, and
    they leave the generic lane's gradients finite and independent of them.
    """
    pot, w, delta = EDGE_LANES[lane]
    w6s = jnp.asarray([KK_LANES["generic"], w])
    d = jnp.asarray([KK_DELTA, delta])

    def f(w6):
        res = ga.staeckel_fudge(pot, w6[:, :3], w6[:, 3:], 0.0, d)
        return jnp.concat([res.actions, res.angles, res.freqs], axis=-1)

    val = np.asarray(f(w6s))
    assert np.isfinite(val[0]).all()
    if lane in NAN_LANES:
        assert np.isnan(np.delete(val[1], 1)).all()
    else:
        assert np.isfinite(val[1]).all()
    for jac in (jax.jacfwd, jax.jacrev):
        J = np.asarray(jac(f)(w6s))  # (lane, output, lane, input)
        assert np.isfinite(J[0, :, 0]).all()
        assert (J[0, :, 1] == 0).all()
        if lane in NAN_LANES:
            assert np.isfinite(J[1, 1, 1]).all()  # J_phi
        else:
            assert np.isfinite(J[1, :, 1]).all()


def test_nan_lanes_keep_parameter_gradients():
    """A NaN lane in the batch leaves d/dm_tot of the others finite."""
    lanes = [EDGE_LANES[k] for k in NAN_LANES]
    w6s = jnp.asarray([KK_LANES["generic"]] + [w for _, w, _ in lanes])
    d = jnp.asarray([KK_DELTA] + [delta for _, _, delta in lanes])

    def f(m):
        pot = _kk(m)
        res = ga.staeckel_fudge(pot, w6s[:, :3], w6s[:, 3:], 0.0, d)
        return jnp.concat([res.actions[0], res.angles[0], res.freqs[0]])

    assert np.isfinite(np.asarray(jax.jacfwd(f)(1e11))).all()
    assert np.isfinite(np.asarray(jax.jacrev(f)(1e11))).all()


@pytest.mark.array_compare(
    file_format="text",
    reference_dir="reference/staeckel_fudge",
    write_kwargs={"fmt": "%.17g"},
    # near_circular Omega_R moves by up to 3e-9 under 1e-15 relative input
    # jitter, so CPUs differ by about 1e-9; every other entry moves by under
    # 2e-9, and entries near 0 are round-off of 1e-15 or less
    rtol=1e-8,
    atol=1e-13,
)
def test_drift_reference():
    """J, cos and sin of theta, and Omega on the KK lanes and eight MW2022 points.

    Each row is (J_R, J_phi, J_z, cos theta_R, cos theta_phi, cos theta_z,
    sin ..., Omega_R, Omega_phi, Omega_z) in kpc, Myr and rad, written in
    full precision. Guards galax's own output against drift, not its
    accuracy.
    """
    w = np.asarray(list(KK_LANES.values()))
    kk = ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA)
    q, p = disk_points(8, seed=11)
    mw = ga.staeckel_fudge(gp.MilkyWayPotential2022(), q, p, 0.0, 1.5)
    return np.asarray(jnp.concat([_rows(r) for r in (kk, mw)]))


def _fudge_flops(consume, n=4):
    """XLA flops per point of the jitted value-and-gradient of `staeckel_fudge`."""
    pot = _mn()
    q, p = disk_points(n, seed=2)
    w6s = jnp.asarray(np.concat([q, p], axis=1))

    def f(w6s):
        res = ga.staeckel_fudge(pot, w6s[:, :3], w6s[:, 3:], 0.0, 2.0)
        return jnp.nansum(consume(res))

    return flops(f, w6s) / n


def test_flops():
    """Value and gradient stay under a flop bound; actions alone cost less.

    Measured on Miyamoto-Nagai: 305k flops per point in all and 242k for
    the actions alone, where XLA drops the angle quadrature (0.79 of the
    whole). Stacking the action and angle integrals into one call would
    stop XLA from dropping it.
    """
    full = _fudge_flops(lambda r: r.actions.sum() + r.angles.sum() + r.freqs.sum())
    acts = _fudge_flops(lambda r: r.actions[:, ::2].sum())
    assert full < 330_000, full
    assert acts < 0.85 * full, (acts, full)


def test_batch_and_jit_independent():
    """Each KK lane alone, and the batch under an outer jit or vmap, equal it.

    To 1e-9 of each output's largest value (measured 7.7e-13 alone and
    3.3e-12 under jit: not bitwise, since XLA fuses differently).
    near_circular Omega_R moves by 7e-10 of its column's largest value
    under 1e-15 relative input jitter, so fused round-off can reach that.
    """
    w = jnp.asarray(list(KK_LANES.values()))
    ref = _rows(ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA))
    alone = np.concat(
        [
            _rows(
                ga.staeckel_fudge(KK, w[i : i + 1, :3], w[i : i + 1, 3:], 0.0, KK_DELTA)
            )
            for i in range(len(w))
        ]
    )
    assert_cols_close(alone, ref, 1e-9)
    jitted = jax.jit(lambda w: ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA))
    assert_cols_close(_rows(jitted(w)), ref, 1e-9)
    vmapped = jax.vmap(lambda x: ga.staeckel_fudge(KK, x[:3], x[3:], 0.0, KK_DELTA))
    assert_cols_close(_rows(vmapped(w)), ref, 1e-9)


@pytest.mark.parametrize("units", ["si", "solarsystem"])
def test_independent_of_units(units):
    """KK in SI or solar-system units equals kpc-Myr-Msun.

    To 2e-9 of each output's largest value (measured 4.5e-10 in SI, on
    Omega_R; 3.3e-11 in solar-system units). Angles compare through their cos
    and sin: three lanes start at an angle of 0, where round-off can give 2 pi.
    """
    w = np.asarray(list(KK_LANES.values()))
    ref = _rows(ga.staeckel_fudge(KK, w[:, :3], w[:, 3:], 0.0, KK_DELTA))
    pot = gp.KuzminKutuzovPotential(
        m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), c=u.Q(1.0, "kpc"), units=units
    )
    res = ga.staeckel_fudge(
        pot,
        u.Q(w[:, :3], "kpc"),
        u.Q(w[:, 3:], "kpc/Myr"),
        u.Q(0.0, "Myr"),
        u.Q(KK_DELTA, "kpc"),
    )
    out = _rows3(
        u.ustrip("kpc2/Myr", res.actions),
        u.ustrip("rad", res.angles),
        u.ustrip("rad/Myr", res.freqs),
    )
    assert_cols_close(out, ref, 2e-9)


@pytest.mark.parametrize(
    ("name", "w0", "jr_tol", "jz_tol"),
    [
        ("MN", [8.0, 0.0, 0.5, 0.02, 0.2, 0.03], 0.1, 0.01),
        ("MW2022", [8.0, 0.0, 0.3, 0.02, 0.22, 0.02], 0.03, 0.01),
    ],
)
def test_actions_conserved_along_orbit(name, w0, jr_tol, jz_tol):
    """The fudge in non-Staeckel potentials: actions along an orbit.

    Over 2 Gyr (400 samples), with Delta the median `staeckel_fudge_delta`
    along the orbit, (max - min) / mean of J_R and J_z stays under the
    bound. Measured: J_R 6.2e-2 (MN) and 1.6e-2 (MW2022), J_z 2.4e-3 and
    3.7e-3. This checks the method, not the quadrature.
    """
    pot = _mn() if name == "MN" else gp.MilkyWayPotential2022()
    q, p, t = integrate(pot, np.asarray(w0[:3]), np.asarray(w0[3:]), 2000.0, n=400)
    delta = np.nanmedian(np.asarray(ga.staeckel_fudge_delta(pot, q, t)))
    J = np.asarray(ga.staeckel_fudge(pot, q, p, t, delta).actions)
    spread = (J.max(axis=0) - J.min(axis=0)) / np.abs(J.mean(axis=0))
    assert spread[0] < jr_tol, spread
    assert spread[2] < jz_tol, spread
