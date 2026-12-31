"""Tests for `galax.potential.solve` with `EllipsoidalQuadrature`."""

from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest
from unxts.parametric import ParametricQuantity

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.base import default_constants

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5.0, "kpc")
T0 = u.Q(0.0, "Gyr")
SOLVER = gp.solvers.EllipsoidalQuadrature()

# (potential class, density class, parameters, bound on the potential and the
# gradient at unit axis ratios). The bounds are 2.5x or more over the largest
# relative error of 400 points from 0.01 to 100 r_s in random directions. Most
# are rounding in the identity Psi = -(Phi + r Phi') / 2 pi G, which cancels far
# out. Jaffe's Psi diverges logarithmically at the centre; the graded rule's
# error there is the same at every position, so it is a constant offset and
# leaves the gradient alone.
PAIRS = [
    (gp.BurkertPotential, gp.BurkertDensity, {"m": M, "r_s": RS}, 1e-12),
    (gp.GaussianPotential, gp.GaussianDensity, {"m_tot": M, "r_s": RS}, 1e-12),
    (gp.HernquistPotential, gp.HernquistDensity, {"m_tot": M, "r_s": RS}, 1e-12),
    (gp.IsochronePotential, gp.IsochroneDensity, {"m_tot": M, "r_s": RS}, 1e-12),
    (gp.JaffePotential, gp.JaffeDensity, {"m_tot": M, "r_s": RS}, (2e-6, 1e-12)),
    (gp.NFWPotential, gp.NFWDensity, {"m": M, "r_s": RS}, 1e-12),
    (gp.gNFWPotential, gp.gNFWDensity, {"m": M, "r_s": RS, "gamma": 0.5}, 1e-12),
    (
        gp.HardCutoffNFWPotential,
        gp.HardCutoffNFWDensity,
        {"m": M, "r_s": RS, "r_t": u.Q(20.0, "kpc")},
        1e-12,
    ),
    (gp.PlummerPotential, gp.PlummerDensity, {"m_tot": M, "r_s": RS}, 2e-12),
    (
        gp.PowerLawCutoffPotential,
        gp.PowerLawCutoffDensity,
        {"m_tot": M, "alpha": 1.5, "r_c": RS},
        1e-9,
    ),
    (
        gp.StoneOstriker15Potential,
        gp.CoredTruncatedIsothermalDensity,
        {"m_tot": M, "r_c": u.Q(1.5, "kpc"), "r_h": RS},
        1e-12,
    ),
    (
        gp.ZhaoPotential,
        gp.ZhaoDensity,
        {"m": M, "r_s": RS, "alpha": 0.5, "beta": 4.0, "gamma": 1.0},
        1e-12,
    ),
]


def _points(n: int = 400) -> u.Q:
    d = jax.random.normal(jax.random.key(1), (n, 3))
    d = d / jnp.linalg.norm(d, axis=-1, keepdims=True)
    return u.Q(d * jnp.geomspace(0.01, 100.0, n)[:, None] * 5.0, "kpc")


XYZ = _points()


def _rel(a: u.Q, b: u.Q) -> float:
    a, b = np.asarray(a.value), np.asarray(b.value)
    if a.ndim == 2:
        return float(
            np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1))
        )
    return float(np.max(np.abs(a - b) / np.abs(b)))


@pytest.mark.parametrize("pair", PAIRS, ids=[p[1].__name__ for p in PAIRS])
def test_unit_ratios_give_the_base(pair: tuple) -> None:
    """At unit axis ratios the solve returns the base's potential and density.

    Also for `DensityOf` the potential: a paired potential is solved as its
    density class, and `galax.potential.ZhaoPotential` by the identity of the
    potential object.
    """
    P, D, params, bound = pair
    b_pot, b_grad = bound if isinstance(bound, tuple) else (bound, bound)
    pot = P(**params, units=G)
    for src in (
        gp.TransformedDensity(D(**params, units=G), gp.ops.Stretch(1.0, 1.0)),
        gp.TransformedDensity(gp.DensityOf(pot), gp.ops.ZStretch(1.0)),
    ):
        solved = gp.solve(gp.PhiBVP(src), SOLVER)
        assert _rel(solved.potential(XYZ, T0), pot.potential(XYZ, T0)) < b_pot
        assert _rel(solved.gradient(XYZ, T0), pot.gradient(XYZ, T0)) < b_grad
        assert jnp.array_equal(
            u.ustrip("Msun/kpc3", solved.density(XYZ, T0)),
            u.ustrip("Msun/kpc3", src.density(XYZ, T0)),
        )


def test_unit_ratios_infinite_mass() -> None:
    """A logarithmic potential, Phi defined up to a constant, is returned as is."""
    pot = gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G)
    src = gp.TransformedDensity(gp.DensityOf(pot), gp.ops.Stretch(1.0, 1.0))
    solved = gp.solve(gp.PhiBVP(src), SOLVER)
    # 3x over the largest error of the same 400 points.
    assert _rel(solved.potential(XYZ, T0), pot.potential(XYZ, T0)) < 1e-13
    assert _rel(solved.gradient(XYZ, T0), pot.gradient(XYZ, T0)) < 2e-14


@pytest.mark.parametrize(
    "wrap",
    [
        lambda pot: pot,
        lambda pot: gp.TransformedPotential(pot, gp.ops.ZRotation(u.Q(25, "deg"))),
        lambda pot: gp.ScaledPotential(pot, scale=0.5),
    ],
    ids=["bare", "turned", "scaled"],
)
def test_unit_ratios_parts_with_their_own_g(wrap: Any) -> None:
    """A composite part with its own G has the density of any other G.

    The solve, with the default G, returns the potential of that density. It
    does so too when the composite is turned or scaled.
    """
    unit = "kpc3/(Msun Myr2)"
    twice = {"G": u.Q(2 * u.ustrip(unit, default_constants["G"]), unit)}
    plummer = gp.PlummerPotential(m_tot=M, r_s=RS, units=G)
    odd = gp.CompositePotential(
        a=gp.HernquistPotential(m_tot=M, r_s=RS, units=G, constants=twice),
        b=plummer,
    )
    want = gp.CompositePotential(
        a=gp.HernquistPotential(m_tot=M, r_s=RS, units=G), b=plummer
    )
    want = wrap(want)
    src = gp.TransformedDensity(gp.DensityOf(wrap(odd)), gp.ops.Stretch(1.0, 1.0))
    solved = gp.solve(gp.PhiBVP(src), SOLVER)
    # About 4x over the largest error of the same 400 points.
    assert _rel(solved.potential(XYZ, T0), want.potential(XYZ, T0)) < 2e-13
    assert _rel(solved.gradient(XYZ, T0), want.gradient(XYZ, T0)) < 1e-12


@pytest.mark.parametrize(
    "pair", [PAIRS[2], PAIRS[5], PAIRS[8]], ids=["Hernquist", "NFW", "Plummer"]
)
def test_hessian_trace_is_poisson(pair: tuple) -> None:
    """The trace of the Hessian of a stretched solve is 4 pi G rho.

    Measured against the size of the Hessian, since far out the density is
    far smaller than the terms of the trace. Points from 0.01 to 8 r_s.
    """
    _, D, params, _ = pair
    src = gp.TransformedDensity(D(**params, units=G), gp.ops.Stretch(0.7, 0.4))
    solved = gp.solve(gp.PhiBVP(src), SOLVER)
    xyz = XYZ[::10][:30]
    H = np.asarray(solved.hessian(xyz, T0).value)
    rho = np.asarray(solved.density(xyz, T0).value)
    four_pi_G = 4 * np.pi * float(u.ustrip("kpc3/(Msun Myr2)", solved.constants["G"]))
    scale = np.max(np.abs(H), axis=(-2, -1))
    # 2.5x or more over the largest error of a denser sample of these radii, set
    # by Plummer's quadrature error at order 16 from 3 to 8 r_s.
    assert (
        np.max(np.abs(np.trace(H, axis1=-2, axis2=-1) - four_pi_G * rho) / scale)
        < 1e-13
    )


SPECIFIC = [
    gp.TriaxialNFWPotential(m=M, r_s=RS, q1=0.8, q2=0.6, units=G),
    gp.TriaxialGaussianPotential(m_tot=M, r_s=RS, q1=0.8, q2=0.6, units=G),
    gp.AxisymmetricGaussianPotential(m_tot=M, r_s=RS, q2=0.6, units=G),
]


@pytest.mark.parametrize("pot", SPECIFIC, ids=lambda p: type(p).__name__)
def test_specific_is_the_general_solve(pot: gp.AbstractPotential) -> None:
    """Each quadrature class equals `SolvedPotential` of its source, solver and law.

    Both compute the same integral with the same nodes, except that for the
    Gaussians the class stops at an upper bound for where the ellipsoidal
    radius reaches 10 r_s and the general solve exactly there. They differ by
    rounding: the class applies the amplitude after the sum, the general solve
    inside Psi, and the Gaussians' base mass is m_tot / |q1 q2|.
    """
    general = gp.SolvedPotential(pot.source, pot.solver, pot.law)
    # 2.5x or more over the largest difference of these points, and for the
    # density also of points in the Gaussian's tail up to the keep cutoff.
    assert _rel(general.potential(XYZ, T0), pot.potential(XYZ, T0)) < 1e-14
    assert _rel(general.gradient(XYZ, T0), pot.gradient(XYZ, T0)) < 3e-14
    keep = np.asarray(pot.density(XYZ, T0).value) > 1e-200
    assert _rel(general.density(XYZ[keep], T0), pot.density(XYZ[keep], T0)) < 1e-12
    assert general.spatial_symmetry is pot.spatial_symmetry


@pytest.mark.parametrize(
    ("density", "module"),
    [
        (gp.NFWDensity(m=M, r_s=RS, units=G), gp.nfw),
        (gp.GaussianDensity(m_tot=M, r_s=RS, units=G), gp.gaussian),
    ],
    ids=["NFW", "Gaussian"],
)
def test_closed_form_psi_is_the_identity(density: object, module: Any) -> None:
    """Route (a), the closed form, equals route (b), the identity.

    Compared on Psi itself from 0.01 to 30 r_s, within 3e-15 or 1e-15 of
    Psi(0), the scale of the identity's cancellation, and on the stretched
    potential, by the graded rule for both, from 0.01 to 100 r_s.
    """
    psi_a, psi_b = module.psi, gp.solvers.identity_psi(module.potential)
    p = {**density.params(0.0), "G": 1.0}
    w = jnp.geomspace(0.01, 30.0, 200) ** 2 * 25.0
    atol = 1e-15 * float(psi_a(p, 0.0))
    # 2x or more over the largest differences.
    np.testing.assert_allclose(psi_b(p, w), psi_a(p, w), rtol=3e-15, atol=atol)

    xyz = u.ustrip("kpc", XYZ)
    args = (p, xyz, 0.8, 0.6, 1.0)
    phi_a = gp.solvers.ellipsoidal_quadrature(psi_a, *args)
    phi_b = gp.solvers.ellipsoidal_quadrature(psi_b, *args)
    np.testing.assert_allclose(phi_b, phi_a, rtol=2e-15)


def test_under_jit_vmap_and_grad() -> None:
    """Positions under jit and vmap, grad over positions and a ratio; static orders."""
    rho = gp.HernquistDensity(m_tot=M, r_s=RS, units=G)
    xyz = jnp.asarray([3.0, 2.0, 1.0])

    def phi(q1: jax.Array, x: jax.Array) -> jax.Array:
        src = gp.TransformedDensity(rho, gp.ops.Stretch(q1, 0.5))
        return gp.SolvedPotential(src, SOLVER).potential(x, 0.0)

    # jit and vmap agree with the plain call.
    xs = jnp.stack([xyz, 2 * xyz, 3 * xyz])
    plain = jnp.stack([phi(0.8, x) for x in xs])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(phi, (None, 0)))(0.8, xs), plain, rtol=1e-15
    )

    # grad in position: the gradient method; in an axis ratio: finite differences.
    g = jax.grad(phi, argnums=1)(0.8, xyz)
    src = gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.5))
    np.testing.assert_allclose(
        g, gp.SolvedPotential(src, SOLVER).gradient(xyz, 0.0), rtol=1e-14
    )
    h = 1e-5
    fd = (phi(0.8 + h, xyz) - phi(0.8 - h, xyz)) / (2 * h)
    np.testing.assert_allclose(jax.grad(phi)(0.8, xyz), fd, rtol=1e-8)

    # The orders are static, not traced.
    assert jax.tree.leaves(gp.solvers.EllipsoidalQuadrature(order=8)) == []


def test_hard_cutoff_converges() -> None:
    """A stretched hard-cutoff NFW at the default order is the order-400 solve.

    The integral ends exactly where the ellipsoidal radius reaches r_t, so the
    jump of the density is not inside it. Outside the cutoff the trace of the
    Hessian is zero, which needs the derivative of that end in the position.
    """
    rho = gp.HardCutoffNFWDensity(m=M, r_s=RS, r_t=u.Q(20.0, "kpc"), units=G)
    src = gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.6))
    solved = gp.solve(gp.PhiBVP(src), SOLVER)
    ref = gp.solve(gp.PhiBVP(src), gp.solvers.EllipsoidalQuadrature(cutoff_order=400))
    # 3x or more over the largest error of these points.
    assert _rel(solved.potential(XYZ, T0), ref.potential(XYZ, T0)) < 1e-13
    assert _rel(solved.gradient(XYZ, T0), ref.gradient(XYZ, T0)) < 1e-13
    out = u.Q([[3.0, 4.0, 40.0], [30.0, 5.0, 2.0], [0.0, 0.0, 15.0]], "kpc")
    H = np.asarray(u.ustrip("1/Myr2", solved.hessian(out, T0)))
    tr = np.trace(H, axis1=-2, axis2=-1)
    assert np.max(np.abs(tr) / np.max(np.abs(H), axis=(-2, -1))) < 1e-14


def test_time_varying_parameters_with_cutoff() -> None:
    """One position at many times matches each time alone, on the cutoff path.

    An axis ratio and a scale radius vary in time, so the parameters and the
    cutoff radius carry the batch of times. 50 times, the cutoff order, would
    line the node axis up with the time axis if the position did not take it.
    """

    def q1(t: Any) -> Any:
        return 0.5 + 0.4 * u.ustrip("Gyr", t)

    def r_s(t: Any) -> ParametricQuantity["length"]:
        return u.Q(1.0 + 0.5 * u.ustrip("Gyr", t), "kpc")

    x = u.Q([8.0, 3.0, 2.0], "kpc")
    for rho, xop in (
        (
            gp.GaussianDensity(m_tot=M, r_s=u.Q(1.0, "kpc"), units=G),
            gp.ops.Stretch(q1, 0.6),
        ),
        (gp.GaussianDensity(m_tot=M, r_s=r_s, units=G), gp.ops.Stretch(0.8, 0.6)),
    ):
        pot = gp.solve(gp.PhiBVP(gp.TransformedDensity(rho, xop)), SOLVER)
        for n in (4, SOLVER.cutoff_order):
            ts = u.Q(jnp.linspace(0.0, 1.0, n), "Gyr")
            one = [u.ustrip("kpc2/Myr2", pot.potential(x, t)) for t in ts]
            got = u.ustrip("kpc2/Myr2", pot.potential(x, ts))
            np.testing.assert_allclose(got, np.stack(one), rtol=1e-15)


def test_density_of_potential_with_array_parameters() -> None:
    """`DensityOf` a potential whose arrays are tables, not scalars.

    A piecewise-constant mass and a multipole profile carry arrays that are not
    a batch; the batch comes from the time and the position only. At unit axis
    ratios the solve returns the potential. The Plummer potential sits in a
    composite, which has no density class, so that its Psi is the identity of
    the potential object. The bounds are 3x or more over the largest error of
    these points.
    """
    m = gp.params.PiecewiseConstant(
        edges=u.Q(jnp.asarray([0.0, 1.0, 3.0, 4.0]), "Gyr"),
        values=u.Q(jnp.asarray([1e11, 3e11, 2e11]), "Msun"),
    )
    pot = gp.PlummerPotential(m_tot=m, r_s=RS, units=G)
    src = gp.TransformedDensity(
        gp.DensityOf(gp.CompositePotential(p=pot)), gp.ops.Stretch(1.0, 1.0)
    )
    solved = gp.solve(gp.PhiBVP(src), SOLVER)
    ts = u.Q(jnp.asarray([0.5, 2.0, 3.5]), "Gyr")
    assert _rel(solved.potential(XYZ[0], ts), pot.potential(XYZ[0], ts)) < 2e-15
    assert _rel(solved.potential(XYZ, ts[1]), pot.potential(XYZ, ts[1])) < 2e-12

    hern = gp.HernquistPotential(m_tot=M, r_s=RS, units=G)
    profile = gp.MultipoleProfilePotential.from_potential(
        hern,
        r_min=u.Q(1e-2, "kpc"),
        r_max=u.Q(1e4, "kpc"),
        n_r=256,
        l_max=0,
        spatial_symmetry=gp.SpatialSymmetry.SPHERICAL,
    )
    src = gp.TransformedDensity(gp.DensityOf(profile), gp.ops.ZStretch(1.0))
    xyz = XYZ[50:350]
    got = gp.solve(gp.PhiBVP(src), SOLVER).potential(xyz, T0)
    assert _rel(got, profile.potential(xyz, T0)) < 1e-10


def test_negative_ratio_mirrors() -> None:
    """A negative axis ratio mirrors the density, so the potential is the same.

    The Hernquist base takes the graded rule and the Gaussian the cutoff.
    """
    for rho in (
        gp.HernquistDensity(m_tot=M, r_s=RS, units=G),
        gp.GaussianDensity(m_tot=M, r_s=RS, units=G),
    ):
        want = gp.solve(
            gp.PhiBVP(gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.6))),
            SOLVER,
        )
        for xop in (gp.ops.Stretch(-0.8, 0.6), gp.ops.Stretch(0.8, -0.6)):
            got = gp.solve(gp.PhiBVP(gp.TransformedDensity(rho, xop)), SOLVER)
            np.testing.assert_array_equal(
                u.ustrip("kpc2/Myr2", got.potential(XYZ, 0.0)),
                u.ustrip("kpc2/Myr2", want.potential(XYZ, 0.0)),
            )


def test_errors() -> None:
    """A non-spherical base or a non-stretch operator raises."""
    rho = gp.HernquistDensity(m_tot=M, r_s=RS, units=G)
    disk = gp.DensityOf(
        gp.MiyamotoNagaiPotential(m_tot=M, a=RS, b=u.Q(1, "kpc"), units=G)
    )
    with pytest.raises(ValueError, match="spherical base"):
        gp.solve(
            gp.PhiBVP(gp.TransformedDensity(disk, gp.ops.ZStretch(0.5))),
            SOLVER,
        )
    import coordinax as cx

    shift = cx.ops.GalileanSpatialTranslation.from_([1, 0, 0], "kpc")
    with pytest.raises(TypeError, match="Stretch or ZStretch"):
        gp.solve(gp.PhiBVP(gp.TransformedDensity(rho, shift)), SOLVER)
    # A translated density is refused, and a translated base is not spherical.
    d = u.Q([1, 0, 0], "kpc")
    with pytest.raises(TypeError, match="Stretch or ZStretch"):
        gp.solve(gp.PhiBVP(gp.translate(rho, d)), SOLVER)
    moved = gp.translate(gp.HernquistPotential(m_tot=M, r_s=RS, units=G), d)
    for base in (gp.DensityOf(moved), gp.translate(rho, d)):
        flat = gp.TransformedDensity(base, gp.ops.ZStretch(0.5))
        with pytest.raises(ValueError, match="spherical base"):
            gp.solve(gp.PhiBVP(flat), SOLVER)

    # The identity fails for a point mass, alone, in a composite or transformed.
    kepler = gp.KeplerPotential(m_tot=M, units=G)
    both = gp.CompositePotential(
        bh=kepler, bulge=gp.HernquistPotential(m_tot=M, r_s=RS, units=G)
    )
    moved = gp.TransformedPotential(kepler, cx.ops.Identity())
    for pot in (kepler, both, moved):
        src = gp.TransformedDensity(gp.DensityOf(pot), gp.ops.Stretch(0.8, 0.6))
        with pytest.raises(ValueError, match="point mass"):
            gp.solve(gp.PhiBVP(src), SOLVER)
    # A hard cutoff inside a composite puts its jump inside the integral.
    cut = gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20.0, "kpc"), units=G)
    mixed = gp.CompositePotential(
        halo=cut, bulge=gp.HernquistPotential(m_tot=M, r_s=RS, units=G)
    )
    src = gp.TransformedDensity(gp.DensityOf(mixed), gp.ops.Stretch(0.8, 0.6))
    with pytest.raises(ValueError, match="jumps to zero"):
        gp.solve(gp.PhiBVP(src), SOLVER)
    # A spherical base with no Psi rule.
    nested = gp.TransformedDensity(rho, cx.ops.Identity())
    with pytest.raises(NotImplementedError, match="No Psi for TransformedDensity"):
        gp.solve(
            gp.PhiBVP(gp.TransformedDensity(nested, gp.ops.Stretch(0.8, 0.6))),
            SOLVER,
        )


def _source_mass_cases() -> list[gp.AbstractPotential]:
    m = gp.params.Linear(slope=u.Q(1e10, "Msun/Gyr"), point_value=M)
    return [
        gp.TriaxialGaussianPotential(m_tot=m, r_s=RS, q1=0.8, q2=0.6, units=G),
        gp.AxisymmetricGaussianPotential(m_tot=m, r_s=RS, q2=0.6, units=G),
    ]


@pytest.mark.parametrize("pot", _source_mass_cases(), ids=lambda p: type(p).__name__)
def test_source_keeps_time_dependent_parameters(pot: gp.AbstractPotential) -> None:
    """A time-dependent mass stays a leaf of ``source``, with its gradient.

    The gradient of the solve built from ``source`` equals the class's own, and
    rebuilding ``source`` does not recompile.
    """
    x, t = u.Q([8.0, 3.0, 2.0], "kpc"), u.Q(1.0, "Gyr")
    general = gp.SolvedPotential(pot.source, pot.solver, pot.law)
    mass = general.source.base_density.m_tot
    assert len(jax.tree.leaves(mass)) >= len(jax.tree.leaves(pot.m_tot))

    def phi(p: gp.AbstractPotential) -> Any:
        return p.potential(x, t).value

    own = jax.tree.leaves(eqx.filter_grad(phi)(pot).m_tot)
    via = jax.tree.leaves(eqx.filter_grad(phi)(general).source.base_density.m_tot)
    # The same gradient up to rounding: the class applies the amplitude after
    # the sum, the general solve inside Psi.
    np.testing.assert_allclose(via[: len(own)], own, rtol=1e-12)

    traces = []

    @jax.jit
    def f(sp: gp.SolvedPotential) -> Any:
        traces.append(None)
        return sp.potential(x, t)

    for _ in range(3):
        f(gp.SolvedPotential(pot.source, pot.solver, pot.law))
    assert len(traces) == 1


@pytest.mark.parametrize(
    "pot",
    [
        gp.TriaxialGaussianPotential(m_tot=M, r_s=RS, q1=-0.8, q2=0.6, units=G),
        gp.AxisymmetricGaussianPotential(m_tot=M, r_s=RS, q2=-0.6, units=G),
    ],
    ids=lambda p: type(p).__name__,
)
def test_source_mass_is_positive_for_a_negative_ratio(pot: object) -> None:
    """The base mass is m_tot / |q1 q2|, and the general solve is the potential."""
    assert pot.source.base_density.m_tot(T0) > u.Q(0, "Msun")
    general = gp.SolvedPotential(pot.source, pot.solver, pot.law)
    assert _rel(general.potential(XYZ, T0), pot.potential(XYZ, T0)) < 1e-14


@pytest.mark.parametrize(
    "pot",
    [
        gp.NFWPotential(m=M, r_s=RS, units=G),
        gp.GaussianPotential(m_tot=M, r_s=RS, units=G),
        gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20.0, "kpc"), units=G),
    ],
    ids=lambda p: type(p).__name__,
)
def test_density_of_a_paired_potential_uses_its_class(pot: object) -> None:
    """A stretched `DensityOf` a paired potential is solved as its density class.

    So NFW and the Gaussian get their closed forms, and the hard-cutoff NFW its
    cutoff, as for the density class itself.
    """
    xop = gp.ops.Stretch(0.8, 0.6)
    via = gp.solve(gp.PhiBVP(gp.TransformedDensity(gp.DensityOf(pot), xop)), SOLVER)
    own = gp.solve(gp.PhiBVP(gp.TransformedDensity(gp.density_of(pot), xop)), SOLVER)
    np.testing.assert_array_equal(
        via.potential(XYZ, T0).value, own.potential(XYZ, T0).value
    )
    np.testing.assert_array_equal(
        via.gradient(XYZ, T0).value, own.gradient(XYZ, T0).value
    )


def test_identity_route_keeps_time_dependent_parameters() -> None:
    """A density on the identity route keeps a time-dependent parameter's gradient.

    The gradient with respect to the slope of r_s matches a central difference,
    and rebuilding the density does not recompile.
    """
    x, t = u.Q([8.0, 3.0, 2.0], "kpc"), u.Q(1.0, "Gyr")
    xop = gp.ops.Stretch(0.8, 0.6)

    def rho(slope: Any) -> gp.HernquistDensity:
        r_s = gp.params.Linear(slope=u.Q(slope, "kpc/Gyr"), point_value=RS)
        return gp.HernquistDensity(m_tot=M, r_s=r_s, units=G)

    def phi(dens: gp.AbstractDensity) -> Any:
        return (
            gp.solve(gp.PhiBVP(gp.TransformedDensity(dens, xop)), SOLVER)
            .potential(x, t)
            .value
        )

    grad = eqx.filter_grad(phi)(rho(0.5)).r_s.slope.value
    h = 1e-4
    diff = (phi(rho(0.5 + h)) - phi(rho(0.5 - h))) / (2 * h)
    # Central-difference truncation and round-off are below 1e-9 relative here.
    np.testing.assert_allclose(grad, diff, rtol=1e-7)

    traces = []

    @jax.jit
    def f(dens: gp.AbstractDensity) -> Any:
        traces.append(None)
        return phi(dens)

    for slope in (0.5, 0.6, 0.7):
        f(rho(slope))
    assert len(traces) == 1


def test_identity_route_is_finite_near_the_centre_in_float32() -> None:
    """A stretched Hernquist density has a finite gradient and Hessian in float32.

    Down to 1e-7 kpc from the centre, along the axes and off them.
    """
    with jax.enable_x64(False):  # noqa: FBT003
        # Built here, so that the parameters are float32.
        m, r_s = u.Q(1e12, "Msun"), u.Q(5.0, "kpc")
        rho = gp.HernquistDensity(m_tot=m, r_s=r_s, units=G)
        pot = gp.solve(
            gp.PhiBVP(gp.TransformedDensity(rho, gp.ops.Stretch(0.8, 0.6))),
            SOLVER,
        )
        r = np.logspace(-7, 0, 29, dtype=np.float32)[:, None]
        t = jnp.asarray(0.0, dtype=jnp.float32)
        for d in ([1, 0, 0], [0, 1, 0], [0, 0.8, 0.6], [0.6, 0.48, 0.64]):
            xyz = jnp.asarray(r * np.asarray(d, dtype=np.float32))
            grad, hess = pot.gradient(xyz, t), pot.hessian(xyz, t)
            assert grad.dtype == jnp.float32
            assert np.all(np.isfinite(grad))
            assert np.all(np.isfinite(hess))
