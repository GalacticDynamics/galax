"""Tests for `galax.potential.ops.ZRotation` and potentials moved by a rotation."""

from collections.abc import Callable

import jax
import numpy as np
import pytest
from plum import NotFoundLookupError, convert

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.potential as gp

G = "galactic"
T0 = u.Q(0.0, "Myr")
OMEGA = u.Q(52.2, "km/(s kpc)")
PHI_B = u.Q(25.0, "deg")
SPIN = gp.params.Linear(
    slope=u.Q(OMEGA.ustrip("1/Myr"), "rad/Myr"), point_value=PHI_B.uconvert("rad")
)
ROTZ = gp.ops.ZRotation(SPIN)
TILT = cx.ops.GalileanRotation.from_euler("xz", u.Q([35.0, 50.0], "deg"))

# Points inside and outside Monari's bar radius (3.5 kpc), at several times.
XYZ = u.Q(np.random.default_rng(0).uniform(-8, 8, size=(16, 3)) * [1, 1, 0.3], "kpc")
T = u.Q(np.linspace(-1_000, 1_000, 16), "Myr")

METHODS = ["potential", "gradient", "density", "hessian", "laplacian"]


def _close(a: u.Q, b: u.Q, rtol: float = 1e-12) -> None:
    a, b = np.asarray(a.ustrip(b.unit)), np.asarray(b.ustrip(b.unit))
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * np.abs(b).max())


def _bar(**kw: object) -> gp.LongMuraliBarPotential:
    a, b = u.Q(4.0, "kpc"), u.Q(1.0, "kpc")
    kw = {"m_tot": u.Q(1e10, "Msun"), "alpha": u.Q(0.0, "rad"), **kw}
    return gp.LongMuraliBarPotential(a=a, b=b, c=b, units=G, **kw)


# ============================================================================
# The convention


def test_operators_are_active() -> None:
    """Under +90 deg about z, +x goes to +y, and a bar along x lies along y."""
    op = gp.ops.ZRotation(u.Q(90.0, "deg"))
    _, q = op(T0, u.Q([1.0, 0.0, 0.0], "kpc"))
    np.testing.assert_allclose(q.ustrip("kpc"), [0.0, 1.0, 0.0], atol=1e-15)

    bar = _bar()
    moved = gp.TransformedPotential(bar, op)
    on_x, on_y = u.Q([5.0, 0.0, 0.0], "kpc"), u.Q([0.0, 5.0, 0.0], "kpc")
    assert bar.potential(on_x, T0) < bar.potential(on_y, T0)
    _close(moved.potential(on_y, T0), bar.potential(on_x, T0))
    _close(moved.potential(on_x, T0), bar.potential(on_y, T0))

    # coordinax's own rotation has the same sense.
    fixed = cx.ops.GalileanRotation.from_euler("z", u.Q(90.0, "deg"))
    _close(fixed(T0, XYZ)[1], op(T0, XYZ)[1])


# ============================================================================
# The operator


def test_angle_is_the_angle_itself() -> None:
    """A point on +x ends up at azimuth ``angle(t)``, one angle per time."""
    q = ROTZ(T, u.Q([1.0, 0, 0], "kpc"))[1].ustrip("kpc")
    ang = SPIN(T).ustrip("rad")
    want = np.stack([np.cos(ang), np.sin(ang), 0 * ang], axis=-1)
    np.testing.assert_allclose(q, want, atol=1e-14)


@pytest.mark.parametrize(
    "angle",
    [
        gp.params.Constant(PHI_B),
        gp.params.Linear(SPIN.slope, PHI_B, u.Q(50.0, "Myr")),
        gp.params.Integrated(rate=u.Q(3.0, "deg/Myr"), value=PHI_B),
        lambda t: u.Q(1.0, "rad/Gyr2") * t**2,
    ],
    ids=lambda a: type(a).__name__,
)
def test_inverse_undoes_the_rotation(angle: object) -> None:
    op = gp.ops.ZRotation(angle)
    sym, inv_sym = (
        gp.TransformedPotential(_bar(), o).time_symmetry for o in (op, op.inverse)
    )
    assert inv_sym is sym  # read from the angle's type
    t, q = op.inverse(*op(T, XYZ))
    np.testing.assert_allclose(q.ustrip("kpc"), XYZ.ustrip("kpc"), atol=1e-12)
    assert jnp.array_equal(t, T)


@pytest.mark.parametrize("bad", [90.0, u.Q(1.0, "kpc"), gp.params.Constant(u.Q(1, ""))])
def test_angle_needs_an_angle_unit(bad: object) -> None:
    with pytest.raises(ValueError, match="needs an angle"):
        gp.ops.ZRotation(bad)


def test_angle_function_without_a_unit_is_not_read_as_radians() -> None:
    op = gp.ops.ZRotation(gp.params.Custom(lambda t: 1.0 + 0 * t.ustrip("Myr")))
    with pytest.raises(NotFoundLookupError, match="ustrip"):
        op(T0, XYZ)


def test_position_is_not_read_as_a_time() -> None:
    """``op(q, p)`` without a time would otherwise leave ``q`` where it was."""
    with pytest.raises(ValueError, match="takes a time"):
        gp.ops.ZRotation(PHI_B)(XYZ, u.Q(np.ones((16, 3)), "km/s"))


def test_simplify() -> None:
    zero = gp.ops.ZRotation(u.Q(0.0, "deg"))
    assert isinstance(cx.ops.simplify_op(zero), cx.ops.Identity)
    some_zero = gp.ops.ZRotation(u.Q([0.0, 90.0], "deg"))
    for op in (gp.ops.ZRotation(PHI_B), ROTZ, some_zero):
        assert cx.ops.simplify_op(op) is op
    assert gp.ops.ZRotation(PHI_B).is_inertial
    assert not ROTZ.is_inertial


@pytest.mark.parametrize("cls", [cx.CartesianPos3D, cx.vecs.CylindricalPos])
def test_acts_on_vectors(cls: type) -> None:
    """A position keeps its class, and a `FourVector` its time."""
    want = ROTZ(T, XYZ)[1]
    q = cx.CartesianPos3D.from_(XYZ).vconvert(cls)
    _, newq = ROTZ(T, q)
    assert isinstance(newq, cls)
    _close(convert(newq.vconvert(cx.CartesianPos3D), u.Q), want)

    w = ROTZ(cx.FourVector(t=T, q=q))
    _close(convert(w.q.vconvert(cx.CartesianPos3D), u.Q), want)
    assert jnp.array_equal(w.t, T)


@pytest.mark.parametrize("op", [ROTZ, gp.ops.ZRotation(PHI_B)], ids=["spin", "fixed"])
@pytest.mark.parametrize("cylindrical", [False, True])
def test_velocity_is_that_of_the_moved_point(
    op: gp.ops.ZRotation, cylindrical: bool
) -> None:
    """The new velocity is d/dt of ``R(t) (x + v t)``, by central differences."""
    vel = u.Q(np.random.default_rng(1).uniform(-200, 200, size=(16, 3)), "km/s")
    w = gc.PhaseSpaceCoordinate(q=XYZ, p=vel, t=T)
    if cylindrical:
        w = w.vconvert(cx.vecs.CylindricalPos)
    new = op(w)
    assert isinstance(new.q, type(w.q))
    assert isinstance(new.p, type(w.p))
    new = new.vconvert(cx.CartesianPos3D)

    h = u.Q(1e-3, "Myr")
    ahead, behind = op(T + h, XYZ + vel * h)[1], op(T - h, XYZ - vel * h)[1]
    _close(convert(new.q, u.Q), op(T, XYZ)[1])
    _close(convert(new.p, u.Q), (ahead - behind) / (2 * h), rtol=1e-7)


def test_velocity_with_one_integer_time() -> None:
    """One time for many points, given as an integer: the jvp needs a float."""
    w = gc.PhaseSpaceCoordinate(
        q=XYZ, p=u.Q(np.zeros((16, 3)), "km/s"), t=u.Q(1, "Gyr")
    )
    x, y, z = np.moveaxis(convert(ROTZ(w).q, u.Q).ustrip("kpc"), -1, 0)
    rate = SPIN.slope.ustrip("rad/Myr")
    want = u.Q(np.stack([-rate * y, rate * x, 0 * z], axis=-1), "kpc/Myr")
    _close(convert(ROTZ(w).p, u.Q), want)


# ============================================================================
# Potentials moved by a rotation


_MONARI = {"R0": u.Q(8.0, "kpc"), "v0": u.Q(220.0, "km/s"), "Rb": u.Q(3.5, "kpc")}
_STILL = {"Omega": u.Q(0.0, "km/(s kpc)"), "phi_b": u.Q(0.0, "deg")}
_GROWING = gp.params.Linear(slope=u.Q(1e7, "Msun/Myr"), point_value=u.Q(2e10, "Msun"))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("static", "want"),
    [
        (
            gp.MonariEtAl2016BarPotential(**_MONARI, **_STILL, units=G),
            gp.MonariEtAl2016BarPotential(**_MONARI, Omega=OMEGA, phi_b=PHI_B, units=G),
        ),
        # The mass changes too, so the base must be evaluated at the right time.
        (_bar(m_tot=_GROWING), _bar(m_tot=_GROWING, alpha=SPIN)),
    ],
    ids=["monari", "growing_long_murali"],
)
def test_reproduces_the_bars_own_rotation(
    static: gp.AbstractPotential, want: gp.AbstractPotential, method: str
) -> None:
    """Turning a static bar equals the bar turned by its own parameters."""
    got = gp.TransformedPotential(static, ROTZ)
    _close(getattr(got, method)(XYZ, T), getattr(want, method)(XYZ, T))


@pytest.mark.parametrize("op", [ROTZ, TILT], ids=["ZRotation", "GalileanRotation"])
@pytest.mark.parametrize("method", METHODS)
def test_derivatives_match_autodiff(op: cx.ops.AbstractOperator, method: str) -> None:
    """The base's own derivatives, turned, equal those of the moved potential.

    The identity in the pipe hides the rotation, so that side is differentiated.
    """
    bar = _bar()
    got = gp.TransformedPotential(bar, op)
    want = gp.TransformedPotential(bar, op | cx.ops.Identity())
    _close(getattr(got, method)(XYZ, T), getattr(want, method)(XYZ, T), rtol=1e-11)


@pytest.mark.parametrize("op", [ROTZ, TILT], ids=["ZRotation", "GalileanRotation"])
@pytest.mark.parametrize("method", METHODS)
def test_spherical_base_is_unchanged_at_the_centre_and_poles(
    op: cx.ops.AbstractOperator, method: str
) -> None:
    """At r = 0 and on the axes the result is the base's, to round-off."""
    base = gp.PlummerPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units=G)
    pot = gp.TransformedPotential(base, op)
    assert pot.spatial_symmetry is gp.SpatialSymmetry.SPHERICAL
    points = u.Q(3.0 * np.concat([np.zeros((1, 3)), np.eye(3), -np.eye(3)]), "kpc")
    want = getattr(base, method)(points, T0)
    assert np.all(np.isfinite(want.ustrip(want.unit)))
    _close(getattr(pot, method)(points, T0), want, rtol=1e-14)


@pytest.mark.parametrize("op", [ROTZ, TILT], ids=["ZRotation", "GalileanRotation"])
def test_base_keeps_its_own_derivatives(op: cx.ops.AbstractOperator) -> None:
    """The base's ``_gradient``, ``_hessian``, ... are what is evaluated."""

    class Marked(gp.KeplerPotential):
        """A potential whose derivatives are not those of its ``_potential``."""

        def _gradient(self, xyz, t, /):
            return jnp.broadcast_to(jnp.asarray([1.0, 2.0, 3.0]), xyz.shape)

        def _hessian(self, xyz, t, /):
            return jnp.broadcast_to(jnp.diag(jnp.arange(3.0)), (*xyz.shape, 3))

        def _laplacian(self, xyz, /, t):
            return jnp.full(xyz.shape[:-1], 7.0)

        def _density(self, xyz, t, /):
            return jnp.full(xyz.shape[:-1], 5.0)

    base = Marked(m_tot=u.Q(1e12, "Msun"), units=G)
    pot = gp.TransformedPotential(base, op)
    xyz, t = XYZ.ustrip("kpc"), T.ustrip("Myr")
    rot = np.stack([op(T, u.Q(np.eye(3)[i], "kpc"))[1].ustrip("kpc") for i in range(3)])
    rot = np.broadcast_to(np.moveaxis(rot, 0, -1), (16, 3, 3))

    np.testing.assert_allclose(pot._gradient(xyz, t), rot @ [1.0, 2.0, 3.0], rtol=1e-14)
    np.testing.assert_allclose(
        pot._hessian(xyz, t),
        rot @ np.diag([0.0, 1.0, 2.0]) @ np.swapaxes(rot, -1, -2),
        atol=1e-14,
    )
    assert np.all(pot._laplacian(xyz, t) == 7.0)
    assert np.all(pot._density(xyz, t) == 5.0)


@pytest.mark.parametrize("n", [3, 16])
def test_shapes_and_vmap(n: int) -> None:
    """One point or many, at one time or many, and mapped over both.

    Three times could be mistaken for the three components of one point.
    """
    pot = gp.TransformedPotential(_bar(), ROTZ)
    xyz, t = XYZ[:n].ustrip("kpc"), T[:n].ustrip("Myr")
    for name, sh in (
        ("_potential", ()),
        ("_gradient", (3,)),
        ("_density", ()),
        ("_laplacian", ()),
        ("_hessian", (3, 3)),
    ):
        f = getattr(pot, name)
        batched = f(xyz, t)
        assert batched.shape == (n, *sh)
        assert f(xyz[0], t[0]).shape == sh
        assert f(xyz, t[0]).shape == (n, *sh)
        assert f(xyz[0], t).shape == (n, *sh)
        mapped = jax.jit(jax.vmap(f))(xyz, t)
        _close(u.Q(mapped, ""), u.Q(batched, ""), rtol=1e-13)


@pytest.mark.parametrize("op", [TILT, gp.ops.ZRotation(PHI_B)], ids=["tilt", "turn"])
@pytest.mark.parametrize("method", METHODS)
def test_one_point_at_many_times(op: cx.ops.AbstractOperator, method: str) -> None:
    """The times keep their axis when neither the operator nor the base uses them."""
    base = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units=G)
    f = getattr(gp.TransformedPotential(base, op), f"_{method}")
    xyz, t = XYZ[0].ustrip("kpc"), T.ustrip("Myr")
    want = f(xyz, t[0])
    got = f(xyz, t)
    assert got.shape == (16, *want.shape)
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), atol=1e-14)


@pytest.mark.parametrize(
    "wrap",
    [
        lambda base: gp.TransformedPotential(base, ROTZ),
        lambda base: gp.TransformedPotential(base, TILT),
        lambda base: gp.ScaledPotential(base, scale=0.5),
    ],
    ids=["ZRotation", "GalileanRotation", "ScaledPotential"],
)
@pytest.mark.parametrize("method", METHODS[1:])
def test_changing_base_at_one_time_per_point(wrap: Callable, method: str) -> None:
    """The base's own derivatives need not take a time per point; these must."""
    gamma = gp.params.Linear(slope=u.Q(0.1, "1/Gyr"), point_value=u.Q(1.0, ""))
    base = gp.ZhaoPotential(
        m=u.Q(1e11, "Msun"),
        r_s=u.Q(5.0, "kpc"),
        alpha=1.0,
        beta=4.0,
        gamma=gamma,
        units=G,
    )
    f = getattr(wrap(base), f"_{method}")
    xyz, t = XYZ.ustrip("kpc"), T.ustrip("Myr")
    want = np.stack([f(x, ti) for x, ti in zip(xyz, t, strict=True)])
    np.testing.assert_allclose(f(xyz, t), want, rtol=1e-12)


def test_float32_stays_float32() -> None:
    pot = gp.TransformedPotential(_bar(), ROTZ)
    xyz, t = (x.astype(jnp.float32) for x in (XYZ.ustrip("kpc"), T.ustrip("Myr")))
    for name in ("_potential", "_gradient", "_hessian", "_density"):
        assert getattr(pot, name)(xyz, t).dtype == jnp.float32


def test_grad_wrt_pattern_speed() -> None:
    """``jit(grad)`` with respect to the pattern speed, vs central differences."""
    bar, xyz, t = _bar(), XYZ[:2], u.Q([150.0, -400.0], "Myr")

    def pot(omega: jax.Array) -> gp.TransformedPotential:
        angle = gp.params.Linear(slope=u.Q(omega, "rad/Myr"), point_value=PHI_B)
        return gp.TransformedPotential(bar, gp.ops.ZRotation(angle))

    def phi(omega: jax.Array) -> jax.Array:
        return pot(omega).potential(xyz, t).ustrip("kpc2/Myr2").sum()

    def acc(omega: jax.Array) -> jax.Array:
        return pot(omega).acceleration(xyz, t).ustrip("kpc/Myr2")

    omega0, h = 0.04, 1e-6
    for f, grad in ((phi, jax.grad), (acc, jax.jacfwd)):
        got = jax.jit(grad(f))(omega0)
        want = (f(omega0 + h) - f(omega0 - h)) / (2 * h)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6 * np.abs(want).max())
        assert np.any(got != 0)


def test_density_is_moved_with_the_potential() -> None:
    bar = _bar()
    rho = gp.TransformedDensity(gp.DensityOf(bar), ROTZ)
    _close(rho.density(XYZ, T), gp.TransformedPotential(bar, ROTZ).density(XYZ, T))
