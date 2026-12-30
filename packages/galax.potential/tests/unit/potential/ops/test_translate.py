"""Tests for `galax.potential.ops.Translate` and `galax.potential.translate`."""

import jax
import numpy as np
import pytest
from astropy.units import UnitConversionError

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.xfm.xop import rotation_matrix

G = "galactic"
SI = u.unitsystem("m", "s", "kg", "rad")
T0 = u.Q(0.0, "Myr")
SHIFT = u.Q([1.0, -2.0, 3.0], "kpc")
TIMES = u.Q(np.linspace(-2_000, 2_000, 9), "Myr")
PATH = gp.params.TimeDependentTranslationParameter.from_(
    TIMES, u.Q([0.01, 0.0, -0.02], "kpc/Myr") * TIMES[:, None] + SHIFT
)
XYZ = u.Q(np.random.default_rng(0).uniform(-8, 8, size=(16, 3)), "kpc")
T = u.Q(np.linspace(-1_000, 1_000, 16), "Myr")

METHODS = ["potential", "gradient", "density", "hessian", "laplacian"]


def _close(a: u.Q, b: u.Q, rtol: float = 1e-12) -> None:
    a, b = np.asarray(a.ustrip(b.unit)), np.asarray(b.ustrip(b.unit))
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * np.abs(b).max())


def _base(units: object = G) -> gp.MiyamotoNagaiPotential:
    a, b = u.Q(3.0, "kpc"), u.Q(0.3, "kpc")
    return gp.MiyamotoNagaiPotential(m_tot=u.Q(1e11, "Msun"), a=a, b=b, units=units)


# ============================================================================
# The operator


def test_active_and_inverse() -> None:
    """A translation moves the point x to x + d(t), one d per time, and back."""
    op = gp.ops.Translate(PATH)
    t, q = op(T, XYZ)
    _close(q, XYZ + u.Q([0.01, 0.0, -0.02], "kpc/Myr") * T[:, None] + SHIFT)
    _close(op.inverse(t, q)[1], XYZ)
    assert jnp.array_equal(t, T)

    # coordinax's own translation has the same sense.
    fixed = cx.ops.GalileanSpatialTranslation.from_([1, -2, 3], "kpc")
    _close(gp.ops.Translate(SHIFT)(T0, XYZ)[1], fixed(T0, XYZ)[1])


def test_inverse_keeps_the_type_and_the_leaves() -> None:
    drift = gp.params.Linear(slope=u.Q([1.0, 0, 0], "kpc/Gyr"), point_value=SHIFT)
    for d in (SHIFT, drift):
        op = gp.ops.Translate(d)
        assert type(op.inverse.translation) is type(op.translation)
        assert len(jax.tree.leaves(op.inverse)) == len(jax.tree.leaves(op))
        assert op.inverse.is_inertial is op.is_inertial
    assert gp.ops.Translate(SHIFT).is_inertial
    assert not gp.ops.Translate(PATH).is_inertial


@pytest.mark.parametrize(
    "bad", [[1.0, 0, 0], u.Q([1.0, 0, 0], "km/s"), gp.params.Constant(u.Q(1, ""))]
)
def test_operator_needs_a_length(bad: object) -> None:
    """It has no unit system to read bare numbers in."""
    with pytest.raises(ValueError, match="needs a length"):
        gp.ops.Translate(bad)


def test_has_no_rotation_matrix() -> None:
    """The ellipsoidal solver reads a matrix as a turn about the origin."""
    assert rotation_matrix(gp.ops.Translate(SHIFT), T0) is None


# ============================================================================
# The function


@pytest.mark.parametrize("units", [G, SI], ids=["galactic", "SI"])
@pytest.mark.parametrize("shift", [SHIFT, PATH], ids=["fixed", "moving"])
@pytest.mark.parametrize("method", METHODS)
def test_is_the_base_at_the_point_moved_back(
    units: object, shift: object, method: str
) -> None:
    """Values and derivatives, at one time per point."""
    base = _base(units)
    delta = shift(T) if callable(shift) else shift
    got = getattr(gp.translate(base, translation=shift), method)(XYZ, T)
    want = getattr(base, method)(XYZ - delta, T)
    _close(got, want, rtol=1e-11)


def test_bare_numbers_are_in_the_units_of_the_base() -> None:
    for units, scale in ((G, 1.0), (SI, u.Q(1.0, "kpc").ustrip("m"))):
        moved = gp.translate(_base(units), [1.0 * scale, -2.0 * scale, 3.0 * scale])
        want = gp.translate(_base(units), translation=SHIFT)
        _close(moved.potential(XYZ, T0), want.potential(XYZ, T0))


def test_function_must_return_a_quantity() -> None:
    """Bare numbers from a function are refused, not read in some unit."""
    moved = gp.translate(_base(), gp.params.Custom(lambda t: jnp.zeros(3)))  # noqa: ARG005
    with pytest.raises(UnitConversionError):
        moved.potential(XYZ, T0)


def test_density() -> None:
    rho = gp.density_of(gp.HernquistPotential(m_tot=1e11, r_s=5.0, units=G))
    moved = gp.translate(rho, translation=PATH)
    assert isinstance(moved, gp.TransformedDensity)
    _close(moved.density(XYZ, T), rho.density(XYZ - PATH(T), T))


def test_translate_after_a_rotation() -> None:
    """In a pipe the operators act left to right: turn, then move."""
    base, turn = _base(), cx.ops.GalileanRotation.from_euler("x", u.Q(90.0, "deg"))
    piped = gp.TransformedPotential(base, turn | gp.ops.Translate(PATH))
    nested = gp.translate(gp.TransformedPotential(base, turn), PATH)
    for method in METHODS:
        _close(getattr(piped, method)(XYZ, T), getattr(nested, method)(XYZ, T), 1e-11)


def test_one_position_at_many_times() -> None:
    """A moving potential has one value per time; a static one ignores the times."""
    base = _base()
    moving = gp.translate(base, PATH)
    assert moving.potential(XYZ[0], T).shape == (16,)
    assert moving.gradient(XYZ[0], T).shape == (16, 3)
    fixed = gp.translate(base, SHIFT)
    assert fixed.potential(XYZ[0], T).shape == base.potential(XYZ[0], T).shape == ()


def test_gradients_reach_the_translation_and_the_base() -> None:
    """At fixed x the derivative in d is minus the gradient in x."""
    xyz, base = XYZ[0], _base()

    def phi(d: jax.Array, m: jax.Array) -> jax.Array:
        pot = gp.MiyamotoNagaiPotential(m_tot=m, a=3.0, b=0.3, units=G)
        return gp.translate(pot, u.Q(d, "kpc"))._potential(xyz.ustrip("kpc"), 0.0)

    d_shift, d_m = jax.grad(phi, argnums=(0, 1))(SHIFT.ustrip("kpc"), jnp.asarray(1e11))
    moved = gp.translate(base, SHIFT)
    want = -moved.gradient(xyz, T0).ustrip("kpc/Myr2")
    np.testing.assert_allclose(d_shift, want, rtol=1e-12)
    want = moved.potential(xyz, T0).ustrip("kpc2/Myr2") / 1e11
    np.testing.assert_allclose(d_m, want, rtol=1e-12)
