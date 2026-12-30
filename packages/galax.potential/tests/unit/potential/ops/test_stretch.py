"""Tests for `galax.potential.ops.Stretch` and `ZStretch`."""

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

G = "galactic"
T0 = u.Q(0.0, "Gyr")
_HERNQUIST = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units=G)


def test_stretch_is_active() -> None:
    """A stretch moves the point (x, y, z) to (x, a y, b z), and back."""
    op = gp.ops.Stretch(y_over_x=2.0, z_over_x=0.5)
    q = u.Q([1.0, 1.0, 1.0], "kpc")
    _, moved = op(T0, q)
    assert jnp.array_equal(u.ustrip("kpc", moved), jnp.asarray([1.0, 2.0, 0.5]))
    _, back = op.inverse(T0, moved)
    assert jnp.array_equal(u.ustrip("kpc", back), jnp.asarray([1.0, 1.0, 1.0]))

    _, moved = gp.ops.ZStretch(q_z=0.5)(T0, q)
    assert jnp.array_equal(u.ustrip("kpc", moved), jnp.asarray([1.0, 1.0, 0.5]))


def test_inertial_only_when_constant() -> None:
    """A stretch with a ratio that changes in time is not inertial."""

    def ratio(t: u.Q) -> object:
        return 1 + u.ustrip(u.unit("Gyr"), t)

    assert gp.ops.Stretch(0.8, 0.6).is_inertial
    assert gp.ops.ZStretch(0.6).is_inertial
    assert gp.ops.Stretch(0.8).inverse.is_inertial
    assert not gp.ops.Stretch(y_over_x=ratio).is_inertial
    assert not gp.ops.Stretch(z_over_x=ratio).is_inertial
    assert not gp.ops.ZStretch(ratio).is_inertial


def test_flatten_is_the_base_at_the_point_moved_back() -> None:
    """A stretched potential at (x, y, z) is the base's at (x, y / a, z / b).

    Not bitwise: the operator multiplies by 1 / a.
    """
    xyz = u.Q(jax.random.normal(jax.random.key(0), (20, 3)), "kpc") * 4
    for got, back in (
        (gp.TransformedPotential(_HERNQUIST, gp.ops.Stretch(0.8, 0.6)), [1, 0.8, 0.6]),
        (gp.flatten(_HERNQUIST, q_z=0.6), [1, 1, 0.6]),
    ):
        np.testing.assert_allclose(
            u.ustrip("kpc2/Myr2", got.potential(xyz, T0)),
            u.ustrip("kpc2/Myr2", _HERNQUIST.potential(xyz / jnp.asarray(back), T0)),
            rtol=1e-14,
        )


def test_flatten_a_density_or_a_potential() -> None:
    """The result is the kind of the base, unchanged at the default ratio."""
    rho = gp.density_of(_HERNQUIST)
    xyz = u.Q([1.0, 2.0, 3.0], "kpc")
    flat = gp.flatten(rho, q_z=0.5)
    assert isinstance(flat, gp.TransformedDensity)
    want = rho.density(u.Q([1.0, 2.0, 6.0], "kpc"), T0)
    assert jnp.allclose(flat.density(xyz, T0).ustrip(want.unit), want.value, rtol=1e-14)

    same = gp.flatten(_HERNQUIST)
    assert isinstance(same, gp.TransformedPotential)
    assert same.potential(xyz, T0) == _HERNQUIST.potential(xyz, T0)


def test_time_dependent_ratio_with_a_batch_of_times() -> None:
    """A ratio that depends on time is read at each point's own time."""
    op = gp.ops.Stretch(y_over_x=lambda t: 1 + u.ustrip(u.unit("Gyr"), t))
    t = u.Q([0.0, 1.0, 2.0], "Gyr")
    _, moved = op(t, u.Q([[1.0, 1.0, 1.0]] * 3, "kpc"))
    assert jnp.array_equal(u.ustrip("kpc", moved)[:, 1], jnp.asarray([1.0, 2.0, 3.0]))
    _, back = op.inverse(t, moved)
    np.testing.assert_allclose(u.ustrip("kpc", back), 1.0, rtol=1e-15)


def test_mass_scales_by_det_f() -> None:
    """A stretched density keeps its value along the moved points: M -> a b M.

    Checked by a tensor Gauss-Legendre quadrature of a Gaussian density over a
    box reaching 10 scale lengths along each stretched axis, which holds all
    but about 5e-23 of the mass.
    """
    m, r_s, a, b = 1e10, 1.0, 0.7, 0.4
    rho = gp.GaussianDensity(m_tot=u.Q(m, "Msun"), r_s=u.Q(r_s, "kpc"), units=G)
    erho = gp.TransformedDensity(rho, gp.ops.Stretch(a, b))
    x, w = np.polynomial.legendre.leggauss(64)
    half = 10 * r_s * np.asarray([1.0, a, b])
    nodes = [jnp.asarray(x * h) for h in half]
    weights = [jnp.asarray(w * h) for h in half]
    xyz = jnp.stack(jnp.meshgrid(*nodes, indexing="ij"), axis=-1)
    wgt = (
        weights[0][:, None, None]
        * weights[1][None, :, None]
        * weights[2][None, None, :]
    )
    mass = jnp.sum(wgt * erho.density(xyz.reshape(-1, 3), 0.0).reshape(wgt.shape))
    np.testing.assert_allclose(float(mass), a * b * m, rtol=1e-12)


def test_ratios_are_dimensionless_parameters() -> None:
    """A number becomes a `Constant`, kept by the inverse.

    A length, as a quantity or a `Constant`, is refused.
    """
    op = gp.ops.Stretch(0.8, 0.6)
    assert isinstance(op.y_over_x, gp.params.Constant)
    assert isinstance(op.inverse.z_over_x, gp.params.Constant)
    with pytest.raises(ValueError, match="dimensionless"):
        gp.ops.Stretch(u.Q(1.0, "kpc"))
    with pytest.raises(ValueError, match="dimensionless"):
        gp.ops.Stretch(gp.params.Constant(u.Q(2.0, "kpc")))


def test_inverse_keeps_the_leaves() -> None:
    """A ratio that changes in time keeps its arrays as leaves of the inverse."""
    q = gp.params.Linear(slope=u.Q(0.01, "1/Gyr"), point_value=u.Q(0.8, ""))
    for xop in (gp.ops.Stretch(y_over_x=q, z_over_x=0.6), gp.ops.ZStretch(q)):
        assert len(jax.tree.leaves(xop.inverse)) == len(jax.tree.leaves(xop))
