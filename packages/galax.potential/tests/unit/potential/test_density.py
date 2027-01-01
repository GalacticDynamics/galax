"""Tests for `galax.potential.AbstractDensity` and `galax.potential.DensityOf`."""

import equinox as eqx
import jax
import numpy as np
import pytest

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.potential as gp

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5, "kpc")

POTENTIALS = [
    gp.HernquistPotential(m_tot=M, r_s=RS, units=G),
    gp.NFWPotential(m=M, r_s=RS, units=G),
    gp.MiyamotoNagaiPotential(m_tot=M, a=RS, b=u.Q(1, "kpc"), units=G),
]

XYZ = u.Q([[1.0, 2.0, 3.0], [8.0, 0.0, 0.0], [-4.0, 5.0, 0.5], [0.1, -0.2, 0.3]], "kpc")
T = u.Q([0.0, 0.5, 1.0, 2.0], "Gyr")


def _ids(pot: gp.AbstractPotential) -> str:
    return type(pot).__name__


@pytest.mark.parametrize("pot", POTENTIALS, ids=_ids)
def test_density_of_matches_the_potential(pot: gp.AbstractPotential) -> None:
    rho = gp.DensityOf(pot)

    assert rho.spatial_symmetry is pot.spatial_symmetry

    expected = pot.density(XYZ, T)
    assert jnp.all(rho(XYZ, T) == expected)

    # The array contract of `_density`: bare arrays in the unit system.
    xyz = XYZ.ustrip(pot.units["length"])
    t = T.ustrip(pot.units["time"])
    assert jnp.all(rho._density(xyz, t) == pot._density(xyz, t))


class GaussianDensity(gp.AbstractDensity):
    """A density written directly against the base class, with no potential."""

    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    rho0: float = 2.0

    def _density(self, xyz, t, /):
        return self.rho0 * jnp.exp(-jnp.sum(xyz**2, axis=-1) / 2)


def test_direct_density_subclass() -> None:
    rho = GaussianDensity(units=G)
    assert rho.spatial_symmetry is gp.SpatialSymmetry.NONE

    with pytest.raises(TypeError, match="RadialPos needs 'spherical'"):
        rho.density(cx.vecs.RadialPos(r=u.Q(8.0, "kpc")), u.Q(0.0, "Gyr"))

    expected = 2.0 * jnp.exp(-jnp.sum(XYZ.ustrip("kpc") ** 2, axis=-1) / 2)
    out = rho(XYZ, T)
    assert out.unit == rho.units["mass density"]
    assert jnp.allclose(out.value, expected)


def test_public_density_inputs() -> None:
    """A density takes the same inputs as a potential, with the same outputs."""
    pot = POTENTIALS[0]
    rho = gp.DensityOf(pot)
    usys = pot.units
    xyz, t = XYZ.ustrip(usys["length"]), T.ustrip(usys["time"])

    # Arrays in the unit system give an array, not a Quantity.
    out = rho.density(xyz, t)
    assert not isinstance(out, u.AbstractQuantity)
    assert jnp.all(out == pot.density(xyz, t))
    assert jnp.all(rho.density(xyz, t=t) == out)

    # Quantities, with `t` as a keyword
    assert jnp.all(rho.density(XYZ, t=T) == pot.density(XYZ, t=T))

    # A coordinax vector, and a (q, t) pair as a four-vector
    q = cx.CartesianPos3D.from_(XYZ)
    assert jnp.all(rho.density(q, T) == pot.density(q, T))
    w4 = cx.FourVector(t=T, q=XYZ)
    assert jnp.all(rho.density(w4) == pot.density(w4))

    # Phase-space coordinates
    psc = gc.PhaseSpaceCoordinate(q=XYZ, p=u.Q(jnp.ones((4, 3)), "km/s"), t=T)
    assert jnp.all(rho.density(psc) == pot.density(psc))
    assert rho.density(psc).unit == usys["mass density"]


def test_density_of_radial_pos_follows_the_potential_symmetry() -> None:
    radial = cx.vecs.RadialPos(r=u.Q(8.0, "kpc"))
    t = u.Q(0.0, "Gyr")

    spherical = gp.DensityOf(POTENTIALS[0])
    assert jnp.all(spherical.density(radial, t) == POTENTIALS[0].density(radial, t))

    with pytest.raises(TypeError, match="RadialPos needs 'spherical'"):
        gp.DensityOf(POTENTIALS[2]).density(radial, t)


def test_density_of_takes_the_units_of_the_potential() -> None:
    pot = gp.HernquistPotential(m_tot=M, r_s=RS, units="solarsystem")
    rho = gp.DensityOf(pot)
    assert rho.units == pot.units
    assert rho(XYZ, T).unit == pot.units["mass density"]


_DISC = {"m_tot": u.Q(1e11, "Msun"), "a": u.Q(3.0, "kpc")}


@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (gp.MiyamotoNagaiPotential, _DISC | {"b": u.Q(0.3, "kpc")}),
        (gp.SatohPotential, _DISC | {"b": u.Q(0.3, "kpc")}),
        (gp.KuzminKutuzovPotential, _DISC | {"c": u.Q(0.5, "kpc")}),
    ],
)
def test_derivatives_of_a_disc_density(cls, params, jac) -> None:
    """The first two are the same in every unit system, and in float32.

    High powers of a length over- or underflow in them, and the result is then
    wrong without always being NaN. Gradients of a Jeans model need both.
    """
    xyz = np.array([[2, 0, 0.3], [8, 0, 0], [0.01, 0, 1e-3], [1e3, 0, 10], [2, 0, 1e4]])

    def derivatives(units, dtype):
        pot = cls(**params, units=units)
        kpc = dtype(u.Q(1.0, "kpc").ustrip(pot.units["length"]))

        def rho(x):
            return gp.density(pot, x * kpc, dtype(0))

        x = jnp.asarray(xyz, dtype=dtype)
        value, first, second = (jax.vmap(f)(x) for f in (rho, jac(rho), jac(jac(rho))))
        return first / value[:, None], second / value[:, None, None]

    want = derivatives("galactic", jnp.float64)
    pc = u.unitsystem("pc", "Myr", "Msun", "rad")
    for units, dtype, atol in [
        ("cgs", jnp.float64, 1e-12),
        ("galactic", jnp.float32, 1e-5),
        (pc, jnp.float32, 1e-5),
    ]:
        for a, b in zip(derivatives(units, dtype), want, strict=True):
            assert a.dtype == dtype
            scale = np.abs(b).max(axis=tuple(range(1, b.ndim)), keepdims=True)
            np.testing.assert_allclose(a / scale, b / scale, atol=atol)
