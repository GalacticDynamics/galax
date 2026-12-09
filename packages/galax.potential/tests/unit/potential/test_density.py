"""Tests for `galax.potential.AbstractDensity` and `galax.potential.DensityOf`."""

import equinox as eqx
import jax
import pytest

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.fields as gf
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


def test_symmetry_is_shared() -> None:
    assert gp.Symmetry is gf.Symmetry
    assert issubclass(gp.AbstractPotential, gf.AbstractScalarField)
    assert issubclass(gp.AbstractDensity, gf.AbstractScalarField)


def test_neither_subclasses_the_other() -> None:
    assert not issubclass(gp.AbstractPotential, gp.AbstractDensity)
    assert not issubclass(gp.AbstractDensity, gp.AbstractPotential)
    assert not issubclass(gp.DensityOf, gp.AbstractPotential)


def test_density_class_level_symmetry_is_converted() -> None:
    """A class-level `symmetry` string becomes a `Symmetry`, as on a potential."""

    class Constant(gp.AbstractDensity):
        units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
        symmetry = "spherical"

        def _density(self, xyz, t, /):
            return jnp.ones(jnp.shape(t))

    assert Constant.symmetry is gp.Symmetry.SPHERICAL
    rho = Constant(units=G)
    assert rho.symmetry is gp.Symmetry.SPHERICAL
    assert rho.params(0.0) == {}  # a density has no `G`

    # So a `RadialPos` is accepted, as for a spherical potential.
    radial = cx.vecs.RadialPos(r=u.Q(8.0, "kpc"))
    assert rho.density(radial, u.Q(0.0, "Gyr")).value == 1.0

    with pytest.raises(ValueError, match="Unknown symmetry 'sphericl'"):

        class Misspelled(Constant):
            symmetry = "sphericl"


def test_density_params_follow_the_parameter_fields() -> None:
    """`params(t)` evaluates a density's `ParameterField` s, and adds no ``G``."""

    class Scaled(gp.AbstractDensity):
        units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
        scale: gp.params.ParameterField = gp.params.ParameterField(  # type: ignore[assignment]
            dimensions="mass density"
        )

        def _density(self, xyz, t, /):
            return self.params(t)["scale"] * jnp.ones(jnp.shape(t))

    assert tuple(Scaled.param_objs) == ("scale",)
    rho = Scaled(units=G, scale=gp.params.ConstantParameter(u.Q(2.0, "Msun / kpc3")))
    assert tuple(rho.param_objs) == ("scale",)
    assert tuple(rho.params(0.0)) == ("scale",)
    assert rho.density(u.Q([1.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Gyr")).value == 2.0


@pytest.mark.parametrize("pot", POTENTIALS, ids=_ids)
def test_density_of_matches_the_potential(pot: gp.AbstractPotential) -> None:
    rho = gp.DensityOf(pot)

    assert rho.potential is pot
    assert rho.units == pot.units
    assert rho.symmetry is pot.symmetry
    assert rho.params(0.0) == {}

    expected = pot.density(XYZ, T)
    assert expected.unit == pot.units["mass density"]
    out = rho.density(XYZ, T)
    assert out.unit == pot.units["mass density"]
    assert jnp.all(out == expected)
    assert jnp.all(rho(XYZ, T) == expected)

    # The array contract of `_density`: bare arrays in the unit system.
    xyz = XYZ.ustrip(pot.units["length"])
    t = T.ustrip(pot.units["time"])
    assert jnp.all(rho._density(xyz, t) == pot._density(xyz, t))


@pytest.mark.parametrize("pot", POTENTIALS, ids=_ids)
def test_public_density_inputs(pot: gp.AbstractPotential) -> None:
    """A density takes the same inputs as a potential, with the same outputs."""
    rho = gp.DensityOf(pot)
    usys = pot.units
    xyz, t = XYZ.ustrip(usys["length"]), T.ustrip(usys["time"])

    # Arrays in the unit system give an array, not a Quantity.
    out = rho.density(xyz, t)
    assert not isinstance(out, u.AbstractQuantity)
    assert jnp.all(out == pot.density(xyz, t))
    assert jnp.all(rho.density(xyz, t=t) == out)

    # Quantities
    assert jnp.all(rho.density(XYZ, T) == pot.density(XYZ, T))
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


@pytest.mark.parametrize("pot", POTENTIALS, ids=_ids)
def test_jit_and_vmap_of_density(pot: gp.AbstractPotential) -> None:
    rho = gp.DensityOf(pot)
    xyz, t = XYZ.ustrip(pot.units["length"]), T.ustrip(pot.units["time"])
    expected = rho._density(xyz, t)

    jitted = eqx.filter_jit(lambda r, x, t: r._density(x, t))
    assert jnp.all(jitted(rho, xyz, t) == expected)

    mapped = jax.vmap(rho._density)
    assert jnp.allclose(mapped(xyz, t), expected, rtol=1e-12, atol=0)
