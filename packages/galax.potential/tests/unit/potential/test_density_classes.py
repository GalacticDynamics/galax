"""Tests for the density classes of the closed-form spherical profiles.

Each density class has the parameters of its potential class, and its
``_density`` calls the same module function as the potential's, so it equals
`galax.potential.DensityOf` of that potential bit for bit.
"""

import jax
import numpy as np
import pytest

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

G = "galactic"
# Values are (number, unit) and made into Quantities by `quantities`, so a test
# can make them at the precision in effect then.
M = (1e12, "Msun")
RS = (5, "kpc")

# (potential class, density class, parameters). Lengths avoid 1 kpc.
PAIRS = [
    (gp.BurkertPotential, gp.BurkertDensity, {"m": M, "r_s": RS}),
    (gp.GaussianPotential, gp.GaussianDensity, {"m_tot": M, "r_s": RS}),
    (gp.HernquistPotential, gp.HernquistDensity, {"m_tot": M, "r_s": RS}),
    (gp.IsochronePotential, gp.IsochroneDensity, {"m_tot": M, "r_s": RS}),
    (gp.JaffePotential, gp.JaffeDensity, {"m_tot": M, "r_s": RS}),
    (gp.NFWPotential, gp.NFWDensity, {"m": M, "r_s": RS}),
    (gp.gNFWPotential, gp.gNFWDensity, {"m": M, "r_s": RS, "gamma": 0.5}),
    (
        gp.HardCutoffNFWPotential,
        gp.HardCutoffNFWDensity,
        {"m": M, "r_s": RS, "r_t": (20, "kpc")},
    ),
    (gp.PlummerPotential, gp.PlummerDensity, {"m_tot": M, "r_s": RS}),
    (
        gp.PowerLawCutoffPotential,
        gp.PowerLawCutoffDensity,
        {"m_tot": M, "alpha": 1.5, "r_c": RS},
    ),
    (
        gp.StoneOstriker15Potential,
        gp.CoredTruncatedIsothermalDensity,
        {"m_tot": M, "r_c": (0.8, "kpc"), "r_h": RS},
    ),
    (
        gp.ZhaoPotential,
        gp.ZhaoDensity,
        {"m": M, "r_s": RS, "alpha": 0.5, "beta": 4.0, "gamma": 1.0},
    ),
]
IDS = [d.__name__ for _, d, _ in PAIRS]

# Radii from well inside the scale radius to well outside the truncation radius,
# each along three directions.
RADII = np.array([1e-3, 0.05, 0.5, 3.0, 5.0, 12.0, 25.0, 80.0, 500.0])
DIRECTIONS = np.array([[1.0, 0.0, 0.0], [2.0, -3.0, 6.0], [-1.0, 4.0, 0.5]])
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]
XYZ = (RADII[:, None, None] * DIRECTIONS).reshape(-1, 3)  # kpc
T = np.resize(np.array([0.0, 0.5, 1.0, 2.0, 5.0]), len(XYZ))  # Gyr


@pytest.fixture(params=PAIRS, ids=IDS)
def pair(request):
    """One (potential class, density class, parameters) triple."""
    return request.param


def quantities(params):
    """Return ``params`` with each ``(number, unit)`` made a Quantity."""
    return {k: u.Q(*v) if isinstance(v, tuple) else v for k, v in params.items()}


def build(pair):
    pot_cls, dens_cls, params = pair
    kw = quantities(params)
    return pot_cls(**kw, units=G), dens_cls(**kw, units=G)


# ---------------------------------------------------------------------------


def test_equals_density_of_float64(pair):
    pot, rho = build(pair)
    want = gp.DensityOf(pot)
    assert rho.units == pot.units

    got = rho._density(XYZ, T)
    assert got.dtype == jnp.float64
    assert np.all(np.isfinite(got))
    assert np.array_equal(got, want._density(XYZ, T))

    # The same through the public API, with Quantities.
    xyz, t = u.Q(XYZ, "kpc"), u.Q(T, "Gyr")
    assert jnp.all(rho.density(xyz, t) == want.density(xyz, t))
    assert jnp.all(rho(xyz, t) == pot.density(xyz, t))


def test_equals_density_of_float32(pair):
    with jax.enable_x64(False):  # noqa: FBT003
        pot, rho = build(pair)
        xyz = jnp.asarray(XYZ, dtype=jnp.float32)
        t = jnp.asarray(T, dtype=jnp.float32)

        got = rho._density(xyz, t)
        assert got.dtype == jnp.float32
        assert np.all(np.isfinite(got))
        assert np.array_equal(got, gp.DensityOf(pot)._density(xyz, t))


def test_radial_derivatives_in_si_units(pair):
    """Four derivatives in ln r, far out, are the same in SI as in galactic units.

    A power of a length in metres overflows in them, and the result is then
    wrong without being NaN.
    """
    _, dens_cls, params = pair
    x = jnp.log(jnp.array([0.01, 1.0, 15.0, 100.0, 1e3, 1e6]))  # kpc

    def log_slopes(units):
        rho = dens_cls(**quantities(params), units=units)
        kpc = u.Q(1.0, "kpc").ustrip(rho.units["length"])

        def f(x):
            return gp.density(rho, jnp.exp(x) * kpc * jnp.array([1.0, 0, 0]), 0.0)

        want = [f]
        for _ in range(4):
            want.append(jax.jacfwd(want[-1]))
        nu, *dnu = (np.asarray(jax.vmap(g)(x)) for g in want)
        ok = nu > 0  # the ones with a cutoff are 0 far out
        return np.array(dnu)[:, ok] / nu[ok]

    got, want = log_slopes("si"), log_slopes(G)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


def test_parameters_are_those_of_the_potential(pair):
    pot_cls, dens_cls, _ = pair
    pot, rho = build(pair)

    # Same names in the same order, with the same dimensions and defaults.
    fields = pot_cls.param_objs
    assert list(dens_cls.param_objs) == list(fields)
    for name, field in fields.items():
        assert dens_cls.param_objs[name].dimensions == field.dimensions
        assert dens_cls.param_objs[name].default == field.default

    p = rho.params(0.0)
    assert list(p) == list(fields)
    assert "G" not in p
    assert "G" in pot.params(0.0)
    for name, value in p.items():
        assert np.array_equal(value, pot.params(0.0)[name])

    assert not hasattr(rho, "constants")
    assert rho.spatial_symmetry is gp.SpatialSymmetry.SPHERICAL


def test_parameters_in_other_units_are_converted(pair):
    _, dens_cls, params = pair
    other_unit = {"mass": "kg", "length": "pc"}
    params = quantities(params)
    other = {
        k: v.uconvert(other_unit[str(v.unit.physical_type)])
        if isinstance(v, u.AbstractQuantity)
        else v
        for k, v in params.items()
    }

    rho, rho_other = dens_cls(**params, units=G), dens_cls(**other, units=G)
    p, p_other = rho.params(0.0), rho_other.params(0.0)
    for name in p:
        np.testing.assert_allclose(p_other[name], p[name], rtol=1e-12)
    np.testing.assert_allclose(
        rho_other._density(XYZ, T), rho._density(XYZ, T), rtol=1e-10
    )

    # `ustrip=False` gives Quantities in the unit system of the density.
    q = rho_other.params(0.0, ustrip=False)
    for name, field in dens_cls.param_objs.items():
        assert q[name].unit == rho.units[field.dimensions]


# Behaviour shared by every class, checked on one.


def test_radial_pos_gives_the_value_on_the_x_axis():
    rho = gp.HernquistDensity(m_tot=u.Q(*M), r_s=u.Q(*RS), units=G)
    t = u.Q(0.0, "Gyr")
    on_axis = rho.density(u.Q([8.0, 0.0, 0.0], "kpc"), t)
    assert jnp.all(rho.density(cx.vecs.RadialPos(r=u.Q(8.0, "kpc")), t) == on_axis)


def test_jit_and_vmap():
    rho = gp.HernquistDensity(m_tot=u.Q(*M), r_s=u.Q(*RS), units=G)
    want = rho._density(XYZ, T)

    # The density is a pytree, so it can be an argument of a jitted function.
    got = jax.jit(lambda r, x, t: r._density(x, t))(rho, XYZ, T)
    np.testing.assert_allclose(got, want, rtol=1e-12)

    # One point at a time, mapped over.
    got = jax.vmap(rho._density)(XYZ, T)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_time_dependent_parameter():
    m_tot = gp.params.Linear(
        slope=u.Q(-1e11, "Msun/Gyr"),
        point_time=u.Q(0, "Gyr"),
        point_value=u.Q(*M),
    )
    rho = gp.HernquistDensity(m_tot=m_tot, r_s=u.Q(*RS), units=G)
    pot = gp.HernquistPotential(m_tot=m_tot, r_s=u.Q(*RS), units=G)

    # Bare times are in Myr, the time unit of "galactic".
    np.testing.assert_allclose(rho.params(2000.0)["m_tot"], 8e11, rtol=1e-12)
    assert np.array_equal(rho._density(XYZ, T), gp.DensityOf(pot)._density(XYZ, T))


def test_eval_params_dispatches_on_a_density():
    rho = gp.HernquistDensity(m_tot=u.Q(*M), r_s=u.Q(*RS), units=G)
    assert gp.params.eval_params(rho, 0.0) == rho.params(0.0)


def test_user_subclass():
    class Uniform(gp.AbstractSingleDensity):
        rho0: gp.params.AbstractParameter = gp.params.ParameterField(  # type: ignore[assignment]
            dimensions="mass density"
        )
        q: gp.params.AbstractParameter = gp.params.ParameterField(  # type: ignore[assignment]
            dimensions="dimensionless", default=u.StaticQuantity(2.0, "")
        )

        def _density(self, xyz, t, /):
            return self.params(t)["q"] * self.params(t)["rho0"] * jnp.ones(len(xyz))

    assert list(Uniform.param_objs) == ["rho0", "q"]
    rho = Uniform(rho0=u.Q(1e7, "Msun/kpc3"), units=G)
    np.testing.assert_allclose(rho._density(XYZ, T), 2e7, rtol=1e-12)
