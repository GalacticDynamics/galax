from typing import Any

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from ..test_core import AbstractSinglePotential_Test
from .test_common import (
    ParameterMTotMixin,
    ParameterShapeHRMixin,
    ParameterShapeHZMixin,
)
from galax.potential._src.builtin import mn3
from galax.potential.custom_types import Sz3


class TestMN3ExponentialPotential(
    AbstractSinglePotential_Test,
    # Parameters
    ParameterMTotMixin,
    ParameterShapeHRMixin,
    ParameterShapeHZMixin,
):
    """Test the `galax.potential.MN3ExponentialPotential` class."""

    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.MN3ExponentialPotential]:
        return gp.MN3ExponentialPotential

    @pytest.fixture(scope="class")
    def fields_(
        self,
        field_m_tot: u.Quantity,
        field_h_R: u.Quantity,
        field_h_z: u.Quantity,
        field_units: u.AbstractUnitSystem,
    ) -> dict[str, Any]:
        return {
            "m_tot": field_m_tot,
            "h_R": field_h_R,
            "h_z": field_h_z,
            "units": field_units,
        }

    # ==========================================================================

    def test_potential(self, pot: gp.MN3ExponentialPotential, x: Sz3) -> None:
        expect = u.Q(-1.15401718, pot.units["specific energy"])
        assert jnp.isclose(pot.potential(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/exponential", atol=1e-8
    )
    def test_gradient(self, pot: gp.MN3ExponentialPotential, x: Sz3) -> None:
        return pot.gradient(x, t=0).ustrip(pot.units["acceleration"])

    def test_density(self, pot: gp.MN3ExponentialPotential, x: Sz3) -> None:
        expect = u.Q(731_782_542.3781165, pot.units["mass density"])
        assert jnp.isclose(pot.density(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/exponential", atol=1e-8
    )
    def test_hessian(self, pot: gp.MN3ExponentialPotential, x: Sz3) -> None:
        return pot.hessian(x, t=0).ustrip("1/Myr2")

    # ---------------------------------
    # Convenience methods

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/exponential", atol=1e-8
    )
    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: Sz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        return pot.tidal_tensor(x, t=0).ustrip("1/Myr2")


class TestMN3Sech2Potential(
    AbstractSinglePotential_Test,
    # Parameters
    ParameterMTotMixin,
    ParameterShapeHRMixin,
    ParameterShapeHZMixin,
):
    """Test the `galax.potential.MN3Sech2Potential` class."""

    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.MN3Sech2Potential]:
        return gp.MN3Sech2Potential

    @pytest.fixture(scope="class")
    def fields_(
        self,
        field_m_tot: u.Quantity,
        field_h_R: u.Quantity,
        field_h_z: u.Quantity,
        field_units: u.AbstractUnitSystem,
    ) -> dict[str, Any]:
        return {
            "m_tot": field_m_tot,
            "h_R": field_h_R,
            "h_z": field_h_z,
            "units": field_units,
        }

    # ==========================================================================

    def test_potential(self, pot: gp.MN3Sech2Potential, x: Sz3) -> None:
        expect = u.Q(-1.13545211, pot.units["specific energy"])
        assert jnp.isclose(pot.potential(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/sech2", atol=1e-8
    )
    def test_gradient(self, pot: gp.MN3Sech2Potential, x: Sz3) -> None:
        return pot.gradient(x, t=0).ustrip(pot.units["acceleration"])

    def test_density(self, pot: gp.MN3Sech2Potential, x: Sz3) -> None:
        expect = u.Q(211_769_063.98948175, pot.units["mass density"])
        assert jnp.isclose(pot.density(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/sech2", atol=1e-8
    )
    def test_hessian(self, pot: gp.MN3Sech2Potential, x: Sz3) -> None:
        return pot.hessian(x, t=0).ustrip("1/Myr2")

    # ---------------------------------
    # Convenience methods

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/mn3/sech2", atol=1e-8
    )
    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: Sz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        return pot.tidal_tensor(x, t=0).ustrip("1/Myr2")


# ==============================================================================
# The module functions

KW = {"m_tot": u.Q(1e11, "Msun"), "h_R": u.Q(3.0, "kpc"), "h_z": u.Q(0.3, "kpc")}
MODULES = {
    "exponential": (gp.MN3ExponentialPotential, gp.mn3exponential),
    "sech2": (gp.MN3Sech2Potential, gp.mn3sech2),
}
XYZ = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.3, 0.2, 0.1], [20.0, 1.0, 0.5]])


@pytest.mark.parametrize("positive_density", [False, True])
@pytest.mark.parametrize("kind", MODULES)
def test_module_is_the_sum_of_three_miyamoto_nagai(kind, positive_density):
    """The kernel sums three Miyamoto-Nagai kernels, with fit tables rebuilt here."""
    cls, module = MODULES[kind]
    pot = cls(**KW, positive_density=positive_density, units="galactic")
    p = pot.params(0.0)

    # The fit of Smith et al. (2015), written out again with NumPy.
    table = mn3.MN3_K_POS_DENS if positive_density else mn3.MN3_K_NEG_DENS
    coeffs = mn3.MN3_B_COEFFS_EXP if kind == "exponential" else mn3.MN3_B_COEFFS_SECH2
    hzR = float(p["h_z"] / p["h_R"])
    b_hR = float(np.dot(coeffs, [hzR**3, hzR**2, hzR]))
    vec = table @ np.vander([b_hR], 5)[0]
    comps = [
        {
            "G": p["G"],
            "m_tot": vec[i] * p["m_tot"],
            "a": vec[3 + i] * p["h_R"],
            "b": b_hR * p["h_R"],
        }
        for i in range(3)
    ]
    for point in XYZ:
        want_phi = sum(gp.miyamotonagai.potential(c, point) for c in comps)
        want_rho = sum(gp.miyamotonagai.density(c, point) for c in comps)
        kw = {"positive_density": positive_density}
        np.testing.assert_allclose(
            module.potential(p, point, **kw), want_phi, rtol=1e-12
        )
        np.testing.assert_allclose(module.density(p, point, **kw), want_rho, rtol=1e-12)


@pytest.mark.parametrize("kind", MODULES)
def test_constants_of_the_potential_set_the_scale(kind):
    """Doubling ``G`` in ``constants`` doubles the potential and the Laplacian.

    The three components used to be built with the default constants, so the
    ``G`` of the MN3 potential was ignored.
    """
    cls, _ = MODULES[kind]
    default = cls(**KW, units="galactic")
    G2 = {"G": 2 * default.constants["G"]}
    doubled = cls(**KW, units="galactic", constants=G2)

    np.testing.assert_allclose(
        doubled.potential(XYZ, 0.0), 2 * default.potential(XYZ, 0.0), rtol=1e-14
    )
    # The density does not depend on G; the Laplacian is 4 pi G times it.
    np.testing.assert_allclose(
        doubled.density(XYZ, 0.0), default.density(XYZ, 0.0), rtol=1e-14
    )
    np.testing.assert_allclose(
        doubled.laplacian(XYZ, 0.0), 2 * default.laplacian(XYZ, 0.0), rtol=1e-14
    )
    # The components take the constants of the MN3 potential too.
    for comp in doubled._get_mn_components(0.0):
        assert comp.constants["G"] == doubled.constants["G"]


@pytest.mark.parametrize("kind", MODULES)
def test_positive_density_option(kind):
    """The keyword picks the fit table and changes the result.

    The density with ``positive_density=True`` is positive on a grid in the disk;
    the other table gives a negative density somewhere on the grid.
    """
    cls, module = MODULES[kind]
    p = cls(**KW, units="galactic").params(0.0)

    assert module.potential(p, XYZ[0]) == module.potential(
        p, XYZ[0], positive_density=False
    )
    assert module.potential(p, XYZ[0]) != module.potential(
        p, XYZ[0], positive_density=True
    )

    R = jnp.linspace(0.1, 40.0, 60)
    z = jnp.linspace(0.0, 6.0, 20)
    grid = jnp.stack(jnp.meshgrid(R, jnp.zeros(1), z, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    dens_pos = jax.vmap(lambda q: module.density(p, q, positive_density=True))(grid)
    dens_neg = jax.vmap(lambda q: module.density(p, q, positive_density=False))(grid)
    assert bool(jnp.all(dens_pos > 0))
    assert bool(jnp.any(dens_neg < 0))


@pytest.mark.parametrize("positive_density", [False, True])
@pytest.mark.parametrize("kind", MODULES)
def test_components_sum_to_the_potential(kind, positive_density):
    """The three Miyamoto-Nagai components of a class sum to its potential.

    ``_get_mn_components`` is the one use of the fit tables that the module
    functions do not cover; it feeds the actionangle and agama comparisons.
    """
    cls, _ = MODULES[kind]
    pot = cls(**KW, positive_density=positive_density, units="galactic")
    comps = pot._get_mn_components(0.0)
    total = sum(c.potential(XYZ, 0.0) for c in comps)
    np.testing.assert_allclose(total, pot.potential(XYZ, 0.0), rtol=1e-13)


@pytest.mark.parametrize("kind", MODULES)
def test_time_dependent_parameter(kind):
    """A time-dependent ``m_tot`` works, and the potential follows it."""
    cls, _ = MODULES[kind]
    slope = u.Q(1e10, "Msun / Gyr")
    lin = gp.params.Linear(
        slope=slope, point_time=u.Q(0, "Gyr"), point_value=KW["m_tot"]
    )
    pot = cls(**{**KW, "m_tot": lin}, units="galactic")
    xyz, t = u.Q(np.asarray(XYZ), "kpc"), u.Q(1.0, "Gyr")
    now, then = pot.potential(xyz, t), pot.potential(xyz, u.Q(0.0, "Gyr"))
    np.testing.assert_allclose(
        u.ustrip("kpc2 / Myr2", now), 1.1 * u.ustrip("kpc2 / Myr2", then), rtol=1e-13
    )
