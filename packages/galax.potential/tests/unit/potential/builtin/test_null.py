from jaxtyping import Array
from typing import Any, override

import pytest

import quaxed.numpy as jnp
import unxt as u
import unxt.unitsystems as usx

import galax.potential as gp
import galax.potential.custom_types as gt
from ..test_core import AbstractSinglePotential_Test


class TestNullPotential(AbstractSinglePotential_Test):
    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.NullPotential]:
        return gp.NullPotential

    @pytest.fixture(scope="class")
    def fields_(self, field_units: usx.AbstractUnitSystem) -> dict[str, Any]:
        return {"units": field_units}

    # ==========================================================================

    @override
    def test_init_units_from_name(
        self, pot_cls: type[gp.AbstractPotential], fields_unitless: dict[str, Array]
    ) -> None:
        """Test unit system from named string."""
        fields_unitless.pop("units")

        pot = pot_cls(**fields_unitless, units="dimensionless")
        assert pot.units == usx.dimensionless

        pot = pot_cls(**fields_unitless, units="solarsystem")
        assert pot.units == usx.solarsystem

        pot = pot_cls(**fields_unitless, units="galactic")
        assert pot.units == usx.galactic

        with pytest.raises(ValueError, match="invalid_value"):
            pot_cls(**fields_unitless, units="invalid_value")

    # ==========================================================================

    def test_potential(self, pot: gp.NullPotential, x: gt.QuSz3) -> None:
        """Test :meth:`NullPotential.potential`."""
        expect = u.Q(0.0, pot.units["specific energy"])
        assert jnp.isclose(pot.potential(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/null", atol=1e-8
    )
    def test_gradient(self, pot: gp.NullPotential, x: gt.QuSz3) -> None:
        """Test :meth:`NullPotential.gradient`."""
        return pot.gradient(x, t=0).ustrip(pot.units["acceleration"])

    def test_density(self, pot: gp.NullPotential, x: gt.QuSz3) -> None:
        """Test :meth:`NullPotential.density`."""
        expect = u.Q(0.0, pot.units["mass density"])
        assert jnp.isclose(pot.density(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/null", atol=1e-8
    )
    def test_hessian(self, pot: gp.NullPotential, x: gt.QuSz3) -> None:
        """Test :meth:`NullPotential.hessian`."""
        return pot.hessian(x, t=0).ustrip("1/Myr2")

    # ---------------------------------
    # Convenience methods

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/null", atol=1e-8
    )
    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: gt.QuSz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        return pot.tidal_tensor(x, t=0).ustrip("1/Myr2")


# ==============================================================================
# The module functions


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_module_zeros(dtype: Any) -> None:
    """Every function of `galax.potential.null` is zero, in the dtype of its input."""
    p = {"G": jnp.asarray(1.0, dtype=dtype)}
    r, xyz = jnp.asarray(2.0, dtype=dtype), jnp.ones(3, dtype=dtype)

    for name in (
        "potential",
        "density",
        "laplacian",
        "mass_enclosed",
        "dpotential_dr",
        "d2potential_dr2",
    ):
        out = getattr(gp.null, name)(p, r)
        assert out.shape == (), name
        assert out.dtype == dtype, name
        assert out == 0, name

    grad, hess = gp.null.gradient(p, xyz), gp.null.hessian(p, xyz)
    assert grad.shape == (3,)
    assert grad.dtype == dtype
    assert hess.shape == (3, 3)
    assert hess.dtype == dtype
    assert not grad.any()
    assert not hess.any()


def test_laplacian_float32_input() -> None:
    """The class Laplacian of a float32 position is float32, also with x64 on."""
    pot = gp.NullPotential(units="galactic")
    x32 = u.Q(jnp.asarray([[1.0, 2.0, 3.0]], dtype=jnp.float32), "kpc")
    t32 = u.Q(jnp.float32(0), "Myr")

    assert gp.laplacian(pot, x32, t32).dtype == jnp.float32
    assert gp.laplacian(pot, x32.value, t32.value).dtype == jnp.float32
