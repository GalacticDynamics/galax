from typing import Any

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
import galax.potential.custom_types as gt
from ..test_core import AbstractSinglePotential_Test
from .test_common import ParameterRSMixin, ParameterVCMixin


class TestLogarithmicPotential(
    AbstractSinglePotential_Test,
    # Parameters
    ParameterVCMixin,
    ParameterRSMixin,
):
    """Test the `galax.potential.LogarithmicPotential` class."""

    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.LogarithmicPotential]:
        return gp.LogarithmicPotential

    @pytest.fixture(scope="class")
    def fields_(
        self,
        field_v_c: u.Q,
        field_r_s: u.Q,
        field_units: u.AbstractUnitSystem,
    ) -> dict[str, Any]:
        return {"v_c": field_v_c, "r_s": field_r_s, "units": field_units}

    # ==========================================================================

    def test_potential(self, pot: gp.LogarithmicPotential, x: gt.QuSz3) -> None:
        exp = u.Q(0.0685455, unit="kpc2 / Myr2")
        got = pot.potential(x, t=0)
        assert jnp.isclose(got, exp, atol=u.Q(1e-8, exp.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/logarithmic", atol=1e-8
    )
    def test_gradient(self, pot: gp.LogarithmicPotential, x: gt.QuSz3) -> None:
        return pot.gradient(x, t=0).ustrip(pot.units["acceleration"])

    def test_density(self, pot: gp.LogarithmicPotential, x: gt.QuSz3) -> None:
        exp = u.Q(67661373.89566506, "solMass / kpc3")
        got = pot.density(x, t=0)
        assert jnp.isclose(got, exp, atol=u.Q(1e-8, exp.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/logarithmic", atol=1e-8
    )
    def test_hessian(self, pot: gp.LogarithmicPotential, x: gt.QuSz3) -> None:
        return pot.hessian(x, t=0).ustrip("1/Myr2")

    # ---------------------------------
    # Convenience methods

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/logarithmic", atol=1e-8
    )
    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: gt.QuSz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        return pot.tidal_tensor(x, t=0).ustrip("1/Myr2")


# ==============================================================================
# The module functions


def test_radial_functions_at_the_ends_and_at_the_scale_radius() -> None:
    """``dpotential_dr`` by autodiff matches the closed form at the ends and at ``r_s``.

    The mass inside ``r = 0`` is exactly 0.
    """
    pot = gp.LogarithmicPotential(
        v_c=u.Q(220.0, "km/s"), r_s=u.Q(5.0, "kpc"), units="galactic"
    )
    p = pot.params(0.0)
    v2, rs = p["v_c"] ** 2, p["r_s"]

    for r in (1e-8 * rs, 1e-3 * rs, rs, 1e3 * rs, 1e8 * rs):
        np.testing.assert_allclose(
            gp.logarithmic.dpotential_dr(p, r), v2 * r / (rs**2 + r**2), rtol=1e-14
        )
    # The slope is zero at the centre, and tends to v_c^2 / r far out.
    assert gp.logarithmic.dpotential_dr(p, 0.0) == 0.0
    assert gp.logarithmic.mass_enclosed(p, 0.0) == 0.0
    r = 1e8 * rs
    np.testing.assert_allclose(gp.logarithmic.dpotential_dr(p, r) * r, v2, rtol=1e-14)


def log_derivatives(
    name: str, r_s: float, units: str, r_kpc: list[float]
) -> np.ndarray:
    """Orders 0 to 4 in ln r of a function made dimensionless."""
    pot = gp.LogarithmicPotential(
        v_c=u.Q(220.0, "km/s"), r_s=u.Q(r_s, "kpc"), units=units
    )
    p = pot.params(0.0)
    kpc = u.Q(1.0, "kpc").ustrip(pot.units["length"])
    scale = (4 * jnp.pi * p["G"] if name == "density" else 1.0) / p["v_c"] ** 2

    def f(x):
        r = jnp.exp(x) * kpc
        return scale * getattr(gp.logarithmic, name)(p, r) * r**2

    fs = [f]
    for _ in range(4):
        fs.append(jax.jacfwd(fs[-1]))
    x = jnp.log(jnp.asarray(r_kpc))
    out = np.array([jax.vmap(g)(x) for g in fs])
    assert np.all(np.isfinite(out))
    return out


# A scale length of 0 is allowed, so the functions can't use r / r_s.
@pytest.mark.parametrize("r_s", [5.0, 0.0])
@pytest.mark.parametrize("name", ["density", "d2potential_dr2"])
def test_radial_derivatives_in_si_units(name: str, r_s: float) -> None:
    """Four derivatives in ln r are the same in SI as in galactic units.

    With the square of ``r_s**2 + r**2`` in the denominator, they overflow in SI
    units and are wrong without being NaN.
    """
    r = [0.01, 1.0, 5.0, 15.0, 100.0, 1e3, 1e6]
    got = log_derivatives(name, r_s, "si", r)
    want = log_derivatives(name, r_s, "galactic", r)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("r_s", [5.0, 0.0])
@pytest.mark.parametrize("name", ["density", "d2potential_dr2"])
def test_radial_derivatives_in_float32(name: str, r_s: float) -> None:
    """Four derivatives in ln r are right in float32, in galactic units.

    With the square of ``r_s**2 + r**2`` in the denominator, they overflow far
    out. With the small ``G`` in the same denominator as ``r``, those of the
    density overflow close in.
    """
    r = [1.0, 5.0, 20.0, 100.0]
    want = log_derivatives(name, r_s, "galactic", r)
    with jax.enable_x64(False):  # noqa: FBT003
        got = log_derivatives(name, r_s, "galactic", r)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=1e-2)
