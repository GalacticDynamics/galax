"""Test the `galax.potential.Vogelsberger08TriaxialNFWPotential` class."""

from typing import Any, ClassVar

import mpmath as mp
import numpy as np
import pytest
from unxts.parametric import ParametricQuantity

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
import galax.potential.custom_types as gt
from ..param.test_field import ParameterFieldMixin
from ..test_core import AbstractSinglePotential_Test
from .test_common import ParameterMMixin, ParameterRSMixin, ParameterShapeQ1Mixin


class ShapeTransitionRadiusParameterMixin(ParameterFieldMixin):
    """Test the shape parameter."""

    @pytest.fixture(scope="class")
    def field_a_r(self) -> u.Quantity["dimensionless"]:
        return u.Q(1.0, "")

    # =====================================================

    def test_a_r_constant(self, pot_cls, fields):
        """Test the `a_r` parameter."""
        fields["a_r"] = u.Q(1.0, "")
        pot = pot_cls(**fields)
        assert pot.a_r(t=u.Q(0, "Myr")) == u.Q(1.0, "")

    def test_a_r_userfunc(self, pot_cls, fields):
        """Test the `a_r` parameter."""

        def cos_a_r(t: u.Quantity["time"]) -> ParametricQuantity[""]:
            return u.Q(10 * jnp.cos(t.ustrip("Myr")), "")

        fields["a_r"] = cos_a_r
        pot = pot_cls(**fields)
        assert pot.a_r(t=u.Q(0, "Myr")) == u.Q(10, "")


class TestVogelsberger08TriaxialNFWPotential(
    AbstractSinglePotential_Test,
    # Parameters
    ParameterMMixin,
    ParameterRSMixin,
    ParameterShapeQ1Mixin,
    ShapeTransitionRadiusParameterMixin,
):
    """Test the `galax.potential.Vogelsberger08TriaxialNFWPotential` class."""

    HAS_GALA_COUNTERPART: ClassVar[bool] = False

    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.Vogelsberger08TriaxialNFWPotential]:
        return gp.Vogelsberger08TriaxialNFWPotential

    @pytest.fixture(scope="class")
    def fields_(
        self,
        field_m: u.Quantity,
        field_r_s: u.Quantity,
        field_q1: u.Quantity,
        field_a_r: u.Quantity,
        field_units: u.AbstractUnitSystem,
    ) -> dict[str, Any]:
        return {
            "m": field_m,
            "r_s": field_r_s,
            "q1": field_q1,
            "a_r": field_a_r,
            "units": field_units,
        }

    # ==========================================================================

    def test_potential(
        self, pot: gp.Vogelsberger08TriaxialNFWPotential, x: gt.QuSz3
    ) -> None:
        expect = u.Q(-1.91410199, unit="kpc2 / Myr2")
        assert jnp.isclose(pot.potential(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/vogelsberger08nfw", atol=1e-8
    )
    def test_gradient(
        self, pot: gp.Vogelsberger08TriaxialNFWPotential, x: gt.QuSz3
    ) -> None:
        return pot.gradient(x, t=0).ustrip(pot.units["acceleration"])

    def test_density(
        self, pot: gp.Vogelsberger08TriaxialNFWPotential, x: gt.QuSz3
    ) -> None:
        expect = u.Q(1.10157433e09, "solMass / kpc3")
        assert jnp.isclose(pot.density(x, t=0), expect, atol=u.Q(1e-8, expect.unit))

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/vogelsberger08nfw", atol=1e-8
    )
    def test_hessian(
        self, pot: gp.Vogelsberger08TriaxialNFWPotential, x: gt.QuSz3
    ) -> None:
        return pot.hessian(x, t=0).ustrip("1/Myr2")

    # ---------------------------------
    # Convenience methods

    @pytest.mark.array_compare(
        file_format="text", reference_dir="reference/vogelsberger08nfw", atol=1e-8
    )
    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: gt.QuSz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        return pot.tidal_tensor(x, t=0).ustrip("1/Myr2")


# ==============================================================================
# The module functions


def test_origin_is_finite_and_the_hessian_is_zero() -> None:
    """At ``xyz = 0`` the value and gradient are finite and the Hessian is zero.

    `safe_sqrt` floors the radius, so nothing is NaN, and the second derivative
    comes out 0 and not the NFW cusp.
    """
    v08 = gp.vogelsberger08triaxialnfw
    pot = gp.Vogelsberger08TriaxialNFWPotential(
        m=u.Q(1e12, "Msun"),
        r_s=u.Q(8.0, "kpc"),
        q1=1.1,
        a_r=u.Q(1.5, ""),
        units="galactic",
    )
    p, o = pot.params(0.0), jnp.zeros(3)

    assert jnp.isfinite(v08.potential(p, o))
    assert jnp.all(jnp.isfinite(v08.gradient(p, o)))
    assert jnp.all(v08.hessian(p, o) == 0.0)
    assert v08.laplacian(p, o) == 0.0


def test_q1_and_a_r_default_to_one() -> None:
    """Without ``q1`` and ``a_r`` the potential equals the one with both set to 1."""
    kw = {"m": u.Q(1e12, "Msun"), "r_s": u.Q(8.0, "kpc"), "units": "galactic"}
    default = gp.Vogelsberger08TriaxialNFWPotential(**kw)
    explicit = gp.Vogelsberger08TriaxialNFWPotential(
        q1=u.Q(1.0, ""), a_r=u.Q(1.0, ""), **kw
    )
    xyz = jnp.array([[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [30.0, 20.0, -10.0]])

    np.testing.assert_array_equal(
        default.potential(xyz, 0.0), explicit.potential(xyz, 0.0)
    )
    assert default.q1(0.0) == u.Q(1.0, "")
    assert default.a_r(0.0) == u.Q(1.0, "")


@pytest.mark.parametrize("a_r", [3.0, 0.8])
@pytest.mark.parametrize("xyz", [(4.0, -3.0, 5.0), (0.5, 1.0, -0.4)])
def test_potential_and_gradient_match_mpmath(a_r, xyz):
    """With ``a_r != 1`` and ``r_s != 1`` the potential and gradient match mpmath.

    The reference writes out ``r_tilde`` and the NFW potential independently.
    """
    q1, rs = 1.1, 2.0
    pot = gp.Vogelsberger08TriaxialNFWPotential(
        m=u.Q(1e12, "Msun"),
        r_s=u.Q(rs, "kpc"),
        q1=q1,
        a_r=u.Q(a_r, ""),
        units="galactic",
    )
    p = pot.params(0.0)
    gm = mp.mpf(float(p["G"])) * mp.mpf(float(p["m"]))

    def phi(x, y, z):
        q2sq = 3 - mp.mpf(q1) ** 2
        r_e = mp.sqrt(x**2 + y**2 / mp.mpf(q1) ** 2 + z**2 / q2sq)
        r_a = mp.mpf(a_r) * mp.mpf(rs)
        r_tilde = (r_a + mp.sqrt(x**2 + y**2 + z**2)) * r_e / (r_a + r_e)
        return -gm * mp.log(1 + r_tilde / mp.mpf(rs)) / r_tilde

    x = [mp.mpf(v) for v in xyz]
    want_grad = [
        mp.diff(phi, x, tuple(int(i == k) for i in range(3))) for k in range(3)
    ]
    v08 = gp.vogelsberger08triaxialnfw
    point = jnp.array(xyz)

    np.testing.assert_allclose(v08.potential(p, point), float(phi(*x)), rtol=1e-12)
    np.testing.assert_allclose(
        v08.gradient(p, point), [float(g) for g in want_grad], rtol=1e-11
    )
