from typing import Any, ClassVar

import jax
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
from .test_common import ParameterMMixin, ParameterRSMixin, mp_spherical_potential
from galax.potential import zhao


class AlphaParameterMixin(ParameterFieldMixin):
    """Test the alpha parameter."""

    @pytest.fixture(scope="class")
    def field_alpha(self) -> u.Quantity["dimensionless"]:
        return u.Quantity(0.9, "")

    # =====================================================

    def test_alpha_constant(self, pot_cls, fields):
        """Test the `alpha` parameter."""
        fields["alpha"] = u.Quantity(1.0, "")
        pot = pot_cls(**fields)
        assert pot.alpha(t=u.Quantity(0, "Myr")) == u.Quantity(1.0, "")

    def test_alpha_userfunc(self, pot_cls, fields):
        """Test the `alpha` parameter."""

        def cos_alpha(t: u.Quantity["time"]) -> ParametricQuantity[""]:
            return u.Quantity(0.5 * jnp.cos(t.ustrip("Myr")) ** 2 + 0.5, "")

        fields["alpha"] = cos_alpha
        pot = pot_cls(**fields)
        assert pot.alpha(t=u.Quantity(0, "Myr")) == u.Quantity(1.0, "")


class BetaParameterMixin(ParameterFieldMixin):
    """Test the beta parameter."""

    @pytest.fixture(scope="class")
    def field_beta(self) -> u.Quantity["dimensionless"]:
        return u.Quantity(4.31, "")

    # =====================================================

    def test_beta_constant(self, pot_cls, fields):
        """Test the `beta` parameter."""
        fields["beta"] = u.Quantity(3.5, "")
        pot = pot_cls(**fields)
        assert pot.beta(t=u.Quantity(0, "Myr")) == u.Quantity(3.5, "")

    def test_beta_userfunc(self, pot_cls, fields):
        """Test the `beta` parameter."""

        def cos_beta(t: u.Quantity["time"]) -> ParametricQuantity[""]:
            return u.Quantity(jnp.cos(t.ustrip("Myr")) + 4.2, "")

        fields["beta"] = cos_beta
        pot = pot_cls(**fields)
        assert pot.beta(t=u.Quantity(0, "Myr")) == u.Quantity(5.2, "")


class GammaParameterMixin(ParameterFieldMixin):
    """Test the gamma parameter."""

    @pytest.fixture(scope="class")
    def field_gamma(self) -> u.Quantity["dimensionless"]:
        return u.Quantity(1.2, "")

    # =====================================================

    def test_gamma_constant(self, pot_cls, fields):
        """Test the `gamma` parameter."""
        fields["gamma"] = u.Quantity(1.5, "")
        pot = pot_cls(**fields)
        assert pot.gamma(t=u.Quantity(0, "Myr")) == u.Quantity(1.5, "")

    def test_gamma_userfunc(self, pot_cls, fields):
        """Test the `gamma` parameter."""

        def cos_gamma(t: u.Quantity["time"]) -> ParametricQuantity[""]:
            return u.Quantity(0.5 * jnp.cos(t.ustrip("Myr")) + 1.5, "")

        fields["gamma"] = cos_gamma
        pot = pot_cls(**fields)
        assert pot.gamma(t=u.Quantity(0, "Myr")) == u.Quantity(2.0, "")


class TestZhaoPotential(
    AbstractSinglePotential_Test,
    # Parameters
    ParameterMMixin,
    ParameterRSMixin,
    AlphaParameterMixin,
    BetaParameterMixin,
    GammaParameterMixin,
):
    """Test the `galax.potential.ZhaoPotential` class."""

    HAS_GALA_COUNTERPART: ClassVar[bool] = False

    @pytest.fixture(scope="class")
    def pot_cls(self) -> type[gp.ZhaoPotential]:
        return gp.ZhaoPotential

    @pytest.fixture(scope="class")
    def fields_(
        self,
        field_m: u.Quantity,
        field_r_s: u.Quantity,
        field_alpha: u.Quantity,
        field_beta: u.Quantity,
        field_gamma: u.Quantity,
        field_units: u.AbstractUnitSystem,
    ) -> dict[str, Any]:
        return {
            "m": field_m,
            "r_s": field_r_s,
            "alpha": field_alpha,
            "beta": field_beta,
            "gamma": field_gamma,
            "units": field_units,
        }

    # ==========================================================================

    def test_potential(self, pot: gp.ZhaoPotential, x: gt.QuSz3) -> None:
        expect = u.Quantity(-2.83144346, unit="kpc2 / Myr2")
        assert jnp.isclose(
            pot.potential(x, t=0), expect, atol=u.Quantity(1e-8, expect.unit)
        )

    def test_gradient(self, pot: gp.ZhaoPotential, x: gt.QuSz3) -> None:
        expect = u.Quantity([0.1758548, 0.35170961, 0.52756441], "kpc / Myr2")
        got = pot.gradient(x, t=0)
        assert jnp.allclose(got, expect, atol=u.Quantity(1e-8, expect.unit))

    def test_density(self, pot: gp.ZhaoPotential, x: gt.QuSz3) -> None:
        expect = u.Quantity(8.93719599e08, "solMass / kpc3")
        assert jnp.isclose(
            pot.density(x, t=0), expect, atol=u.Quantity(1e-8, expect.unit)
        )

    def test_hessian(self, pot: gp.ZhaoPotential, x: gt.QuSz3) -> None:
        expect = u.Quantity(
            [
                [0.14178033, -0.06814894, -0.10222341],
                [-0.06814894, 0.03955692, -0.20444682],
                [-0.10222341, -0.20444682, -0.13081543],
            ],
            "1/Myr2",
        )
        assert jnp.allclose(
            pot.hessian(x, t=0), expect, atol=u.Quantity(1e-8, expect.unit)
        )

    # ---------------------------------
    # Convenience methods

    def test_tidal_tensor(self, pot: gp.AbstractPotential, x: gt.QuSz3) -> None:
        """Test the `AbstractPotential.tidal_tensor` method."""
        expect = u.Quantity(
            [
                [0.12493972, -0.06814894, -0.10222341],
                [-0.06814894, 0.02271631, -0.20444682],
                [-0.10222341, -0.20444682, -0.14765604],
            ],
            "1/Myr2",
        )
        assert jnp.allclose(
            pot.tidal_tensor(x, t=0), expect, atol=u.Quantity(1e-8, expect.unit)
        )


# ===================================================================
# Analytic derivatives
#
# `gradient`, `hessian` and `laplacian` are written analytically (Zhao Eqs. 15
# and 1) rather than by autodiff of `potential`, so check them against autodiff
# of the potential, over the special cases of the model's Table 1 list.

ABG = [
    (1.0, 4.0, 1.0),  # Hernquist
    (1.0, 4.0, 2.0),  # Jaffe (p0 = 0)
    (0.5, 5.0, 0.0),  # Plummer
    (1.0, 3.0, 1.0),  # NFW (q0 = 0, infinite mass)
    (0.9, 4.31, 1.2),  # generic
]
RADII = [0.05, 0.5, 1.0, 5.0, 50.0]


def _pot(abg: tuple[float, float, float]) -> gp.ZhaoPotential:
    alpha, beta, gamma = abg
    return gp.ZhaoPotential(
        m=u.Quantity(1e12, "Msun"),
        r_s=u.Quantity(8.0, "kpc"),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        units="galactic",
    )


def _xyz_at(r: float) -> jnp.ndarray:
    xyz = jnp.asarray([0.3, -0.5, 0.81])
    return xyz / jnp.linalg.norm(xyz) * r


@pytest.mark.parametrize("abg", ABG)
@pytest.mark.parametrize("r", RADII)
def test_analytic_gradient_matches_autodiff(abg, r: float) -> None:
    """The shell-theorem gradient must match `jax.grad` of the potential."""
    pot, xyz = _pot(abg), _xyz_at(r)
    got = pot.gradient(xyz, t=0)
    expect = jax.grad(lambda q: pot._potential(q, 0.0))(xyz)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expect), rtol=1e-8)


@pytest.mark.parametrize("abg", ABG)
@pytest.mark.parametrize("r", RADII)
def test_analytic_hessian_matches_autodiff(abg, r: float) -> None:
    """The analytic hessian must match `jax.hessian` of the potential."""
    pot, xyz = _pot(abg), _xyz_at(r)
    got = pot.hessian(xyz, t=0)
    expect = jax.hessian(lambda q: pot._potential(q, 0.0))(xyz)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expect), rtol=1e-6)


@pytest.mark.parametrize("abg", ABG)
@pytest.mark.parametrize("r", RADII)
def test_laplacian_is_poisson(abg, r: float) -> None:
    """Poisson's equation: the laplacian must be 4 pi G rho (Eq. 1)."""
    pot, xyz = _pot(abg), _xyz_at(r)
    lap = pot.laplacian(xyz, t=0)
    expect = 4 * jnp.pi * pot.constants["G"].value * pot.density(xyz, t=0)
    np.testing.assert_allclose(np.asarray(lap), np.asarray(expect), rtol=1e-10)


# ===================================================================
# `potential` against mpmath

CLEAN_ABG = [(1, 4, 1), (2, 5, 0), (1.5, 4.5, 1.2), (2, 4, 0.5), (0.5, 6, 1.5)]


@pytest.mark.parametrize("abg", CLEAN_ABG)
@pytest.mark.parametrize("x", [0.01, 0.3, 1.0, 3.0, 30.0, 1000.0])
def test_potential_matches_mpmath(abg, x: float) -> None:
    """Phi(r) from the quadrature of Eq. 1, normalised to ``m`` inside ``r_s``.

    The class fixtures compare the potential only at ``jnp.isclose``'s default
    rtol of 1e-5. The reference uses the density shape alone. 1e-10 relative.
    """
    alpha, beta, gamma = abg
    m, r_s, g = 1e11, 1.7, 1.3
    ref = mp_spherical_potential(
        lambda s: (
            (s / r_s) ** -gamma
            * (1 + (s / r_s) ** (1 / mp.mpf(alpha)))
            ** (-(beta - gamma) * mp.mpf(alpha))
        ),
        r_s,
        m,
        g,
        x * r_s,
        r_norm=r_s,
    )
    p = {"G": g, "m": m, "r_s": r_s, "alpha": alpha, "beta": beta, "gamma": gamma}
    np.testing.assert_allclose(zhao.potential(p, x * r_s), ref, rtol=1e-10)


# ===================================================================
# Large alpha and beta: the enclosed mass, potential and gradient

LARGE_ABG = [(2.0, 9.0, 0.0), (5.0, 10.0, 0.0), (4.0, 10.0, 0.0)]


@pytest.mark.parametrize("abg", LARGE_ABG)
@pytest.mark.parametrize("x", [0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0, 300.0])
def test_large_alpha_beta_matches_mpmath(abg, x: float) -> None:
    r"""$M(<r)$, $\\Phi$ and $d\\Phi/dr$ at large $\\alpha$ and $\\beta$.

    $a = \\alpha(3-\\gamma)$ up to 15 and $b = \\alpha(\\beta-3)$ up to 35, where
    the incomplete beta function's alternating series lose digits, worst just
    inside $r_s$: before `incomplete_beta_zw` used `spexial.incomplete_beta`
    there the potential was off by up to 0.2 at (5, 10, 0), the mass and the
    gradient by 2e-4. References are quadratures of Eq. 1. Measured error
    <= 6e-15, a margin of 160 at rtol 1e-12.
    """
    alpha, beta, gamma = abg
    m, r_s, g = 1e11, 1.7, 1.3
    al, be, ga = mp.mpf(alpha), mp.mpf(beta), mp.mpf(gamma)
    r = x * r_s

    def shape(s):
        return (s / r_s) ** -ga * (1 + (s / r_s) ** (1 / al)) ** (-(be - ga) * al)

    def mass(a):
        return (
            4
            * mp.pi
            * mp.quad(lambda s: s**2 * shape(s), [0, 1e-6 * r_s, 1e-3 * r_s, a])
        )

    m_r = m * mass(mp.mpf(r)) / mass(mp.mpf(r_s))
    phi = mp_spherical_potential(shape, r_s, m, g, r, r_norm=r_s)
    p = {"G": g, "m": m, "r_s": r_s, "alpha": alpha, "beta": beta, "gamma": gamma}
    np.testing.assert_allclose(zhao.mass_enclosed(p, r), float(m_r), rtol=1e-12)
    np.testing.assert_allclose(zhao.potential(p, r), phi, rtol=1e-12)
    expect = float(g * m_r / mp.mpf(r) ** 2)
    np.testing.assert_allclose(zhao.dpotential_dr(p, r), expect, rtol=1e-12)
    np.testing.assert_allclose(
        jax.grad(zhao.potential, argnums=1)(p, r), expect, rtol=1e-12
    )


@pytest.mark.parametrize("abg", LARGE_ABG)
def test_large_alpha_beta_float32(abg) -> None:
    r"""float32 potential and its gradient track float64, at large $\\alpha$, $\\beta$.

    Measured relative difference <= 3e-6, asserted at 2e-5; all finite.
    """
    r = np.geomspace(0.05, 200.0, 40)
    p = {
        "G": 1.0,
        "m": 1.0,
        "r_s": 1.0,
        "alpha": abg[0],
        "beta": abg[1],
        "gamma": abg[2],
    }
    p32 = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in p.items()}
    p64 = {k: jnp.asarray(v) for k, v in p.items()}
    grad = jax.vmap(jax.grad(zhao.potential, argnums=1), in_axes=(None, 0))
    for f in (zhao.potential, grad):
        got = f(p32, jnp.asarray(r, dtype=jnp.float32))
        assert got.dtype == jnp.float32
        np.testing.assert_allclose(got, f(p64, jnp.asarray(r)), rtol=2e-5)


# ===================================================================
# `from_m_tot`

FINITE_MASS_ABG = [
    (1.0, 4.0, 1.0),  # Hernquist
    (0.5, 5.0, 0.0),  # Plummer
    (0.9, 4.31, 1.2),
    (2.0, 3.5, 0.5),
    (4.0, 3.5, 1.0),  # large alpha: B(8, 2)
    (4.0, 10.0, 1.0),  # large alpha and q0
    (5.0, 10.0, 0.0),
]


@pytest.mark.parametrize("abg", FINITE_MASS_ABG)
def test_from_m_tot_matches_mpmath(abg) -> None:
    """``from_m_tot`` gives ``M(inf) = m_tot``, by mpmath quadrature of Eq. 1.

    With ``s(u) = u^-gamma (1 + u^(1/alpha))^(-(beta - gamma) alpha)`` and
    ``I(a, b) = int_a^b 4 pi u^2 s(u) du``, ``m = M(<r_s)`` must be
    ``m_tot I(0, 1) / I(0, inf)``, and the density's own normalisation
    ``rho_s = rho(r_s) / s(1)`` must give ``rho_s r_s^3 I(0, inf) = m_tot``.
    Measured error <= 1.5e-15, a margin of 700 at rtol 1e-12.
    """
    alpha, beta, gamma = abg
    m_tot, r_s = 1e12, 8.0
    pot = gp.ZhaoPotential.from_m_tot(
        m_tot=u.Quantity(m_tot, "Msun"),
        r_s=u.Quantity(r_s, "kpc"),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        units="galactic",
    )
    p = pot.params(0.0)

    a, b, g = mp.mpf(alpha), mp.mpf(beta), mp.mpf(gamma)

    def shape(x):
        return x**-g * (1 + x ** (1 / a)) ** (-(b - g) * a)

    def dm(x):
        return 4 * mp.pi * x**2 * shape(x)

    inner = mp.quad(dm, [0, 1])
    total = inner + mp.quad(dm, [1, mp.inf])
    np.testing.assert_allclose(p["m"], float(m_tot * inner / total), rtol=1e-12)

    rho_s = mp.mpf(float(zhao.density(p, r_s))) / shape(mp.mpf(1))
    m_inf = float(rho_s * mp.mpf(r_s) ** 3 * total)
    np.testing.assert_allclose(m_inf, m_tot, rtol=1e-12)
