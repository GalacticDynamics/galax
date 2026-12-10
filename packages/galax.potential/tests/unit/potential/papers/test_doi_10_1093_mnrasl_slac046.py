"""Tests for `galax.potential.papers.doi_10_1093_mnrasl_slac046`."""

import functools as ft

from typing import Any

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.builtin.bars import (
    _cut_bar_log_density,
    _x_shaped_log_density,
)
from galax.potential.papers._doi_10_1093_mnrasl_slac046 import (
    _BAR_1,
    _BAR_2,
    _LONG_BAR,
    _M_TOT,
)

G = 4.498502151469554e-12  # kpc^3 / (Msun Myr^2)
T = u.Q(0.0, "Gyr")
M_TOT = _M_TOT.ustrip("Msun")
FN = gp.papers.doi_10_1093_mnrasl_slac046
COARSE = {"l_max": 4, "n_r": 32, "n_theta": 24, "n_phi": 24, "units": "galactic"}


def _bare(p: dict[str, Any]) -> dict[str, Any]:
    """Return a Table 1 dict as bare numbers, in kpc and Msun / kpc3."""
    return {
        k: float(v.ustrip(v.unit)) if isinstance(v, u.Quantity) else v
        for k, v in p.items()
    }


P1, P2, P3 = _bare(_BAR_1), _bare(_BAR_2), _bare(_LONG_BAR)

# Sormani et al. (2022) Table 1, as printed (density in 1e10 Msun / kpc^3). The
# paper writes the cut radii as R_out and R_in.
TABLE_1 = (
    (
        P1,
        {
            "rho0": 0.316,
            "x0": 0.490,
            "y0": 0.392,
            "z0": 0.229,
            "c_par": 1.991,
            "c_perp": 2.232,
            "m_sech": 0.873,
            "alpha": 0.626,
            "n": 1.940,
            "c": 1.342,
            "x_c": 0.751,
            "y_c": 0.469,
            "r_cut": 4.370,
        },
    ),
    (
        P2,
        {
            "rho0": 0.050,
            "x0": 5.364,
            "y0": 0.959,
            "z0": 0.611,
            "n": 3.051,
            "c_perp": 0.970,
            "r_out": 3.190,
            "r_in": 0.558,
            "n_out": 16.731,
            "n_in": 3.196,
        },
    ),
    (
        P3,
        {
            "rho0": 1743.049,
            "x0": 0.478,
            "y0": 0.267,
            "z0": 0.252,
            "n": 0.980,
            "c_perp": 1.879,
            "r_out": 2.204,
            "r_in": 7.607,
            "n_out": -27.291,
            "n_in": 1.630,
        },
    ),
)


def _components(xyz: jax.Array) -> jax.Array:
    """Return the three analytic densities at ``xyz``, in Msun / kpc3."""
    return jnp.stack(
        [
            jnp.exp(_x_shaped_log_density(P1, xyz, None)),
            jnp.exp(_cut_bar_log_density(P2, xyz, None)),
            jnp.exp(_cut_bar_log_density(P3, xyz, None)),
        ]
    )


def _density(xyz: jax.Array) -> jax.Array:
    return jnp.sum(_components(xyz), axis=0)


@pytest.fixture(scope="module")
def bar() -> gp.CompositePotential:
    return FN(units="galactic")


@ft.cache
def _octant_integrals() -> tuple[np.ndarray, np.ndarray]:
    """Masses and ``int rho (x^2 - y^2) dV`` per component, midpoint rule."""
    h = 0.05
    g = np.arange(h / 2, 12, h)
    x, y = np.meshgrid(g, g, indexing="ij")
    f = jax.jit(_components)
    mass, d = np.zeros(3), np.zeros(3)
    for z in np.arange(h / 2, 4, h):
        rho = np.asarray(f(jnp.stack([x, y, jnp.full_like(x, z)], -1)))
        mass += 8 * h**3 * rho.sum(axis=(1, 2))
        d += 8 * h**3 * (rho * (x**2 - y**2)).sum(axis=(1, 2))
    return mass, d


# ============================================================================
# The density


def test_parameters_round_to_table_1() -> None:
    for params, table in TABLE_1:
        assert params.keys() == table.keys()
        for name, printed in table.items():
            value = params[name] / (1e10 if name == "rho0" else 1)
            assert round(value, 3) == printed, name


def test_component_masses() -> None:
    """Sormani et al. (2022) Sect. 3: 1.28, 0.33 and 0.22 x 1e10 Msun."""
    mass, _ = _octant_integrals()
    assert tuple(np.round(mass / 1e10, 2)) == (1.28, 0.33, 0.22)
    assert np.isclose(mass.sum(), M_TOT, rtol=5e-5)


# The three components' densities, from the authors' own implementation
# (Agama's ``py/example_mw_bar_potential.py``, ``makeXBar`` and ``makeLongBar``),
# at points off the symmetry planes, in Msun / kpc3.
AGAMA_POINTS = (
    (0.3, 0.2, 0.1),
    (1.0, 0.5, 0.3),
    (2.5, 0.6, 0.2),
    (6.0, 0.4, 0.15),
    (4.0, 1.5, 0.5),
    (9.0, 1.0, 0.3),
)
AGAMA_DENSITY = (
    (
        4080035753.832314,
        614132477.7351904,
        60071918.51258449,
        125260.9817336202,
        2517656.609070678,
        240.9527503580759,
    ),
    (8306174.613504338, 243645586.0662637, 106572954.3944706, 0.0, 0.0, 0.0),
    (
        0.0,
        0.0,
        104337150.0856625,
        16743825.9619654,
        5287120.662216613,
        31458.79830197311,
    ),
)


def test_density_matches_agama() -> None:
    """Each component against the authors' implementation, pointwise."""
    got = np.asarray(_components(jnp.asarray(AGAMA_POINTS)))
    # The atol is far below every density that matters; it covers the entries
    # that Agama underflows to 0.
    assert np.allclose(got, np.asarray(AGAMA_DENSITY), rtol=1e-10, atol=1e-3)


def test_density_is_finite_everywhere() -> None:
    """On the axes, at the origin, and far away, where the cutoffs overflow."""
    xyz = jnp.asarray(
        [[0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [1e8, 0, 0], [0, 0, 1e8]],
        dtype=float,
    )
    rho = _density(xyz)
    assert jnp.all(jnp.isfinite(rho))
    assert jnp.all(rho[-2:] == 0)


# ============================================================================
# The potential


def test_total_mass(bar: gp.CompositePotential) -> None:
    """The monopole far away carries the model's mass."""
    r = 1e3
    phi = bar.potential(u.Q([r, 0.0, 0.0], "kpc"), T).ustrip("kpc2/Myr2")
    assert jnp.isclose(-phi * r / G, M_TOT, rtol=3e-4)


# Points in the X-shaped bar, off its symmetry planes. In the thin long bar
# (R ~ 3-5 kpc, |z| < 0.5 kpc) the truncated series rings and the Laplacian is
# off by tens of percent at these l_max; see the function's notes.
POISSON = [
    ((0.2, 0.1, 0.1), 1e-4),
    ((1.0, 0.5, 0.3), 1e-4),
    ((2.0, 0.5, 0.2), 5e-3),
    ((1.5, 1.5, 1.0), 2e-2),
]


@pytest.mark.parametrize(("xyz", "rtol"), POISSON)
def test_poisson(
    bar: gp.CompositePotential, xyz: tuple[float, ...], rtol: float
) -> None:
    """The Laplacian of the potential is 4 pi G rho of the analytic density."""
    q = jnp.asarray(xyz)
    lap = bar.laplacian(u.Q(q, "kpc"), T).ustrip("1/Myr2")
    assert jnp.isclose(lap, 4 * jnp.pi * G * _density(q), rtol=rtol)


def test_poisson_outside_the_bar(bar: gp.CompositePotential) -> None:
    """Where the density is negligible the potential is harmonic."""
    q = u.Q([[10.0, 0.0, 3.0], [0.0, 12.0, 2.0], [7.0, 7.0, 5.0]], "kpc")
    lap = bar.laplacian(q, T).ustrip("1/Myr2")
    # The scale: 4 pi G rho at the centre of the bar.
    scale = 4 * jnp.pi * G * _density(jnp.zeros(3))
    assert jnp.all(jnp.abs(lap) < 1e-6 * scale)


# Points in the thin long bar.
LONG_BAR = ((3.9, 0.4, 0.2), (3.0, 0.0, 0.3), (4.5, 0.5, 0.1), (2.5, 0.3, 0.4))


@ft.cache
def _direct_force() -> np.ndarray:
    """Return the force at `LONG_BAR` by direct summation of the density.

    Midpoint rule on a 0.05 kpc grid, skipping the cell at the point itself.
    The skipped cell makes this reference unreliable at points that sit off a
    cell centre, where it can be off by several percent. The four points used
    here are all at cell centres, and it agrees with a finer grid there to
    about 1e-3.
    """
    h = 0.05
    g = jnp.arange(-200, 201) * h
    x, y = jnp.meshgrid(g, g, indexing="ij")
    pts = jnp.asarray(LONG_BAR)

    @jax.jit
    def slab(z: jax.Array) -> jax.Array:
        xyz = jnp.stack([x, y, jnp.full_like(x, z)], -1)
        rho = _density(xyz)
        d = xyz[None] - pts[:, None, None, :]
        r2 = jnp.sum(d * d, -1)
        w = jnp.where(r2 > (h / 4) ** 2, rho / r2**1.5, 0)
        return jnp.sum(w[..., None] * d, axis=(1, 2))

    acc = sum(np.asarray(slab(z)) for z in np.arange(-60, 61) * h)
    return G * h**3 * acc


def test_force_in_the_long_bar(bar: gp.CompositePotential) -> None:
    """The force against direct summation, as the function's docstring states."""
    ref = _direct_force()
    got = -np.asarray(bar.gradient(u.Q(LONG_BAR, "kpc"), T).ustrip("kpc/Myr2"))
    norm = np.linalg.norm(ref, axis=1)
    err = got - ref
    assert np.all(np.linalg.norm(err[:, :2], axis=1) < 1e-2 * norm)
    assert np.all(np.linalg.norm(err, axis=1) < 6e-2 * norm)


@pytest.mark.parametrize(("r", "rtol"), [(20.0, 3e-2), (50.0, 5e-3), (300.0, 1e-3)])
def test_far_field_quadrupole(
    bar: gp.CompositePotential, r: float, rtol: float
) -> None:
    r"""Beyond the bar the m = 2 part falls as :math:`r^{-3}`.

    It is :math:`-(3/4) G D \sin^2\theta\cos 2\phi / r^3`, so
    :math:`\Phi(r, 0, 0) - \Phi(0, r, 0) = -(3/2) G D / r^3`, up to the
    :math:`l \geq 4` terms, which fall as :math:`r^{-5}`. The last radius is
    past the grid, on the fitted power-law continuation.
    """
    _, d = _octant_integrals()
    q = u.Q([[r, 0.0, 0.0], [0.0, r, 0.0]], "kpc")
    phi = bar.potential(q, T).ustrip("kpc2/Myr2")
    assert jnp.isclose(phi[0] - phi[1], -1.5 * G * d.sum() / r**3, rtol=rtol, atol=0)


def test_m_tot_rescales() -> None:
    # The last point is past the grid, on the power-law continuation.
    q = u.Q([[3.0, 1.0, 0.2], [20.0, 5.0, 1.0], [300.0, 0.0, 0.0]], "kpc")
    bar, heavy = FN(**COARSE), FN(u.Q(2 * M_TOT, "Msun"), **COARSE)
    acc, acc2 = (p.gradient(q, T).ustrip("kpc/Myr2") for p in (bar, heavy))
    assert jnp.allclose(acc2, 2 * acc, rtol=1e-10, atol=0)


def test_jit_and_grad() -> None:
    """``m_tot`` can be a traced argument, and the potential is linear in it."""
    xyz = jnp.asarray([2.0, 1.0, 0.3])

    @jax.jit
    def phi(m: jax.Array) -> jax.Array:
        pot = FN(u.Q(m, "Msun"), **COARSE)
        return pot.potential(u.Q(xyz, "kpc"), T).ustrip("kpc2/Myr2")

    assert jnp.isclose(jax.grad(phi)(M_TOT), phi(M_TOT) / M_TOT, rtol=1e-8, atol=0)
