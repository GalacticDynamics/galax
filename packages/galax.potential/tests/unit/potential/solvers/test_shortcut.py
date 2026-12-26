"""Tests for the ``solve(DensityOf(p), Newtonian solver) -> p`` shortcut.

A potential is registered with `galax.potential.solvers.is_poisson_solution`
only once it is shown to be the Newtonian potential of its own density, with
Phi -> 0 far away. That is checked here against Newton's shell theorem,

    Phi(r) = -G M(<r) / r - 4 pi G int_r^inf rho(r') r' dr',

integrated independently of the potential's closed form.
"""

import equinox as eqx
import jax
import numpy as np
import pytest

import unxt as u

import galax.potential as gp
from galax.potential._src.base import default_constants

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5.0, "kpc")
SOLVER = gp.solvers.EllipsoidalQuadrature()

# (potential, its density class). Lengths avoid 1 kpc.
REGISTERED = [
    (gp.BurkertPotential(m=M, r_s=RS, units=G), gp.BurkertDensity),
    (gp.GaussianPotential(m_tot=M, r_s=RS, units=G), gp.GaussianDensity),
    (gp.HernquistPotential(m_tot=M, r_s=RS, units=G), gp.HernquistDensity),
    (gp.IsochronePotential(m_tot=M, r_s=RS, units=G), gp.IsochroneDensity),
    (gp.JaffePotential(m_tot=M, r_s=RS, units=G), gp.JaffeDensity),
    (gp.NFWPotential(m=M, r_s=RS, units=G), gp.NFWDensity),
    (gp.gNFWPotential(m=M, r_s=RS, gamma=0.5, units=G), gp.gNFWDensity),
    (
        gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20.0, "kpc"), units=G),
        gp.HardCutoffNFWDensity,
    ),
    (gp.PlummerPotential(m_tot=M, r_s=RS, units=G), gp.PlummerDensity),
    (
        gp.PowerLawCutoffPotential(m_tot=M, alpha=1.5, r_c=RS, units=G),
        gp.PowerLawCutoffDensity,
    ),
    (
        gp.StoneOstriker15Potential(m_tot=M, r_c=u.Q(1.5, "kpc"), r_h=RS, units=G),
        gp.CoredTruncatedIsothermalDensity,
    ),
]


def _ids(x: object) -> str:
    return type(x[0] if isinstance(x, tuple) else x).__name__


def _shell_potential(pot: gp.AbstractPotential, r: float) -> float:
    """Phi(r) by the shell theorem, from the potential's density alone.

    Gauss-Legendre in ln r', 24 nodes on each panel between breakpoints at
    every power of 10 from 1e-12 to 1e12 kpc, at ``r`` and at the scale radii,
    so that a kink (the cutoff of the hard-cutoff NFW) falls on an edge. Below
    1e-12 kpc the mass of every density here is below 1e-12 of the total, and
    beyond 1e12 kpc the tail is below 2e-10 of Phi(r), set by the r^-3 tails of
    NFW and gNFW at 500 kpc.
    """
    edges = {10.0**k for k in range(-12, 13)} | {r, 1.5, 5.0, 20.0}
    edges = np.asarray(sorted(edges))
    x, w = np.polynomial.legendre.leggauss(24)
    lo, hi = np.log(edges[:-1])[:, None], np.log(edges[1:])[:, None]
    lnr = (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel()
    wts = (0.5 * (hi - lo) * w).ravel()
    rr = np.exp(lnr)
    xyz = np.stack([rr, np.zeros_like(rr), np.zeros_like(rr)], axis=-1)
    rho = np.asarray(pot.density(jax.numpy.asarray(xyz), 0.0))
    Gval = float(u.ustrip("kpc3/(Msun Myr2)", pot.constants["G"]))
    inner = np.sum(np.where(rr < r, wts * rho * rr**3, 0.0)) / r  # dr = r dln r
    outer = np.sum(np.where(rr >= r, wts * rho * rr**2, 0.0))
    return -4 * np.pi * Gval * (inner + outer)


@pytest.mark.parametrize("pair", REGISTERED, ids=_ids)
def test_registered_is_the_poisson_solution(pair: tuple) -> None:
    """Each registered potential equals its shell-theorem potential, Phi -> 0.

    A constant offset c in the closed form would show here as a relative error
    of c / Phi at 100 scale radii. The bound covers the quadrature above and
    the densities' own rounding, with a 5x margin over a dense sample.
    """
    pot, _ = pair
    assert gp.solvers.is_poisson_solution(pot)
    for r in (0.05, 0.5, 5.0, 50.0, 500.0):
        expected = _shell_potential(pot, r)
        got = float(u.ustrip("kpc2/Myr2", pot.potential(u.Q([r, 0, 0], "kpc"), 0.0)))
        np.testing.assert_allclose(got, expected, rtol=1e-9)


@pytest.mark.parametrize("pair", REGISTERED, ids=_ids)
def test_shortcut_returns_the_potential(pair: tuple) -> None:
    """A Newtonian solve of the density of a registered potential is it."""
    pot, _ = pair
    assert eqx.tree_equal(gp.solve(gp.DensityOf(pot), SOLVER), pot)


def test_shortcut_under_jit() -> None:
    """The shortcut reads no values, so it works on a traced potential."""
    pot = REGISTERED[2][0]
    x = u.Q([8.0, 3.0, 2.0], "kpc")
    phi = jax.jit(lambda p: gp.solve(gp.DensityOf(p), SOLVER).potential(x, 0.0))
    assert phi(pot) == pot.potential(x, 0.0)


def test_shortcut_takes_the_constants() -> None:
    """Another G gives the potential with that G, and so for every part of a sum."""
    hern = REGISTERED[2][0]
    unit = "kpc3 / (Msun Myr2)"
    twice = {"G": u.Q(2 * u.ustrip(unit, default_constants["G"]), unit)}
    x = u.Q([8.0, 3.0, 2.0], "kpc")
    out = gp.solve(gp.DensityOf(hern), SOLVER, constants=twice)
    np.testing.assert_allclose(
        u.ustrip("kpc2/Myr2", out.potential(x, 0.0)),
        2 * u.ustrip("kpc2/Myr2", hern.potential(x, 0.0)),
        rtol=1e-15,
    )
    # A part with its own G gets the solve's G, as its density does not use G.
    odd = gp.HernquistPotential(m_tot=M, r_s=RS, units=G, constants=twice)
    pot = gp.CompositePotential(a=odd, b=REGISTERED[5][0])
    out = gp.solve(gp.DensityOf(pot), SOLVER)
    assert eqx.tree_equal(out, gp.CompositePotential(a=hern, b=REGISTERED[5][0]))


def test_shortcut_for_a_composite() -> None:
    """A sum is a Poisson solution when every part is."""
    pot = gp.CompositePotential(a=REGISTERED[2][0], b=REGISTERED[5][0])
    assert eqx.tree_equal(gp.solve(gp.DensityOf(pot), SOLVER), pot)
    mixed = gp.CompositePotential(
        a=REGISTERED[2][0],
        b=gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G),
    )
    assert not gp.solvers.is_poisson_solution(mixed)


class _NotNewton(gp.solvers.AbstractLinearForceLaw):
    """A stand-in for a law other than Newton's."""


@pytest.mark.parametrize(
    ("pot", "solver", "constants"),
    [
        # A law other than Newton's gives a different potential.
        (REGISTERED[2][0], gp.solvers.EllipsoidalQuadrature(law=_NotNewton()), None),
        # Not registered.
        (
            gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G),
            SOLVER,
            None,
        ),
        (gp.KeplerPotential(m_tot=M, units=G), SOLVER, None),
        # Not every Zhao potential goes to 0 far away, and the rule reads the type.
        (
            gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
            SOLVER,
            None,
        ),
        (
            gp.MultipolePotential(
                m_tot=M,
                r_s=RS,
                l_max=1,
                ISlm=np.zeros((2, 2)),
                ITlm=np.zeros((2, 2)),
                OSlm=np.zeros((2, 2)),
                OTlm=np.zeros((2, 2)),
                units=G,
            ),
            SOLVER,
            None,
        ),
    ],
    ids=["law", "logarithmic", "kepler", "zhao", "multipole"],
)
def test_shortcut_does_not_fire(pot: object, solver: object, constants: object) -> None:
    """Otherwise the solve runs, and with no rule for a bare `DensityOf` it raises."""
    kw = {} if constants is None else {"constants": constants}
    with pytest.raises(NotImplementedError, match="No rule solves a DensityOf"):
        gp.solve(gp.DensityOf(pot), solver, **kw)


def test_stretched_density_of_a_potential_is_solved() -> None:
    """The shortcut is for `DensityOf` itself; a stretch of it is solved."""
    pot = REGISTERED[2][0]
    src = gp.TransformedDensity(gp.DensityOf(pot), gp.ops.ZStretch(1.0))
    out = gp.solve(src, SOLVER)
    assert isinstance(out, gp.SolvedPotential)
    assert out.source is src
