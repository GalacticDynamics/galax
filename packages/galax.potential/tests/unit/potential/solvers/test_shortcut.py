"""Tests for the known solutions: a Newtonian solve that returns a potential class.

``solve(DensityOf(p), solver)`` returns ``p``, and ``solve(rho, solver)`` for a
density class paired with a potential class returns that class;
`galax.potential.density_of` goes back. A potential is paired with a density
class, and so accepted by `galax.potential.solvers.is_poisson_solution`, only
once it is shown to be the Newtonian potential of that density, with Phi -> 0
far away. That is checked here against Newton's shell theorem,

    Phi(r) = -G M(<r) / r - 4 pi G int_r^inf rho(r') r' dr',

integrated independently of the potential's closed form.
"""

import equinox as eqx
import jax
import numpy as np
import plum
import pytest

import unxt as u

import galax.potential as gp
from galax.potential._src.base import default_constants
from galax.potential._src.density import _DENSITY_CLASSES

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5.0, "kpc")
SOLVER = gp.solvers.EllipsoidalQuadrature()

# Lengths avoid 1 kpc.
REGISTERED = [
    gp.BurkertPotential(m=M, r_s=RS, units=G),
    gp.GaussianPotential(m_tot=M, r_s=RS, units=G),
    gp.HernquistPotential(m_tot=M, r_s=RS, units=G),
    gp.IsochronePotential(m_tot=M, r_s=RS, units=G),
    gp.JaffePotential(m_tot=M, r_s=RS, units=G),
    gp.NFWPotential(m=M, r_s=RS, units=G),
    gp.gNFWPotential(m=M, r_s=RS, gamma=0.5, units=G),
    gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20.0, "kpc"), units=G),
    gp.PlummerPotential(m_tot=M, r_s=RS, units=G),
    gp.PowerLawCutoffPotential(m_tot=M, alpha=1.5, r_c=RS, units=G),
    gp.StoneOstriker15Potential(m_tot=M, r_c=u.Q(1.5, "kpc"), r_h=RS, units=G),
]


def _ids(x: object) -> str:
    return type(x).__name__


def _shell_potential(pot: gp.AbstractPotential, r: float) -> float:
    """Phi(r) by the shell theorem, from the potential's density alone.

    Gauss-Legendre in ln r', 24 nodes on each panel between breakpoints at
    every power of 10 from 1e-12 to 1e12 kpc, at ``r``, at the scale radii and
    at the hard-cutoff NFW's r_t, so that its kink falls on an edge. Below
    1e-12 kpc the mass of every density here is below 1e-12 of its mass
    parameter, and beyond 1e12 kpc the tail is below 2e-10 of Phi(r), set by
    the r^-3 tails of NFW, gNFW and Burkert at 500 kpc.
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


def test_registered_is_the_pairing_table() -> None:
    """Every pair in the table is checked below, and nothing else."""
    pairs = {type(p): type(gp.density_of(p)) for p in REGISTERED}
    assert pairs == _DENSITY_CLASSES


@pytest.mark.parametrize("pot", REGISTERED, ids=_ids)
def test_registered_is_the_poisson_solution(pot: gp.AbstractPotential) -> None:
    """Each registered potential equals its shell-theorem potential, Phi -> 0.

    A constant offset c in the closed form would show here as a relative error
    of c / Phi at 100 scale radii. The bound covers the quadrature above and
    the densities' own rounding, with a 5x margin over a dense sample. Its
    density does not depend on G: with twice G it is the same, to rounding.
    """
    assert gp.solvers.is_poisson_solution(pot)
    unit = "kpc3/(Msun Myr2)"
    twice = {"G": u.Q(2 * u.ustrip(unit, default_constants["G"]), unit)}
    xyz = u.Q([[r, 0.0, 0.0] for r in (0.05, 0.5, 5.0, 15.0, 50.0)], "kpc")
    other = eqx.tree_at(lambda p: p.constants, pot, twice)
    np.testing.assert_allclose(
        u.ustrip("Msun/kpc3", other.density(xyz, 0.0)),
        u.ustrip("Msun/kpc3", pot.density(xyz, 0.0)),
        rtol=1e-14,
    )
    for r in (0.05, 0.5, 5.0, 50.0, 500.0):
        expected = _shell_potential(pot, r)
        got = float(u.ustrip("kpc2/Myr2", pot.potential(u.Q([r, 0, 0], "kpc"), 0.0)))
        np.testing.assert_allclose(got, expected, rtol=1e-9)


@pytest.mark.parametrize("pot", REGISTERED, ids=_ids)
def test_shortcut_returns_the_potential(pot: gp.AbstractPotential) -> None:
    """A Newtonian solve of the density of a registered potential is it."""
    assert eqx.tree_equal(gp.solve(gp.DensityOf(pot), SOLVER), pot)


def test_shortcut_under_jit() -> None:
    """The shortcut reads no values, so it works on a traced potential."""
    pot = REGISTERED[2]
    x = u.Q([8.0, 3.0, 2.0], "kpc")
    phi = jax.jit(lambda p: gp.solve(gp.DensityOf(p), SOLVER).potential(x, 0.0))
    assert phi(pot) == pot.potential(x, 0.0)


def test_shortcut_takes_the_constants() -> None:
    """Another G gives the potential with that G, and so for every part of a sum."""
    hern = REGISTERED[2]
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
    pot = gp.CompositePotential(a=odd, b=REGISTERED[5])
    out = gp.solve(gp.DensityOf(pot), SOLVER)
    assert eqx.tree_equal(out, gp.CompositePotential(a=hern, b=REGISTERED[5]))


class _NotNewton(gp.solvers.AbstractLinearForceLaw):
    """A stand-in for a law other than Newton's."""


@pytest.mark.parametrize(
    ("pot", "solver"),
    [
        # Not registered.
        (
            gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G),
            SOLVER,
        ),
        (gp.KeplerPotential(m_tot=M, units=G), SOLVER),
        # A sum with a part that is not registered.
        (
            gp.CompositePotential(
                a=REGISTERED[2],
                b=gp.LogarithmicPotential(
                    v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G
                ),
            ),
            SOLVER,
        ),
        # Not every Zhao potential goes to 0 far away, and the rule reads the type.
        (
            gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
            SOLVER,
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
        ),
    ],
    ids=["logarithmic", "kepler", "mixed", "zhao", "multipole"],
)
def test_shortcut_does_not_fire(pot: object, solver: object) -> None:
    """Otherwise the solve runs, and with no rule for a bare `DensityOf` it raises."""
    with pytest.raises(NotImplementedError, match="No rule solves a DensityOf"):
        gp.solve(gp.DensityOf(pot), solver)


def test_stretched_density_of_a_potential_is_solved() -> None:
    """The shortcut is for `DensityOf` itself; a stretch of it is solved."""
    pot = REGISTERED[2]
    src = gp.TransformedDensity(gp.DensityOf(pot), gp.ops.ZStretch(1.0))
    out = gp.solve(src, SOLVER)
    assert isinstance(out, gp.SolvedPotential)
    assert out.source is src


@pytest.mark.parametrize("pot", REGISTERED, ids=_ids)
def test_density_class_round_trip(pot: gp.AbstractPotential) -> None:
    """`density_of` gives the paired density class, and its solve the potential.

    The density class has the potential's density, so that the table cannot
    pair a potential with another density that has the same parameter names.
    """
    rho = gp.density_of(pot)
    assert isinstance(rho, gp.AbstractSingleDensity)
    assert eqx.tree_equal(gp.solve(rho, SOLVER), pot)
    xyz, t = (
        u.Q([[0.5, 0.2, 0.1], [3.0, 1.0, 2.0], [40.0, 0.0, 9.0]], "kpc"),
        u.Q(0, "Gyr"),
    )
    np.testing.assert_allclose(
        rho.density(xyz, t).value, pot.density(xyz, t).value, rtol=1e-12
    )


class _Subclass(gp.HernquistPotential):
    """A user subclass, which may change the potential."""


def test_a_subclass_is_not_paired() -> None:
    """The pairing reads the exact type, so a subclass gets `DensityOf`."""
    pot = _Subclass(m_tot=M, r_s=RS, units=G)
    assert not gp.solvers.is_poisson_solution(pot)
    assert type(gp.density_of(pot)) is gp.DensityOf


class _OtherSolver(gp.solvers.AbstractPotentialSolver):
    pass


# What the other solver's own rule returns, whatever the density.
_OTHER = gp.KeplerPotential(m_tot=M, units=G)


@gp.solve.dispatch
def _solve_other(
    source: gp.AbstractDensity,
    solver: _OtherSolver,
    law: gp.solvers.Newtonian = gp.solvers.Newtonian(),  # noqa: B008
    /,
    **kw: object,
) -> gp.AbstractPotential:
    return _OTHER


def test_shortcut_with_another_solver() -> None:
    """A solver's own rule for any density is not ambiguous with the shortcut.

    The shortcut still returns a paired potential; other densities reach the
    solver's rule.
    """
    rho = gp.HernquistDensity(m_tot=M, r_s=RS, units=G)
    assert type(gp.solve(rho, _OtherSolver())) is gp.HernquistPotential
    zhao = gp.ZhaoDensity(m=M, r_s=RS, alpha=1.0, beta=4.0, gamma=1.0, units=G)
    assert gp.solve(zhao, _OtherSolver()) is _OTHER
    pot = gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=u.Q(1, "kpc"), units=G)
    assert gp.solve(gp.DensityOf(pot), _OtherSolver()) is _OTHER


def test_density_class_keeps_parameters_and_takes_constants() -> None:
    """Time-dependent parameters carry over both ways, and the solve sets G."""
    r_s = gp.params.Linear(slope=u.Q(1.0, "kpc/Gyr"), point_value=RS)
    pot = gp.HernquistPotential(m_tot=M, r_s=r_s, units=G)
    rho = gp.density_of(pot)
    assert eqx.tree_equal(rho.r_s, pot.r_s)
    assert eqx.tree_equal(gp.solve(rho, SOLVER), pot)
    unit = "kpc3 / (Msun Myr2)"
    twice = {"G": u.Q(2 * u.ustrip(unit, default_constants["G"]), unit)}
    out = gp.solve(rho, SOLVER, constants=twice)
    assert eqx.tree_equal(
        out, gp.HernquistPotential(m_tot=M, r_s=r_s, units=G, constants=twice)
    )


@pytest.mark.parametrize(
    "pot",
    [
        gp.KeplerPotential(m_tot=M, units=G),
        gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
        gp.CompositePotential(a=REGISTERED[2], b=REGISTERED[5]),
    ],
    ids=["kepler", "zhao", "composite"],
)
def test_density_of_falls_back_to_density_of_class(pot: object) -> None:
    """A potential that is not paired gets a `DensityOf` that wraps it."""
    rho = gp.density_of(pot)
    assert type(rho) is gp.DensityOf
    assert rho.potential is pot


@pytest.mark.parametrize(
    ("rho", "solver"),
    [
        # Not paired: not every Zhao potential goes to 0 far away.
        (
            gp.ZhaoDensity(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
            SOLVER,
        ),
    ],
    ids=["zhao"],
)
def test_density_class_solve_does_not_fire(rho: object, solver: object) -> None:
    """Otherwise the solve runs, and with no rule for a bare density it raises."""
    with pytest.raises(NotImplementedError, match="No rule solves a"):
        gp.solve(rho, solver)


# One source for each rule of `gp.solve`: the two known-solution rules, the
# quadrature and the main rule.
_RULE_SOURCES = {
    "density-of": gp.DensityOf(REGISTERED[2]),
    "density-class": gp.HernquistDensity(m_tot=M, r_s=RS, units=G),
    "quadrature": gp.TransformedDensity(
        gp.HernquistDensity(m_tot=M, r_s=RS, units=G), gp.ops.ZStretch(0.5)
    ),
    "main": gp.ZhaoDensity(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
}


@pytest.mark.parametrize("source", _RULE_SOURCES.values(), ids=_RULE_SOURCES.keys())
def test_another_law_raises(source: gp.AbstractDensity) -> None:
    """Every rule takes only `Newtonian`, so another law reaches the main rule."""
    with pytest.raises(NotImplementedError, match=r"under _NotNewton\(\)\.$"):
        gp.solve(source, SOLVER, _NotNewton())


@pytest.mark.parametrize(
    "source",
    [v for k, v in _RULE_SOURCES.items() if k != "main"],
    ids=[k for k in _RULE_SOURCES if k != "main"],
)
def test_newtonian_is_the_default_law(source: gp.AbstractDensity) -> None:
    """The two-argument solve is the solve under `Newtonian`."""
    out = gp.solve(source, SOLVER)
    assert eqx.tree_equal(out, gp.solve(source, SOLVER, gp.solvers.Newtonian()))
    if isinstance(out, gp.SolvedPotential):
        assert isinstance(out.law, gp.solvers.Newtonian)


def test_solved_potential_kernel_reads_the_law() -> None:
    """Built directly with another law, the quadrature's kernel does not run."""
    pot = gp.SolvedPotential(_RULE_SOURCES["quadrature"], SOLVER, _NotNewton())
    with pytest.raises(plum.NotFoundLookupError):
        pot.potential(u.Q([8.0, 0, 0], "kpc"), 0.0)
