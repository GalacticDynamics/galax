"""Register the built-in densities and potentials with the solvers."""

from typing import Any

from plum import dispatch

from .base import is_poisson_solution
from .ellipsoidal import (
    _IDENTITY_POTENTIALS,
    _POTENTIAL_SUPPORTS,
    PsiFn,
    ellipsoidal_psi,
    identity_psi,
)
from galax.potential._src.builtin import (
    burkert,
    hernquist,
    isochrone,
    jaffe,
    plummer,
    powerlawcutoff,
    stoneostriker15,
    zhao,
)
from galax.potential._src.builtin.gaussian import base as gaussian_base
from galax.potential._src.builtin.nfw import (
    base as nfw_base,
    generalized as gnfw,
    truncated as hardcutoffnfw,
)

# Psi route (b), the identity, from each spherical density's own module. NFW,
# Gaussian and the hard-cutoff NFW have their own rules below.
_IDENTITY_POTENTIALS.update(
    {
        burkert.BurkertDensity: burkert.potential,
        hernquist.HernquistDensity: hernquist.potential,
        isochrone.IsochroneDensity: isochrone.potential,
        jaffe.JaffeDensity: jaffe.potential,
        gnfw.gNFWDensity: gnfw.potential,
        plummer.PlummerDensity: plummer.potential,
        powerlawcutoff.PowerLawCutoffDensity: powerlawcutoff.potential,
        stoneostriker15.CoredTruncatedIsothermalDensity: stoneostriker15.potential,
        zhao.ZhaoDensity: zhao.potential,
    }
)
# The hard-cutoff NFW density is zero beyond r_t, and the Gaussian below
# exp(-50) of its central value beyond 10 r_s.
_POTENTIAL_SUPPORTS.update(
    {
        hardcutoffnfw.HardCutoffNFWPotential: lambda p: p["r_t"],
        gaussian_base.GaussianPotential: lambda p: 10.0 * p["r_s"],
    }
)


@ellipsoidal_psi.dispatch
def ellipsoidal_psi(
    base: hardcutoffnfw.HardCutoffNFWDensity, t: Any, /
) -> tuple[PsiFn, Any, Any]:
    """Return the identity, cut off at r_t, where the density jumps to zero.

    Stopping the integral exactly there keeps the jump out of the quadrature,
    which otherwise converges slowly across it.
    """
    p = base.params(t)
    return identity_psi(hardcutoffnfw.potential), {**p, "G": 1.0}, p["r_t"]


# Psi route (a), the closed forms. They override route (b).


@ellipsoidal_psi.dispatch
def ellipsoidal_psi(base: nfw_base.NFWDensity, t: Any, /) -> tuple[PsiFn, Any, Any]:
    """Return the closed form `galax.potential.nfw.psi`."""
    return nfw_base.psi, base.params(t), None


@ellipsoidal_psi.dispatch
def ellipsoidal_psi(
    base: gaussian_base.GaussianDensity, t: Any, /
) -> tuple[PsiFn, Any, Any]:
    """Return the closed form `galax.potential.gaussian.psi`, cut off at 10 r_s."""
    p = base.params(t)
    return gaussian_base.psi, p, 10.0 * p["r_s"]


# The potentials checked to be the Newtonian solutions of their own densities,
# in tests/unit/potential/solvers/test_shortcut.py.


@dispatch
def is_poisson_solution(
    pot: burkert.BurkertPotential  # noqa: ARG001
    | gaussian_base.GaussianPotential
    | hernquist.HernquistPotential
    | isochrone.IsochronePotential
    | jaffe.JaffePotential
    | nfw_base.NFWPotential
    | gnfw.gNFWPotential
    | hardcutoffnfw.HardCutoffNFWPotential
    | plummer.PlummerPotential
    | powerlawcutoff.PowerLawCutoffPotential
    | stoneostriker15.StoneOstriker15Potential
    | zhao.ZhaoPotential,
    /,
) -> bool:
    """Return True: the test checks each of these."""
    return True
