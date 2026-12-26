"""Register the built-in densities and potentials with the solvers."""

from typing import Any

from plum import dispatch

from .base import is_poisson_solution
from .ellipsoidal import (
    PsiFn,
    ellipsoidal_psi,
    register_identity_psi,
    register_potential_support,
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

# Psi route (b), the identity, from each spherical density's own module.
for _mod, _cls in [
    (burkert, burkert.BurkertDensity),
    (gaussian_base, gaussian_base.GaussianDensity),
    (hernquist, hernquist.HernquistDensity),
    (isochrone, isochrone.IsochroneDensity),
    (jaffe, jaffe.JaffeDensity),
    (nfw_base, nfw_base.NFWDensity),
    (gnfw, gnfw.gNFWDensity),
    (plummer, plummer.PlummerDensity),
    (powerlawcutoff, powerlawcutoff.PowerLawCutoffDensity),
    (stoneostriker15, stoneostriker15.CoredTruncatedIsothermalDensity),
    (zhao, zhao.ZhaoDensity),
]:
    register_identity_psi(_cls, _mod.potential)

# The density is zero beyond r_t. Stopping the integral there keeps the jump
# out of the quadrature, which otherwise converges slowly across it.
register_identity_psi(
    hardcutoffnfw.HardCutoffNFWDensity,
    hardcutoffnfw.potential,
    support=lambda p: p["r_t"],
)
register_potential_support(hardcutoffnfw.HardCutoffNFWPotential, lambda p: p["r_t"])
# The Gaussian density is below exp(-50) of its central value beyond 10 r_s.
register_potential_support(gaussian_base.GaussianPotential, lambda p: 10.0 * p["r_s"])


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
