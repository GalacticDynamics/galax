"""Register the built-in densities and potentials with the solvers."""

from typing import Any

from .ellipsoidal import (
    _IDENTITY_POTENTIALS,
    PsiFn,
    _support,
    ellipsoidal_psi,
)
from galax.potential._src.builtin import (
    burkert,
    hernquist,
    isochrone,
    jaffe,
    kepler,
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
from galax.potential._src.density import _DENSITY_CLASSES

# Psi route (b), the identity, from each spherical density's own module. NFW and
# Gaussian have closed forms below.
_IDENTITY_POTENTIALS.update(
    {
        burkert.BurkertDensity: burkert.potential,
        hernquist.HernquistDensity: hernquist.potential,
        isochrone.IsochroneDensity: isochrone.potential,
        jaffe.JaffeDensity: jaffe.potential,
        gnfw.gNFWDensity: gnfw.potential,
        hardcutoffnfw.HardCutoffNFWDensity: hardcutoffnfw.potential,
        plummer.PlummerDensity: plummer.potential,
        powerlawcutoff.PowerLawCutoffDensity: powerlawcutoff.potential,
        stoneostriker15.CoredTruncatedIsothermalDensity: stoneostriker15.potential,
        zhao.ZhaoDensity: zhao.potential,
    }
)


@_support.dispatch
def _support(
    model: hardcutoffnfw.HardCutoffNFWDensity | hardcutoffnfw.HardCutoffNFWPotential,
    t: Any,
    /,
    *,
    alone: bool = True,
) -> Any:
    """Return ``r_t``, where the density jumps to zero.

    The integral stops exactly there, which keeps the jump out of the
    quadrature. Inside another potential the jump falls inside the integral.
    """
    if not alone:
        msg = (
            "The density of a HardCutoffNFWPotential jumps to zero at r_t, which "
            "the integral ends at only for the potential on its own: inside a "
            "composite or transformed potential the jump falls inside it."
        )
        raise ValueError(msg)
    return model.params(t)["r_t"]


@_support.dispatch
def _support(
    model: gaussian_base.GaussianDensity | gaussian_base.GaussianPotential,
    t: Any,
    /,
    *,
    alone: bool = True,  # noqa: ARG001
) -> Any:
    """Return 10 r_s, beyond which the density is below exp(-50) of its centre."""
    return 10.0 * model.params(t)["r_s"]


@_support.dispatch
def _support(
    pot: kepler.KeplerPotential,  # noqa: ARG001
    t: Any,  # noqa: ARG001
    /,
    *,
    alone: bool = True,  # noqa: ARG001
) -> None:
    """Raise: a point mass has no Psi from the identity."""
    msg = (
        "The identity for Psi needs m Phi(m) -> 0 at the centre, which a "
        "point mass breaks: no Psi for the density of a KeplerPotential."
    )
    raise ValueError(msg)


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
    return gaussian_base.psi, base.params(t), _support(base, t)


# The potentials with a density class of their own. Each is checked to be the
# Newtonian solution of that density in tests/unit/potential/solvers/
# test_shortcut.py, which `is_poisson_solution` and `solve` rely on. The rules
# read only the type, so `ZhaoPotential` is left out: for beta <= 2 it does not
# go to 0 far away.
_DENSITY_CLASSES.update(
    {
        burkert.BurkertPotential: burkert.BurkertDensity,
        gaussian_base.GaussianPotential: gaussian_base.GaussianDensity,
        hernquist.HernquistPotential: hernquist.HernquistDensity,
        isochrone.IsochronePotential: isochrone.IsochroneDensity,
        jaffe.JaffePotential: jaffe.JaffeDensity,
        nfw_base.NFWPotential: nfw_base.NFWDensity,
        gnfw.gNFWPotential: gnfw.gNFWDensity,
        hardcutoffnfw.HardCutoffNFWPotential: hardcutoffnfw.HardCutoffNFWDensity,
        plummer.PlummerPotential: plummer.PlummerDensity,
        powerlawcutoff.PowerLawCutoffPotential: powerlawcutoff.PowerLawCutoffDensity,
        stoneostriker15.StoneOstriker15Potential: (
            stoneostriker15.CoredTruncatedIsothermalDensity
        ),
    }
)
