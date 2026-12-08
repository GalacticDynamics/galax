"""Interoperability with :mod:`gala` potentials."""

__all__ = ["gala_to_galax", "galax_to_gala"]


import inspect

from typing import Any

import equinox as eqx
import gala.potential as galap
import numpy as np
import unxts.interop.gala  # noqa: F401  # registers the unit-system conversions
from astropy.units import Quantity as APYQuantity
from gala.units import (
    DimensionlessUnitSystem as GalaDimensionlessUnitSystem,
    UnitSystem as GalaUnitSystem,
    dimensionless as gala_dimensionless,
)
from packaging.version import Version
from plum import convert, dispatch

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
import galax.potential.io as gpio
from galax.interop.gala.optional_deps import GALA_VERSION

##############################################################################
# Hook into general dispatcher


@dispatch
def convert_potential(
    to_: gp.AbstractPotential | type[gpio.GalaxLibrary],  # noqa: ARG001
    from_: galap.CPotentialBase | galap.PotentialBase,
    /,
) -> gp.AbstractPotential:
    """Convert a :class:`~gala.potential.PotentialBase` to a :class:`~galax.potential.AbstractPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.KeplerPotential(m=1e11, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    KeplerPotential(
      units=LTMAUnitSystem( ... ),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(value=Quantity(f64[], unit='solMass'))
    )

    """  # noqa: E501
    return gala_to_galax(from_)


@dispatch
def convert_potential(
    to_: galap.CPotentialBase | galap.PotentialBase | type[gpio.GalaLibrary],  # noqa: ARG001
    from_: gp.AbstractPotential,
    /,
) -> galap.CPotentialBase | galap.PotentialBase:
    """Convert a :class:`~galax.potential.AbstractPotential` to a :class:`~gala.potential.PotentialBase`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <KeplerPotential: m=1.00e+11 solMass (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    return galax_to_gala(from_)


# NOTE: this is a bit of type piracy, but since `gala` does not use `plum` and
# so does not support this function, this is totally fine.
@dispatch
def convert_potential(
    to_: galap.CPotentialBase | galap.PotentialBase | type[gpio.GalaLibrary],  # noqa: ARG001
    from_: galap.CPotentialBase | galap.PotentialBase,
    /,
) -> galap.CPotentialBase | galap.PotentialBase:
    """Convert a :class:`~galax.potential.AbstractPotential` to itself.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.KeplerPotential(m=1e11, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot) is pot
    True

    """
    return from_


##############################################################################
# GALAX <-> GALA

# -----------------------
# Helper functions


def _get_xop(pot: galap.PotentialBase, /) -> cx.ops.AbstractOperator:
    """Convert a Gala transformation to a Galax transformation.

    Gala evaluates the base potential at ``R (x - origin)``.
    :class:`~galax.potential.TransformedPotential` evaluates it at the inverse
    of its operator, so the rotation is ``R.T``.
    """
    xop = cx.ops.GalileanSpatialTranslation(u.Q(pot.origin, unit=pot.units["length"]))
    if pot.R is not None:
        xop = cx.ops.GalileanRotation(pot.R.T) | xop
    return cx.ops.simplify_op(xop)


def _apply_xop[PT: gp.AbstractPotential](
    xop: cx.ops.AbstractOperator, pot: PT, /
) -> PT | gp.TransformedPotential:
    """Apply a Galax transformation to a potential."""
    # A transformed Galax potential never simplifies to an untransformed
    # potential. This function applies a transformation if it is not the
    # identity operator.
    return (
        pot if isinstance(xop, cx.ops.Identity) else gp.TransformedPotential(pot, xop)
    )


def _galax_to_gala_units(units: u.AbstractUnitSystem, /) -> GalaUnitSystem:
    """Convert a Galax unit system to a Gala unit system."""
    if isinstance(units, u.unitsystems.DimensionlessUnitSystem):
        return gala_dimensionless
    return convert(units, GalaUnitSystem)


def _error_if_not_all_constant_parameters(
    pot: gp.AbstractPotential, *params: str
) -> None:
    """Check if all parameters are constant."""
    is_time_dep = any(
        not isinstance(getattr(pot, name), gp.params.ConstantParameter)
        for name in params
    )

    if is_time_dep:
        msg = "Gala does not support time-dependent parameters."
        raise TypeError(msg)

    return


# TODO: check if `galax` handles this internally
def _check_gala_units(gala: GalaUnitSystem, /) -> u.AbstractUnitSystem:
    gala = eqx.error_if(
        gala,
        isinstance(gala, GalaDimensionlessUnitSystem),
        "Galax does not support converting dimensionless units.",
    )
    return convert(gala, u.AbstractUnitSystem)


# -----------------------------------------------------------------------------


@dispatch
def gala_to_galax(pot: galap.PotentialBase, /) -> gp.AbstractPotential:
    """Convert a :mod:`gala` potential to a :mod:`galax` potential.

    Parameters
    ----------
    pot :  :class:`~gala.potential.PotentialBase`
        :mod:`gala` potential.

    Returns
    -------
    gala_pot : :class:`~galax.potential.AbstractPotential`
        :mod:`galax` potential.

    """
    msg = (
        "`gala_to_galax` does not have a registered function to convert "
        f"{pot.__class__.__name__!r} to a `galax.AbstractPotential` instance."
    )
    raise NotImplementedError(msg)


# TODO: add an argument to specify how to handle time-dependent parameters.
#       Gala potentials are not time-dependent, so we need to specify how to
#       handle time-dependent Galax parameters.
@dispatch
def galax_to_gala(pot: gp.AbstractPotential, /) -> galap.PotentialBase:
    """Convert a Galax potential to a Gala potential.

    Parameters
    ----------
    pot : :class:`~galax.potential.AbstractPotential`
        Galax potential.

    Returns
    -------
    gala_pot : :class:`~gala.potential.PotentialBase`
        Gala potential.
    """
    msg = (
        "`galax_to_gala` does not have a registered function to convert "
        f"{pot.__class__.__name__!r} to a galax potential."
    )
    raise NotImplementedError(msg)


# -----------------------------------------------------------------------------
# Composite potentials


@dispatch
def gala_to_galax(pot: galap.CompositePotential, /) -> gp.CompositePotential:
    """Convert a `gala.potential.CompositePotential` -> `galax.potential.CompositePotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.CompositePotential(
    ...     disk=galap.MiyamotoNagaiPotential(m=1e11, a=6.5, b=0.26, units=galactic),
    ...     halo=galap.NFWPotential(m=1e12, r_s=20, units=galactic),
    ... )
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    CompositePotential({'disk': MiyamotoNagaiPotential( ... ),
                        'halo': NFWPotential( ... )})
    """  # noqa: E501
    return gp.CompositePotential(**{k: gala_to_galax(p) for k, p in pot.items()})


@dispatch
def galax_to_gala(pot: gp.CompositePotential, /) -> galap.CompositePotential:
    """Convert a `galax.potential.CompositePotential` -> `gala.potential.CompositePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.CompositePotential(
    ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic"),
    ...     halo=gp.NFWPotential(m=1e12, r_s=20, units="galactic"),
    ... )
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <CompositePotential disk,halo>

    """  # noqa: E501
    return galap.CompositePotential(**{k: galax_to_gala(p) for k, p in pot.items()})


# -----------------------------------------------------------------------------
# Transformed potentials


def _gala_origin_R(
    xop: cx.ops.AbstractOperator, /
) -> tuple[APYQuantity, np.ndarray | None]:
    """Map a Galax operator onto gala's ``origin`` and ``R``.

    The operator is read as ``x -> A x + b``, built from spatial translations
    and rotations. Gala evaluates the base potential at ``R (x - origin)`` and
    :class:`~galax.potential.TransformedPotential` at ``xop.inverse(x)
    = A.T (x - b)``, so ``origin = b`` and ``R = A.T`` (``None`` without a
    rotation).
    """
    A: np.ndarray | None = None
    b = np.zeros(3)
    for op in xop.operators if isinstance(xop, cx.ops.Pipe) else (xop,):
        if isinstance(op, cx.ops.Identity):
            continue
        if isinstance(op, cx.ops.GalileanRotation):
            rot = np.asarray(op.rotation, dtype=np.float64)
            A = rot if A is None else rot @ A
            b = rot @ b
        elif isinstance(op, cx.ops.GalileanSpatialTranslation):
            b = b + np.asarray(u.ustrip(AllowValue, "kpc", convert(op.delta_q, u.Q)))
        else:
            msg = (
                "Gala potentials can only be translated (`origin`) and rotated "
                f"(`R`) in time-independent ways, not by {type(op).__name__!r}."
            )
            raise TypeError(msg)
    return APYQuantity(b, "kpc"), None if A is None else A.T


@dispatch
def galax_to_gala(pot: gp.TransformedPotential, /) -> galap.PotentialBase:
    """Convert a `galax.potential.TransformedPotential` to a gala potential.

    The translation and rotation of the transformation become gala's ``origin``
    and ``R``. Other operators, such as boosts and time translations, have no
    gala equivalent and raise a `TypeError`.

    Examples
    --------
    >>> import coordinax as cx
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=1e11, r_s=20, units="galactic")
    >>> op = cx.ops.GalileanRotation.from_euler("z", u.Q(90, "deg")) | (
    ...     cx.ops.GalileanSpatialTranslation.from_([1, 2, 3], "kpc"))
    >>> xpot = gp.TransformedPotential(pot, op)
    >>> gpot = gp.io.convert_potential(gp.io.GalaLibrary, xpot)
    >>> gpot.origin
    array([1., 2., 3.])
    >>> gpot.R.round(3)
    array([[ 0.,  1.,  0.],
           [-1.,  0.,  0.],
           [ 0.,  0.,  1.]])

    """
    base = pot.base_potential
    # Fold nested transforms into one operator: the inner one acts first.
    if isinstance(base, gp.TransformedPotential):
        return galax_to_gala(
            gp.TransformedPotential(base.base_potential, base.xop | pot.xop)
        )
    # Gala places each component of a composite on its own.
    if isinstance(base, gp.AbstractCompositePotential):
        return galap.CompositePotential(
            **{
                k: galax_to_gala(gp.TransformedPotential(p, pot.xop))
                for k, p in base.items()
            }
        )
    origin, R = _gala_origin_R(pot.xop)
    gala_pot = galax_to_gala(base)
    if not isinstance(gala_pot, galap.CPotentialBase):
        msg = (
            f"Gala's {type(gala_pot).__name__!r} ignores `origin` and `R`, so a "
            "transformed potential cannot be converted to it."
        )
        raise TypeError(msg)
    # `replicate` only carries over the potential's parameters, so pass on the
    # constructor options that are not parameters (e.g. MN3's ``sech2_z``).
    ctor = inspect.signature(type(gala_pot)).parameters
    opts = {
        k: getattr(gala_pot, k)
        for k in ctor
        if k not in gala_pot.parameters and hasattr(gala_pot, k)
    }
    return gala_pot.replicate(**opts | {"origin": origin, "R": R})


# -----------------------------------------------------------------------------
# Builtin potentials


# `gala` is a required dependency of this distribution, and the root suite
# collect-ignores this tree when the distribution is absent, so these
# conversions register unconditionally.
@dispatch
def gala_to_galax(
    gala: galap.BurkertPotential, /
) -> gp.BurkertPotential | gp.TransformedPotential:
    """Convert a `gala.potential.BurkertPotential` to a galax.potential.BurkertPotential.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.BurkertPotential(rho=4, r0=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    BurkertPotential(
    units=LTMAUnitSystem( length=Unit("kpc"), ...),
    constants=ImmutableMap({'G': ...}),
    m=ConstantParameter(...),
    r_s=ConstantParameter(...)
    )

    """  # noqa: E501
    params = gala.parameters
    pot = gp.BurkertPotential.from_central_density(
        rho_0=params["rho"], r_s=params["r0"], units=_check_gala_units(gala.units)
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.BurkertPotential, /) -> galap.BurkertPotential:
    """Convert a `galax.potential.BurkertPotential` to a `gala.potential.BurkertPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.BurkertPotential(m=1e11, r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <BurkertPotential: rho=7.82e+06 solMass / kpc3, r0=20.00 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.BurkertPotential(
        rho=convert(pot.rho0(0), APYQuantity),
        r0=convert(pot.r_s(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Harmonic oscillator potentials


@dispatch
def gala_to_galax(
    gala: galap.HarmonicOscillatorPotential, /
) -> gp.HarmonicOscillatorPotential | gp.TransformedPotential:
    r"""Convert a `gala.potential.HarmonicOscillatorPotential` to a `galax.potential.HarmonicOscillatorPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.HarmonicOscillatorPotential(omega=1, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    HarmonicOscillatorPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      omega=ConstantParameter(...)
    )

    """  # noqa: E501
    params = gala.parameters
    pot = gp.HarmonicOscillatorPotential(
        omega=params["omega"], units=_check_gala_units(gala.units)
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(
    pot: gp.HarmonicOscillatorPotential, /
) -> galap.HarmonicOscillatorPotential:
    """Convert a `galax.potential.HarmonicOscillatorPotential` to a `gala.potential.HarmonicOscillatorPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q(1, "1/Myr"), units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <HarmonicOscillatorPotential: omega=[1.] 1 / Myr (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.HarmonicOscillatorPotential(
        omega=convert(pot.omega(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Hernquist potentials


@dispatch
def gala_to_galax(
    gala: galap.HernquistPotential, /
) -> gp.HernquistPotential | gp.TransformedPotential:
    r"""Convert a `gala.potential.HernquistPotential` to a `galax.potential.HernquistPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.HernquistPotential(m=1e11, c=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    HernquistPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      r_s=ConstantParameter(...)
    )
    """  # noqa: E501
    params = gala.parameters
    pot = gp.HernquistPotential(
        m_tot=params["m"], r_s=params["c"], units=_check_gala_units(gala.units)
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.HernquistPotential, /) -> galap.HernquistPotential:
    """Convert a `galax.potential.HernquistPotential` to a `gala.potential.HernquistPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=1e11, r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <HernquistPotential: m=1.00e+11 solMass, c=20.00 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.HernquistPotential(
        m=convert(pot.m_tot(0), APYQuantity),
        c=convert(pot.r_s(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Isochrone potentials


@dispatch
def gala_to_galax(
    gala: galap.IsochronePotential, /
) -> gp.IsochronePotential | gp.TransformedPotential:
    """Convert a `gala.potential.IsochronePotential` to a `galax.potential.IsochronePotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.IsochronePotential(m=1e11, b=10, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    IsochronePotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      r_s=ConstantParameter(...)

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")
    params["r_s"] = params.pop("b")

    pot = gp.IsochronePotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.IsochronePotential, /) -> galap.IsochronePotential:
    """Convert a `galax.potential.IsochronePotential` to a `gala.potential.IsochronePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.IsochronePotential(m_tot=1e11, r_s=10, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <IsochronePotential: m=1.00e+11 solMass, b=10.00 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")
    if "r_s" in params:
        params["b"] = params.pop("r_s")

    return galap.IsochronePotential(**params, units=_galax_to_gala_units(pot.units))


# ---------------------------
# Jaffe potentials


@dispatch
def gala_to_galax(
    gala: galap.JaffePotential, /
) -> gp.JaffePotential | gp.TransformedPotential:
    """Convert a Gala JaffePotential to a Galax potential.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.JaffePotential(m=1e11, c=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    JaffePotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      r_s=ConstantParameter(...)
    )
    """
    params = gala.parameters
    pot = gp.JaffePotential(
        m_tot=params["m"], r_s=params["c"], units=_check_gala_units(gala.units)
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.JaffePotential, /) -> galap.JaffePotential:
    """Convert a `galax.potential.JaffePotential` to a `gala.potential.JaffePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.JaffePotential(m_tot=1e11, r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <JaffePotential: m=1.00e+11 solMass, c=20.00 kpc (kpc,Myr,solMass,rad)>

    """
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.JaffePotential(
        m=convert(pot.m_tot(0), APYQuantity),
        c=convert(pot.r_s(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Kepler potentials


@dispatch
def gala_to_galax(
    gala: galap.KeplerPotential, /
) -> gp.KeplerPotential | gp.TransformedPotential:
    """Convert a `gala.potential.KeplerPotential` to a `galax.potential.KeplerPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.KeplerPotential(m=1e11, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    KeplerPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(value=Quantity(f64[], unit='solMass'))
    )
    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")

    pot = gp.KeplerPotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.KeplerPotential, /) -> galap.KeplerPotential:
    """Convert a `galax.potential.KeplerPotential` to a `gala.potential.KeplerPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <KeplerPotential: m=1.00e+11 solMass (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")

    return galap.KeplerPotential(**params, units=_galax_to_gala_units(pot.units))


# ---------------------------
# Kuzmin potentials


@dispatch
def gala_to_galax(
    gala: galap.KuzminPotential, /
) -> gp.KuzminPotential | gp.TransformedPotential:
    """Convert a `gala.potential.KuzminPotential` to a `galax.potential.KuzminPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.KuzminPotential(m=1e11, a=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    KuzminPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=...,
      r_s=...
    )

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")
    params["r_s"] = params.pop("a")

    pot = gp.KuzminPotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.KuzminPotential, /) -> galap.KuzminPotential:
    """Convert a `galax.potential.KuzminPotential` to a `gala.potential.KuzminPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.KuzminPotential(m_tot=1e11, r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <KuzminPotential: m=1.00e+11 solMass, a=20.00 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")
    if "r_s" in params:
        params["a"] = params.pop("r_s")

    return galap.KuzminPotential(**params, units=_galax_to_gala_units(pot.units))


# ---------------------------
# Long & Murali Bar potentials


@dispatch
def gala_to_galax(
    gala: galap.LongMuraliBarPotential, /
) -> gp.LongMuraliBarPotential | gp.TransformedPotential:
    """Convert a Gala LongMuraliBarPotential to a Galax potential.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.LongMuraliBarPotential(m=1e11, a=20, b=10, c=5, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    LongMuraliBarPotential(
      units=LTMAUnitSystem(...),
      constants=ImmutableMap({'G': Q(4.49850215e-12, 'kpc3 / (solMass Myr2)')}),
      m_tot=ConstantParameter(value=Quantity(f64[], unit='solMass')),
      a=ConstantParameter(value=Quantity(f64[], unit='kpc')),
      b=ConstantParameter(value=Quantity(f64[], unit='kpc')),
      c=ConstantParameter(value=Quantity(f64[], unit='kpc')),
      alpha=ConstantParameter(value=Quantity(f64[], unit='rad'))
    )
    """
    params = gala.parameters
    pot = gp.LongMuraliBarPotential(
        m_tot=params["m"],
        a=params["a"],
        b=params["b"],
        c=params["c"],
        alpha=params["alpha"],
        units=_check_gala_units(gala.units),
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.LongMuraliBarPotential, /) -> galap.LongMuraliBarPotential:
    """Convert a `galax.potential.LongMuraliBarPotential` to a `gala.potential.LongMuraliBarPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.LongMuraliBarPotential(m_tot=1e11, a=20, b=10, c=5,
    ...                                 alpha=u.Q(0.1, "rad"), units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <LongMuraliBarPotential: m=1.00e+11 solMass, a=20.00 kpc, b=10.00 kpc, c=5.00 kpc, alpha=0.10 rad (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.LongMuraliBarPotential(
        m=convert(pot.m_tot(0), APYQuantity),
        a=convert(pot.a(0), APYQuantity),
        b=convert(pot.b(0), APYQuantity),
        c=convert(pot.c(0), APYQuantity),
        alpha=convert(pot.alpha(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Miyamoto-Nagai potentials


@dispatch
def gala_to_galax(
    gala: galap.MiyamotoNagaiPotential, /
) -> gp.MiyamotoNagaiPotential | gp.TransformedPotential:
    """Convert a `gala.potential.MiyamotoNagaiPotential` to a `galax.potential.MiyamotoNagaiPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.MiyamotoNagaiPotential(m=1e11, a=6.5, b=0.26, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    MiyamotoNagaiPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      a=ConstantParameter(...),
      b=ConstantParameter(...)
    )

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")

    pot = gp.MiyamotoNagaiPotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.MiyamotoNagaiPotential, /) -> galap.MiyamotoNagaiPotential:
    """Convert a `galax.potential.MiyamotoNagaiPotential` to a `gala.potential.MiyamotoNagaiPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <MiyamotoNagaiPotential: m=1.00e+11 solMass, a=6.50 kpc, b=0.26 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")

    return galap.MiyamotoNagaiPotential(**params, units=_galax_to_gala_units(pot.units))


# ---------------------------
# MN3 potentials


@dispatch
def gala_to_galax(
    gala: galap.MN3ExponentialDiskPotential, /
) -> gp.MN3ExponentialPotential | gp.MN3Sech2Potential | gp.TransformedPotential:
    """Convert a `gala.potential.MN3ExponentialDiskPotential` to a `galax.potential.MN3ExponentialPotential` or `galax.potential.MN3Sech2Potential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.MN3ExponentialDiskPotential(m=1e11, h_R=3., h_z=0.2, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    MN3Sech2Potential(
      units=LTMAUnitSystem( ... ),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      h_R=ConstantParameter(...),
      h_z=ConstantParameter(...),
      positive_density=True
    )

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")
    params["positive_density"] = gala.positive_density

    cls = gp.MN3Sech2Potential if gala.sech2_z else gp.MN3ExponentialPotential

    pot = cls(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(
    pot: gp.MN3ExponentialPotential | gp.MN3Sech2Potential, /
) -> galap.MN3ExponentialDiskPotential:
    """Convert a `galax.potential.MN3ExponentialPotential` or `galax.potential.MN3Sech2Potential` to a `gala.potential.MN3ExponentialDiskPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MN3ExponentialPotential(m_tot=1e11, h_R=3.0, h_z=0.2, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <MN3ExponentialDiskPotential: m=1.00e+11 solMass, h_R=3.00 kpc, h_z=0.20 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")

    params["sech2_z"] = isinstance(pot, gp.MN3Sech2Potential)
    params["positive_density"] = pot.positive_density

    return galap.MN3ExponentialDiskPotential(
        **params, units=_galax_to_gala_units(pot.units)
    )


# ---------------------------
# Null potentials


@dispatch
def gala_to_galax(pot: galap.NullPotential, /) -> gp.NullPotential:
    """Convert a `gala.potential.NullPotential` to a `galax.potential.NullPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> import galax.potential as gp
    >>> from gala.units import galactic

    >>> pot = galap.NullPotential(units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    NullPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...})
    )

    """
    return gp.NullPotential(units=_check_gala_units(pot.units))


@dispatch
def galax_to_gala(pot: gp.NullPotential, /) -> galap.NullPotential:
    """Convert a `galax.potential.NullPotential` to a `gala.potential.NullPotential`.

    Examples
    --------
    >>> import galax.potential as gp

    >>> pot = gp.NullPotential()
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <NullPotential:  (kpc,Myr,solMass,rad)>

    """
    return galap.NullPotential(
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Plummer potentials


@dispatch
def gala_to_galax(
    gala: galap.PlummerPotential, /
) -> gp.PlummerPotential | gp.TransformedPotential:
    """Convert a `gala.potential.PlummerPotential` to a `galax.potential.PlummerPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.PlummerPotential(m=1e11, b=1, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    PlummerPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      r_s=ConstantParameter(...)
    )

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")
    params["r_s"] = params.pop("b")

    pot = gp.PlummerPotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.PlummerPotential, /) -> galap.PlummerPotential:
    """Convert a `galax.potential.PlummerPotential` to a `gala.potential.PlummerPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.PlummerPotential(m_tot=1e11, r_s=10, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <PlummerPotential: m=1.00e+11 solMass, b=10.00 kpc (kpc,Myr,solMass,rad)>
    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")
    if "r_s" in params:
        params["b"] = params.pop("r_s")

    return galap.PlummerPotential(**params, units=_galax_to_gala_units(pot.units))


# ---------------------------
# PowerLawCutoff potentials


@dispatch
def gala_to_galax(
    gala: galap.PowerLawCutoffPotential, /
) -> gp.PowerLawCutoffPotential | gp.TransformedPotential:
    """Convert a `gala.potential.PowerLawCutoffPotential` to a `galax.potential.PowerLawCutoffPotential`.

    Examples
    --------
    .. invisible-code-block: python

        from galax.interop.gala.optional_deps import GSL_ENABLED

    .. skip: start if(not GSL_ENABLED, reason="requires GSL")

    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.PowerLawCutoffPotential(m=1e11, alpha=1.8, r_c=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    PowerLawCutoffPotential(
        units=LTMAUnitSystem( length=Unit("kpc"), ...),
        constants=ImmutableMap({'G': ...}),
        m_tot=ConstantParameter(...),
        alpha=ConstantParameter(...),
        r_c=ConstantParameter(...)
    )

    .. skip: end

    """  # noqa: E501
    params = dict(gala.parameters)
    params["m_tot"] = params.pop("m")

    pot = gp.PowerLawCutoffPotential(**params, units=_check_gala_units(gala.units))
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.PowerLawCutoffPotential, /) -> galap.PowerLawCutoffPotential:
    """Convert a `galax.potential.PowerLawCutoffPotential` to a `gala.potential.PowerLawCutoffPotential`.

    Examples
    --------
    .. invisible-code-block: python

        from galax.interop.gala.optional_deps import GSL_ENABLED

    .. skip: start if(not GSL_ENABLED, reason="requires GSL")

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.PowerLawCutoffPotential(m_tot=1e11, alpha=1.8, r_c=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <PowerLawCutoffPotential: m=1.00e+11 solMass, alpha=1.80 , r_c=20.00 kpc (kpc,Myr,solMass,rad)>

    .. skip: end
    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    params: dict[str, APYQuantity] = {
        k: convert(getattr(pot, k)(0), APYQuantity)
        for (k, f) in type(pot).param_objs.items()
    }
    if "m_tot" in params:
        params["m"] = params.pop("m_tot")

    return galap.PowerLawCutoffPotential(
        **params, units=_galax_to_gala_units(pot.units)
    )


# ---------------------------
# Satoh potentials


@dispatch
def gala_to_galax(
    gala: galap.SatohPotential, /
) -> gp.SatohPotential | gp.TransformedPotential:
    """Convert a Gala SatohPotential to a Galax potential.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.SatohPotential(m=1e11, a=20, b=10, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    SatohPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      a=ConstantParameter(...),
      b=ConstantParameter(...)
    )
    """
    params = gala.parameters
    pot = gp.SatohPotential(
        m_tot=params["m"],
        a=params["a"],
        b=params["b"],
        units=_check_gala_units(gala.units),
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.SatohPotential, /) -> galap.SatohPotential:
    """Convert a `galax.potential.SatohPotential` to a `gala.potential.SatohPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.SatohPotential(m_tot=1e11, a=20, b=10, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <SatohPotential: m=1.00e+11 solMass, a=20.00 kpc, b=10.00 kpc (kpc,Myr,solMass,rad)>

    """
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.SatohPotential(
        m=convert(pot.m_tot(0), APYQuantity),
        a=convert(pot.a(0), APYQuantity),
        b=convert(pot.b(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# ---------------------------
# Stone & Ostriker potentials


@dispatch
def gala_to_galax(
    gala: galap.StonePotential, /
) -> gp.StoneOstriker15Potential | gp.TransformedPotential:
    """Convert a `gala.potential.StonePotential` to a `galax.potential.StoneOstriker15Potential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.StonePotential(m=1e11, r_c=20, r_h=10, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    StoneOstriker15Potential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m_tot=ConstantParameter(...),
      r_c=ConstantParameter(...),
      r_h=ConstantParameter(...)
    )
    """  # noqa: E501
    params = gala.parameters
    pot = gp.StoneOstriker15Potential(
        m_tot=params["m"],
        r_c=params["r_c"],
        r_h=params["r_h"],
        units=_check_gala_units(gala.units),
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.StoneOstriker15Potential, /) -> galap.StonePotential:
    """Convert a `galax.potential.StoneOstriker15Potential` to a `gala.potential.StonePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.StoneOstriker15Potential(m_tot=1e11, r_c=20, r_h=10, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <StonePotential: m=1.00e+11 solMass, r_c=20.00 kpc, r_h=10.00 kpc (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.StonePotential(
        m=convert(pot.m_tot(0), APYQuantity),
        r_c=convert(pot.r_c(0), APYQuantity),
        r_h=convert(pot.r_h(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# -----------------------------------------------------------------------------
# Logarithmic potentials


@dispatch
def gala_to_galax(
    gala: galap.LogarithmicPotential, /
) -> gp.LogarithmicPotential | gp.LMJ09LogarithmicPotential | gp.TransformedPotential:
    """Convert a Gala LogarithmicPotential to a Galax potential.

    If the flattening or rotation 'phi' is non-zero, the potential is a
    :class:`galax.potential.LMJ09LogarithmicPotential` (or
    :class:`galax.potential.TransformedPotential` wrapper thereof). Otherwise, it is a
    :class:`galax.potential.LogarithmicPotential` (or
    :class:`galax.potential.TransformedPotential` wrapper thereof).

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.LogarithmicPotential(v_c=220, r_h=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    LogarithmicPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      v_c=ConstantParameter(...),
      r_s=ConstantParameter(...)
    )
    """
    params = gala.parameters

    if (
        params["q1"] != 1
        or params["q2"] != 1
        or params["q3"] != 1
        or params["phi"] != 0
    ):
        pot: gp.LogarithmicPotential | gp.LMJ09LogarithmicPotential
        pot = gp.LMJ09LogarithmicPotential(
            v_c=params["v_c"],
            r_s=params["r_h"],
            q1=params["q1"],
            q2=params["q2"],
            q3=params["q3"],
            phi=params["phi"],
            units=_check_gala_units(gala.units),
        )
    else:
        pot = gp.LogarithmicPotential(
            v_c=params["v_c"], r_s=params["r_h"], units=_check_gala_units(gala.units)
        )

    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.LogarithmicPotential, /) -> galap.LogarithmicPotential:
    """Convert a `galax.potential.LogarithmicPotential` to a `gala.potential.LogarithmicPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <LogarithmicPotential: v_c=0.22 kpc / Myr, r_h=20.00 kpc, q1=1.00 , q2=1.00 , q3=1.00 , phi=0 rad (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.LogarithmicPotential(
        v_c=convert(pot.v_c(0).uconvert(pot.units), APYQuantity),
        r_h=convert(pot.r_s(0).uconvert(pot.units), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


@dispatch
def galax_to_gala(pot: gp.LMJ09LogarithmicPotential, /) -> galap.LogarithmicPotential:
    """Convert a `galax.potential.LMJ09LogarithmicPotential` to a `gala.potential.LogarithmicPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.LMJ09LogarithmicPotential(
    ...     v_c=u.Q(220, "km/s"), r_s=20, phi=0, q1=1.0, q2=1.0, q3=1.0,
    ...     units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <LogarithmicPotential: v_c=0.22 kpc / Myr, r_h=20.00 kpc, q1=1.00 , q2=1.00 , q3=1.00 , phi=0 rad (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.LogarithmicPotential(
        v_c=convert(pot.v_c(0), APYQuantity),
        r_h=convert(pot.r_s(0), APYQuantity),
        q1=convert(pot.q1(0), APYQuantity),
        q2=convert(pot.q2(0), APYQuantity),
        q3=convert(pot.q3(0), APYQuantity),
        phi=convert(pot.phi(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# -----------------------------------------------------------------------------
# Multipole potentials


@dispatch
def gala_to_galax(
    gala: galap.MultipolePotential, /
) -> gp.MultipoleInnerPotential | gp.MultipoleOuterPotential | gp.TransformedPotential:
    """Convert a `gala` multipole potential to its `galax` equivalent."""
    params = gala.parameters
    cls = (
        gp.MultipoleInnerPotential
        if params["inner"] == 1
        else gp.MultipoleOuterPotential
    )

    l_max = gala._lmax  # noqa: SLF001
    Slm = jnp.zeros((l_max + 1, l_max + 1), dtype=float)
    Tlm = jnp.zeros_like(Slm)

    for l, m in zip(*jnp.tril_indices(l_max + 1), strict=True):
        skey = f"S{l}{m}"
        if skey in params:
            Slm = Slm.at[l, m].set(params[skey])

        tkey = f"T{l}{m}"
        if tkey in params:
            Tlm = Tlm.at[l, m].set(params[tkey])

    pot = cls(
        m_tot=params["m"],
        r_s=params["r_s"],
        l_max=l_max,
        Slm=Slm,
        Tlm=Tlm,
        units=_check_gala_units(gala.units),
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch.multi((gp.MultipoleInnerPotential,), (gp.MultipoleOuterPotential,))
def galax_to_gala(
    pot: gp.MultipoleInnerPotential | gp.MultipoleOuterPotential, /
) -> galap.MultipolePotential:
    """Convert a Galax Multipole to a Gala potential."""
    _error_if_not_all_constant_parameters(pot, "m_tot", "r_s", "Slm", "Tlm")

    Slm, Tlm = pot.Slm(0).value, pot.Tlm(0).value
    ls, ms = jnp.tril_indices(pot.l_max + 1)

    return galap.MultipolePotential(
        m=convert(pot.m_tot(0), APYQuantity),
        r_s=convert(pot.r_s(0), APYQuantity),
        lmax=pot.l_max,
        **{
            f"S{l}{m}": Slm[l, m] for l, m in zip(ls, ms, strict=True) if Slm[l, m] != 0
        },
        **{
            f"T{l}{m}": Tlm[l, m] for l, m in zip(ls, ms, strict=True) if Tlm[l, m] != 0
        },
        inner=isinstance(pot, gp.MultipoleInnerPotential),
        units=_galax_to_gala_units(pot.units),
    )


# -----------------------------------------------------------------------------
# SCF potential


@dispatch
def gala_to_galax(
    gala: galap.SCFPotential, /
) -> gp.SCFPotential | gp.TransformedPotential:
    """Convert a `gala` SCF potential to its `galax` equivalent."""
    params = gala.parameters
    pot = gp.SCFPotential(
        m_tot=params["m"],
        r_s=params["r_s"],
        Snlm=jnp.asarray(params["Snlm"]),
        Tnlm=jnp.asarray(params["Tnlm"]),
        units=_check_gala_units(gala.units),
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.SCFPotential, /) -> galap.SCFPotential:
    """Convert a `galax` SCF potential to a `gala` potential."""
    _error_if_not_all_constant_parameters(pot, "m_tot", "r_s", "Snlm", "Tnlm")

    return galap.SCFPotential(
        m=convert(pot.m_tot(0), APYQuantity),
        r_s=convert(pot.r_s(0), APYQuantity),
        Snlm=np.asarray(pot.Snlm(0).value),
        Tnlm=np.asarray(pot.Tnlm(0).value),
        units=_galax_to_gala_units(pot.units),
    )


# -----------------------------------------------------------------------------
# NFW potentials


@dispatch
def gala_to_galax(
    gala: galap.NFWPotential, /
) -> gp.NFWPotential | gp.TransformedPotential:
    """Convert a Gala NFWPotential to a Galax potential.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.NFWPotential(m=1e12, r_s=20, units=galactic)
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    NFWPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m=ConstantParameter(value=Quantity(f64[], unit='solMass')),
      r_s=ConstantParameter(value=Quantity(f64[], unit='kpc'))
    )

    """
    params = gala.parameters
    pot = gp.NFWPotential(
        m=params["m"], r_s=params["r_s"], units=_check_gala_units(gala.units)
    )
    return _apply_xop(_get_xop(gala), pot)


@dispatch
def galax_to_gala(pot: gp.NFWPotential, /) -> galap.NFWPotential:
    """Convert a `galax.potential.NFWPotential` to a `gala.potential.NFWPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.NFWPotential(m=1e12, r_s=20, units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <NFWPotential: m=1.00e+12 solMass, r_s=20.00 kpc, a=1.00 , b=1.00 , c=1.00
     (kpc,Myr,solMass,rad)>

    """
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    return galap.NFWPotential(
        m=convert(pot.m(0), APYQuantity),
        r_s=convert(pot.r_s(0), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


@dispatch
def gala_to_galax(
    pot: galap.LeeSutoTriaxialNFWPotential, /
) -> gp.LeeSutoTriaxialNFWPotential | gp.TransformedPotential:
    """Convert a `gala.potential.LeeSutoTriaxialNFWPotential` to a `galax.potential.LeeSutoTriaxialNFWPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> from gala.units import galactic
    >>> import galax.potential as gp

    >>> pot = galap.LeeSutoTriaxialNFWPotential(
    ...     v_c=220, r_s=20, a=1, b=0.9, c=0.8, units=galactic )
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    LeeSutoTriaxialNFWPotential(
      units=LTMAUnitSystem( length=Unit("kpc"), ...),
      constants=ImmutableMap({'G': ...}),
      m=ConstantParameter(...),
      r_s=ConstantParameter(...),
      a1=ConstantParameter(...),
      a2=ConstantParameter(...),
      a3=ConstantParameter(...)
    )

    """  # noqa: E501
    units = _check_gala_units(pot.units)
    params = pot.parameters
    G = u.Q(pot.G, units["length"] ** 3 / units["time"] ** 2 / units["mass"])

    base = gp.LeeSutoTriaxialNFWPotential(
        m=params["v_c"] ** 2 * params["r_s"] / G,
        r_s=params["r_s"],
        a1=params["a"],
        a2=params["b"],
        a3=params["c"],
        units=units,
        constants={"G": G},
    )
    return _apply_xop(_get_xop(pot), base)


@dispatch
def galax_to_gala(
    pot: gp.LeeSutoTriaxialNFWPotential, /
) -> galap.LeeSutoTriaxialNFWPotential:
    """Convert a `galax.potential.LeeSutoTriaxialNFWPotential` to a `gala.potential.LeeSutoTriaxialNFWPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.LeeSutoTriaxialNFWPotential(m=1e12, r_s=20,
    ...                                      a1=1, a2=0.9, a3=0.8,
    ...                                      units="galactic")
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <LeeSutoTriaxialNFWPotential: v_c=0.47 kpc / Myr, r_s=20.00 kpc, a=1.00 , b=0.90 , c=0.80  (kpc,Myr,solMass,rad)>

    """  # noqa: E501
    _error_if_not_all_constant_parameters(pot, *pot.param_objs.keys())

    t = u.Q(0.0, pot.units["time"])
    v_c: APYQuantity = convert(
        jnp.sqrt(pot.constants["G"] * pot.m(t) / pot.r_s(t)), APYQuantity
    )

    return galap.LeeSutoTriaxialNFWPotential(
        v_c=v_c,
        r_s=convert(pot.r_s(t), APYQuantity),
        a=convert(pot.a1(t), APYQuantity),
        b=convert(pot.a2(t), APYQuantity),
        c=convert(pot.a3(t), APYQuantity),
        units=_galax_to_gala_units(pot.units),
    )


# -----------------------------------------------------------------------------
# MW potentials

# ---------------------------
# Bovy MWPotential2014


@dispatch
def gala_to_galax(pot: galap.BovyMWPotential2014, /) -> gp.BovyMWPotential2014:
    """Convert a Gala BovyMWPotential2014 to a Galax potential.

    Examples
    --------
    .. invisible-code-block: python

        from galax.interop.gala.optional_deps import GSL_ENABLED

    .. skip: start if(not GSL_ENABLED, reason="requires GSL")

    >>> import gala.potential as galap
    >>> import galax.potential as gp

    >>> pot = galap.BovyMWPotential2014()
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    BovyMWPotential2014(
      disk=MiyamotoNagaiPotential( ... ),
      bulge=PowerLawCutoffPotential( ... ),
      halo=NFWPotential( ... ),
      units=..., constants=...
    )

    .. skip: end

    """
    return gp.BovyMWPotential2014(
        disk=gala_to_galax(pot["disk"]),
        bulge=gala_to_galax(pot["bulge"]),
        halo=gala_to_galax(pot["halo"]),
    )


@dispatch
def galax_to_gala(pot: gp.BovyMWPotential2014, /) -> galap.BovyMWPotential2014:
    """Convert a `gala.potential.BovyMWPotential2014` to a `galax.potential.BovyMWPotential2014`.

    Examples
    --------
    .. invisible-code-block: python

        from galax.interop.gala.optional_deps import GSL_ENABLED

    .. skip: start if(not GSL_ENABLED, reason="requires GSL")

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.BovyMWPotential2014(
    ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic"),
    ...     bulge=gp.PowerLawCutoffPotential(m_tot=1e10, alpha=1.8, r_c=20, units="galactic"),
    ...     halo=gp.NFWPotential(m=1e12, r_s=20, units="galactic"),
    ... )
    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <CompositePotential disk,bulge,halo>

    """  # noqa: E501

    def rename(k: str) -> str:
        match k:
            case "m_tot":
                return "m"
            case _:
                return k

    return galap.BovyMWPotential2014(
        **{
            c: {rename(k): getattr(p, k)(0) for k in p.param_objs}
            for c, p in pot.items()
        }
    )


# ---------------------------
# LM10 potentials


@dispatch
def gala_to_galax(pot: galap.LM10Potential, /) -> gp.LM10Potential:
    """Convert a `gala.potential.LM10Potential` to a `galax.potential.LM10Potential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> import galax.potential as gp

    >>> pot = galap.LM10Potential()
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    LM10Potential(
      disk=MiyamotoNagaiPotential( ... ),
      bulge=HernquistPotential( ... ),
      halo=LMJ09LogarithmicPotential( ... ),
      units=..., constants=...
    )

    """
    return gp.LM10Potential(
        disk=gala_to_galax(pot["disk"]),
        bulge=gala_to_galax(pot["bulge"]),
        halo=gala_to_galax(pot["halo"]),
    )


@dispatch
def galax_to_gala(pot: gp.LM10Potential, /) -> galap.LM10Potential:
    """Convert a `galax.potential.LM10Potential` to a `gala.potential.LM10Potential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.LM10Potential(
    ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic"),
    ...     bulge=gp.HernquistPotential(m_tot=1e10, r_s=1, units="galactic"),
    ...     halo=gp.LMJ09LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=20, q1=1, q2=1, q3=1, phi=0, units="galactic"),
    ... )

    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <CompositePotential disk,bulge,halo>

    """  # noqa: E501

    def rename(c: str, k: str) -> str:
        match k:
            case "m_tot":
                return "m"
            case "r_s" if c == "halo":
                return "r_h"
            case "r_s" if c == "bulge":
                return "c"
            case _:
                return k

    return galap.LM10Potential(
        **{
            c: {rename(c, k): getattr(p, k)(0) for k in p.param_objs}
            for c, p in pot.items()
        }
    )


# ---------------------------
# Galax MilkyWayPotential


@dispatch
def gala_to_galax(pot: galap.MilkyWayPotential, /) -> gp.MilkyWayPotential:
    """Convert a `gala.potential.MilkyWayPotential` to a `galax.potential.MilkyWayPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> import galax.potential as gp

    >>> pot = galap.MilkyWayPotential()
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    MilkyWayPotential(
      disk=MiyamotoNagaiPotential( ... ),
      halo=NFWPotential( ... ),
      bulge=HernquistPotential( ... ),
      nucleus=HernquistPotential( ... ),
      units=..., constants=...
    )

    """  # noqa: E501
    return gp.MilkyWayPotential(
        disk=gala_to_galax(pot["disk"]),
        halo=gala_to_galax(pot["halo"]),
        bulge=gala_to_galax(pot["bulge"]),
        nucleus=gala_to_galax(pot["nucleus"]),
    )


@dispatch
def galax_to_gala(pot: gp.MilkyWayPotential, /) -> galap.MilkyWayPotential:
    """Convert a `galax.potential.MilkyWayPotential` to a `gala.potential.MilkyWayPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MilkyWayPotential(
    ...     disk=dict(m_tot=1e11, a=6.5, b=0.26),
    ...     halo=dict(m=1e12, r_s=20),
    ...     bulge=dict(m_tot=1e10, r_s=1),
    ...     nucleus=dict(m_tot=1e9, r_s=0.1),
    ... )

    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <CompositePotential disk,bulge,nucleus,halo>

    """  # noqa: E501

    def rename(c: str, k: str) -> str:
        match k:
            case "m_tot":
                return "m"
            case "r_s" if c in ("bulge", "nucleus"):
                return "c"
            case _:
                return k

    kwargs: dict[str, Any] = {
        c: {rename(c, k): getattr(p, k)(0) for k in p.param_objs}
        for c, p in pot.items()
    }
    # gala>=1.11 merges MilkyWayPotential{,2022} behind a `version` argument. Without
    # it gala warns and, in a future release, will default to the 2022 model.
    if Version("1.11") <= GALA_VERSION:
        kwargs["version"] = "v1"

    return galap.MilkyWayPotential(**kwargs)


# ---------------------------
# Galax MilkyWayPotential2022


@dispatch
def gala_to_galax(pot: galap.MilkyWayPotential2022, /) -> gp.MilkyWayPotential2022:
    """Convert a `gala.potential.MilkyWayPotential` to a `galax.potential.MilkyWayPotential`.

    Examples
    --------
    >>> import gala.potential as galap
    >>> import galax.potential as gp

    >>> pot = galap.MilkyWayPotential2022()
    >>> gp.io.convert_potential(gp.io.GalaxLibrary, pot)
    MilkyWayPotential2022(
      disk=MN3Sech2Potential( ... ),
      halo=NFWPotential( ... ),
      bulge=HernquistPotential( ... ),
      nucleus=HernquistPotential( ... ),
      units=..., constants=...
    )

    """  # noqa: E501
    return gp.MilkyWayPotential2022(
        disk=gala_to_galax(pot["disk"]),
        halo=gala_to_galax(pot["halo"]),
        bulge=gala_to_galax(pot["bulge"]),
        nucleus=gala_to_galax(pot["nucleus"]),
    )


@dispatch
def galax_to_gala(pot: gp.MilkyWayPotential2022, /) -> galap.MilkyWayPotential2022:
    """Convert a `galax.potential.MilkyWayPotential2022` to a `gala.potential.MilkyWayPotential2022`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MilkyWayPotential2022(
    ...     disk=dict(m_tot=1e11, h_R=2.8, h_z=0.25),
    ...     halo=dict(m=1e12, r_s=20),
    ...     bulge=dict(m_tot=1e10, r_s=1),
    ...     nucleus=dict(m_tot=1e9, r_s=0.1),
    ... )

    >>> gp.io.convert_potential(gp.io.GalaLibrary, pot)
    <CompositePotential disk,bulge,nucleus,halo>

    """  # noqa: E501

    def rename(c: str, k: str) -> str:
        match k:
            case "m_tot":
                return "m"
            case "r_s" if c in ("bulge", "nucleus"):
                return "c"
            case _:
                return k

    return galap.MilkyWayPotential2022(
        **{
            c: {
                rename(c, k): convert(getattr(p, k)(0), APYQuantity)
                for k in p.param_objs
            }
            for c, p in pot.items()
        }
    )
