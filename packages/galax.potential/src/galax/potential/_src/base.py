__all__ = ["AbstractDensity", "AbstractPotential", "eval_params"]

import abc
import functools as ft
from dataclasses import KW_ONLY, fields, replace

from collections.abc import Mapping
from jaxtyping import Array
from types import MappingProxyType
from typing import Any, ClassVar, Final

import equinox as eqx
import jax
import numpy as np
from astropy.constants import G as _CONST_G  # pylint: disable=no-name-in-module
from astropy.units import Quantity as APYQuantity
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from . import api
from .io import AbstractInteroperableLibrary, GalaxLibrary, convert_potential
from .mass_model import AbstractMassModel
from .plot import PlotPotentialDescriptor
from .symmetry import TimeSymmetry
from galax.potential._src.jax import vectorize_method
from galax.potential._src.params.attr import ParamObjsAttribute
from galax.potential._src.params.constant import Constant
from galax.potential._src.params.field import ParameterField
from galax.potential._src.params.utils import all_parameters, all_vars
from galax.potential._src.utils import ustrip_float
from galax.potential.dataclasses import ModuleMeta

#: The default constants. ``G`` is kept out of JAX here, as astropy's NumPy
#: float64 in a `unxt.StaticQuantity`, and each potential makes it a JAX array
#: when it is constructed (see `_jax_constant`), at the JAX precision in effect
#: then. While ``jax_enable_x64`` is off JAX has no float64, so a JAX array
#: built here, at import, would stay float32 even after x64 is turned on.
#: The JAX ``G`` is built from a Python float, so it is weakly typed, like a
#: parameter given as a Python number: float32 inputs stay float32 with x64
#: on, and float64 inputs give float64.
default_constants: Final = ImmutableMap(
    {"G": u.StaticQuantity(_CONST_G.value, str(_CONST_G.unit))}
)


def _jax_constant(v: Any, usys: u.AbstractUnitSystem | None = None, /) -> Any:
    """Return constant ``v`` in the unit system ``usys`` (if given).

    A default constant (see `default_constants`) becomes a JAX `unxt.Quantity`.
    Any other constant is converted as it is.
    """
    name = next((k for k, d in default_constants.items() if v is d), None)
    if name is None:
        return v if usys is None else v.decompose(usys)
    value, unit = _default_constant(name, usys, jax.dtypes.canonicalize_dtype(float))
    # A new JAX array for each potential. If the potentials shared one, donating
    # any of them to a jitted function would delete it for all of them. It is
    # made from a Python float (`tolist`), so a scalar is weakly typed.
    return u.Q(jax.numpy.asarray(value.tolist()), unit)


@ft.cache
@jax.ensure_compile_time_eval()
def _default_constant(
    name: str, usys: u.AbstractUnitSystem | None, dtype: Any, /
) -> tuple[np.ndarray, Any]:
    """Convert default constant ``name`` once per unit system and float precision.

    The unit conversion is most of the cost of constructing a simple potential,
    so it is done once, and the value is kept as a NumPy array. ``dtype`` is only
    the cache key. It runs under `jax.ensure_compile_time_eval`, so a first call
    inside a trace does not see a tracer.
    """
    del dtype  # only the cache key
    v = default_constants[name]
    # Not `u.Q.from_(v)`, which takes about 4 times as long.
    q = u.Q(jax.numpy.asarray(v.value), v.unit)
    if usys is not None:
        q = q.decompose(usys)
    return np.asarray(q.value), q.unit


DimL = u.dimension("length")
DimT = u.dimension("time")


def _rebuild_param_objs(cls: type, /) -> None:
    """Rebuild the ``param_objs`` descriptor around ``cls``'s ParameterFields."""
    paramattr = replace(
        all_vars(cls)["param_objs"],
        param_objs=MappingProxyType(all_parameters(cls)),
    )
    paramattr.__set_name__(cls, "param_objs")
    type(cls).__setattr__(cls, "param_objs", paramattr)


def _convert_fields(obj: Any, /) -> None:
    """Convert the fields of ``obj`` to its unit system, once ``units`` is known."""
    usys = obj.units
    for f in fields(obj):
        # Process ParameterFields
        param = getattr(type(obj), f.name, None)
        if isinstance(param, ParameterField):
            # Re-call setter, since the ``.units`` are now known
            param.__set__(obj, getattr(obj, f.name))  # pylint: disable=C2801

        # Other fields, check their metadata
        elif "dimensions" in f.metadata:
            value = getattr(obj, f.name)
            # Only need to set again if a conversion is needed
            if isinstance(value, u.AbstractQuantity | APYQuantity):
                value = u.uconvert(usys[f.metadata.get("dimensions")], value)
                object.__setattr__(obj, f.name, value)


##############################################################################


class AbstractPotential(AbstractMassModel, metaclass=ModuleMeta):
    """Abstract Potential Class.

    The symmetry a potential asserts about itself is `Symmetry.NONE` unless a
    subclass declares more (see `galax.potential.AbstractMassModel`).

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MiyamotoNagaiPotential(m_tot=u.Q(1e12, "Msun"),
    ...     a=u.Q(5, "kpc"), b=u.Q(1, "kpc"), units="galactic")
    >>> pot.symmetry
    <Symmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"),
    ...                             r_s=u.Q(5, "kpc"), units="galactic")
    >>> pot.symmetry
    <Symmetry.SPHERICAL: 'spherical'>

    """

    plot: ClassVar = PlotPotentialDescriptor()

    _: KW_ONLY
    constants: eqx.AbstractVar[ImmutableMap[str, u.AbstractQuantity]]
    """The constants used by the potential."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Initialize the subclass."""
        super().__init_subclass__(**kwargs)

        _rebuild_param_objs(cls)

    ###########################################################################
    # Parsing

    def _apply_unitsystem(self) -> None:
        usys = self.units
        _convert_fields(self)

        # Make the constants JAX Quantities, and do their unit conversion
        to = None if self.units == u.unitsystems.dimensionless else usys
        constants = {k: _jax_constant(v, to) for k, v in self.constants.items()}
        object.__setattr__(self, "constants", ImmutableMap(constants))

    ###########################################################################
    # Parameters

    param_objs: ClassVar = ParamObjsAttribute(MappingProxyType({}))

    def params(self, t: Any, /, *, ustrip: bool = True) -> dict[str, Any]:
        """Evaluate the parameters (and ``G``) at time ``t``.

        See `galax.potential.params.eval_params`.

        Parameters
        ----------
        t : Any
            The time(s). A bare number is taken to be in the potential's time
            unit.
        ustrip : bool, keyword-only
            If `True` (default), strip each value to the potential's unit
            system and return plain arrays. If `False`, return Quantities.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
        >>> sorted(pot.params(0.0))
        ['G', 'm_tot']

        >>> pot.params(u.Q(0.0, "Gyr"), ustrip=False)["m_tot"]
        Q(1.e+12, 'solMass')

        """
        return eval_params(self, t, ustrip=ustrip)

    ###########################################################################
    # Constructors

    @classmethod
    @dispatch.abstract
    def from_(
        cls: "type[AbstractPotential]", *args: Any, **kwargs: Any
    ) -> "AbstractPotential":
        """Create a potential from a set of arguments."""
        raise NotImplementedError  # pragma: no cover

    ###########################################################################

    # ---------------------------------------
    # Potential energy

    @abc.abstractmethod
    def _potential(self, q: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtQorVSz0:
        """Compute the potential energy at the given position(s).

        This method MUST be implemented by subclasses.

        It is recommended to both JIT and vectorize this function.
        See ``AbstractPotential.potential`` for an example.

        Parameters
        ----------
        q : Quantity[float, (3,), 'length']
            The Cartesian position at which to compute the value of the
            potential. The units are the same as the potential's unit system.
        t : Quantity[float, (), 'time']
            The time at which to compute the value of the potential.
            The units are the same as the potential's unit system.

        Returns
        -------
        E : Quantity[Array, (), 'specific energy']
            The specific potential energy in the unit system of the potential.
        """
        raise NotImplementedError

    def potential(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the potential energy at the given position(s).

        See :func:`~galax.potential.potential` for details.
        """
        return api.potential(self, *args, **kwargs)

    @ft.partial(jax.jit)
    def __call__(self, *args: Any) -> Any:
        """Compute the potential energy at the given position(s).

        Parameters
        ----------
        *args : Any
            Arguments to pass to the potential method.
            See :func:`~galax.potential.potential`.

        Returns
        -------
        E : Quantity[float, (*batch,), 'specific energy']
            The potential energy per unit mass or value of the potential.

        See Also
        --------
        :func:`galax.potential.potential`
        :meth:`galax.potential.AbstractPotential.potential`
        """
        return self.potential(*args)

    # ---------------------------------------
    # Gradient

    @vectorize_method(signature="(3),()->(3)")
    @ft.partial(jax.jit)
    def _gradient(
        self, xyz: gt.FloatQuSz3 | gt.FloatSz3, t: gt.QuSz0, /
    ) -> gt.FloatSz3:
        """See ``gradient``."""
        xyz = ustrip_float(self.units[DimL], xyz)
        t = ustrip_float(self.units[DimT], t)
        grad_op = jax.grad(self._potential)
        return grad_op(xyz, t)  # type: ignore[no-any-return]

    def gradient(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the gradient of the potential at the given position(s).

        See :func:`~galax.potential.gradient` for details.
        """
        return api.gradient(self, *args, **kwargs)

    # ---------------------------------------
    # Laplacian

    @vectorize_method(signature="(3),()->()")
    @ft.partial(jax.jit)
    def _laplacian(
        self, xyz: gt.FloatQuSz3 | gt.FloatSz3, /, t: gt.QuSz0 | gt.Sz0
    ) -> gt.FloatSz0:
        """See ``laplacian``."""
        xyz = ustrip_float(self.units[DimL], xyz)
        t = ustrip_float(self.units[DimT], t)
        hess_op = jax.hessian(self._potential, argnums=0)
        return jnp.trace(hess_op(xyz, t))  # type: ignore[no-any-return]

    def laplacian(self, *args: Any, **kwargs: Any) -> u.Quantity["1/s^2"] | Array:
        """Compute the laplacian of the potential at the given position(s).

        See :func:`~galax.potential.laplacian` for details.
        """
        return api.laplacian(self, *args, **kwargs)

    # ---------------------------------------
    # Density

    @ft.partial(jax.jit)
    def _density(self, q: gt.BBtQuSz3, t: gt.BBtQuSz0 | gt.QuSz0, /) -> gt.BBtFloatSz0:
        """See ``density``."""
        # Note: trace(jacobian(gradient)) is faster than trace(hessian(energy))
        laplacian = self._laplacian(q, t)
        _result = laplacian / (4 * jnp.pi * self.constants["G"].value)
        return _result  # type: ignore[no-any-return]

    def density(self, *args: Any, **kwargs: Any) -> gt.BBtFloatSz0 | gt.BBtFloatQuSz0:
        """Compute the density at the given position(s).

        See :func:`~galax.potential.density` for details.
        """
        return api.density(self, *args, **kwargs)

    # ---------------------------------------
    # Hessian

    @vectorize_method(signature="(3),()->(3,3)")
    @ft.partial(jax.jit)
    def _hessian(
        self, xyz: gt.FloatQuSz3 | gt.FloatSz3, t: gt.QuSz0 | gt.Sz0, /
    ) -> gt.Sz33:
        """See ``hessian``."""
        xyz = ustrip_float(self.units[DimL], xyz)
        t = ustrip_float(self.units[DimT], t)
        hess_op = jax.hessian(self._potential)
        return hess_op(xyz, t)  # type: ignore[no-any-return]

    def hessian(self, *args: Any, **kwargs: Any) -> gt.BBtQuSz33 | gt.BBtSz33:
        """Compute the hessian of the potential at the given position(s).

        See :func:`~galax.potential.hessian` for details.
        """
        return api.hessian(self, *args, **kwargs)

    # ---------------------------------------

    def acceleration(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the acceleration due to the potential at the given position(s).

        See :func:`~galax.potential.acceleration` for details.
        """
        return api.acceleration(self, *args, **kwargs)

    # ---------------------------------------

    def tidal_tensor(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the tidal tensor.

        See :func:`~galax.potential.tidal_tensor` for details.
        """
        return api.tidal_tensor(self, *args, **kwargs)

    # ---------------------------------------

    def local_circular_velocity(self, *args: Any, **kwargs: Any) -> u.Quantity["speed"]:
        """Compute the local circular velocity.

        See `~galax.potential.local_circular_velocity` for details.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.coordinates as gc
        >>> import galax.potential as gp

        >>> pot = gp.KeplerPotential(m_tot=1e12, units="galactic")
        >>> w = gc.PhaseSpaceCoordinate(q=u.Q([8.0, 0.0, 0.0], "kpc"),
        ...                             p=u.Q([0.0, 0.0, 0.0], "km/s"),
        ...                             t=u.Q(0.0, "Gyr"))
        >>> pot.local_circular_velocity(w)
        Q(0.74987517, 'kpc / Myr')

        """
        return api.local_circular_velocity(self, *args, **kwargs)

    # ---------------------------------------

    def dpotential_dr(self, *args: Any, **kwargs: Any) -> gt.BtQuSz0 | gt.BtSz0:
        """Compute the radial derivative of the potential.

        See :func:`~galax.potential.dpotential_dr` for details.

        """
        return api.dpotential_dr(self, *args, **kwargs)

    def d2potential_dr2(self, *args: Any, **kwargs: Any) -> gt.BtQuSz0 | gt.BtSz0:
        """Compute the second radial derivative of the potential.

        See :func:`~galax.potential.d2potential_dr2` for details.

        """
        return api.d2potential_dr2(self, *args, **kwargs)

    # =========================================================================
    # Interoperability

    def as_interop(self, library: type[AbstractInteroperableLibrary], /) -> object:
        """Convert the potential to an object of a different library.

        Parameters
        ----------
        library : :class:`~galax.potential.io.AbstractInteroperableLibrary`
            The library type to convert the potential to.

        Examples
        --------
        .. invisible-code-block: python

            import importlib.util

            HAS_GALA = importlib.util.find_spec("gala") is not None

        .. skip: start if(not HAS_GALA, reason="requires gala")

        >>> import galax.potential as gp
        >>> pot = gp.MilkyWayPotential()

        Convert the potential to a :mod:`gala` potential
        >>> gala_pot = pot.as_interop(gp.io.GalaLibrary)
        >>> gala_pot
        <CompositePotential disk,bulge,nucleus,halo>

        Now converting back to a :mod:`galax` potential

        >>> pot2 = gp.io.convert_potential(gp.io.GalaxLibrary, gala_pot)
        >>> pot2 == pot
        Array(True, dtype=bool)

        .. skip: end
        """
        return convert_potential(library, self)


##############################################################################


class AbstractDensity(AbstractMassModel, metaclass=ModuleMeta):
    """Abstract base class for mass densities.

    A density is a mass model with a unit system, like a potential, but it
    has no potential, no gradient and no constants. Neither a density nor a
    potential subclasses the other.

    Subclasses implement `_density`. The public `density` method accepts the
    same inputs as `galax.potential.AbstractPotential.density`.

    Examples
    --------
    `galax.potential.DensityOf` is the density of any potential:

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"),
    ...                             r_s=u.Q(5, "kpc"), units="galactic")
    >>> rho = gp.DensityOf(pot)
    >>> rho.density(u.Q([1.0, 2.0, 3.0], "kpc"), u.Q(0, "Gyr"))
    Q(..., 'solMass / kpc3')

    """

    @abc.abstractmethod
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        """Compute the density at the given position(s).

        This method MUST be implemented by subclasses.

        Parameters
        ----------
        xyz : Array[float, (*batch, 3)]
            The Cartesian position(s), as a bare array in the unit system of
            the density.
        t : Array[float, (*batch,)]
            The time(s), as a bare array in the unit system of the density.

        Returns
        -------
        rho : Array[float, (*batch,)]
            The density in the unit system of the density.
        """
        raise NotImplementedError

    def density(self, *args: Any, **kwargs: Any) -> gt.BBtFloatSz0 | gt.BBtFloatQuSz0:
        """Compute the density at the given position(s).

        See `galax.potential.density` for the inputs it accepts.
        """
        return api.density(self, *args, **kwargs)

    @ft.partial(jax.jit)
    def __call__(self, *args: Any) -> Any:
        """Compute the density at the given position(s).

        See `galax.potential.density` for the inputs it accepts.
        """
        return self.density(*args)


##############################################################################


@dispatch
def convert_potential(
    _: type[GalaxLibrary], from_: AbstractPotential, /
) -> AbstractPotential:
    """Convert the potential to an object of a different library."""
    return from_


@AbstractPotential.from_.dispatch
def from_(cls: type[AbstractPotential], obj: AbstractPotential, /) -> AbstractPotential:
    """Potential from an instance of the same type.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> pot2 = gp.KeplerPotential.from_(pot)
    >>> pot2 is pot
    True

    >>> try: gp.HernquistPotential.from_(pot)
    ... except TypeError as e: print(e)
    cannot create <class 'galax.potential...HernquistPotential'>
    from <class 'galax.potential...KeplerPotential'>

    """
    if type(obj) is not cls:
        msg = f"cannot create {cls} from {type(obj)}"
        raise TypeError(msg)

    return obj


@AbstractPotential.from_.dispatch
def from_(
    cls: type[AbstractPotential],
    obj: Mapping[str, Any],
    /,
) -> AbstractPotential:
    """Convert the potential to an object of a different library.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.NFWPotential.from_({"m": 1e12, "r_s": 3, "units": "galactic"})
    >>> pot
    NFWPotential( units=..., constants=ImmutableMap({'G': ...}),
                  m=Constant(...), r_s=Constant(...) )

    """
    return cls(**obj)


##############################################################################


def _eval_fields(obj: Any, t: Any, /, *, ustrip: bool) -> dict[str, Any]:
    """Evaluate the `ParameterField` values of ``obj`` at time ``t``."""
    t = u.Q.from_(t, obj.units["time"])
    return {
        name: getattr(obj, name)(
            t, ustrip=obj.units[field.dimensions] if ustrip else None
        )
        for name, field in type(obj).param_objs.items()
    }


def _fields_time_symmetry(obj: Any, /) -> TimeSymmetry:
    """`TimeSymmetry.STATIC` when every `ParameterField` of ``obj`` is a `Constant`.

    Otherwise `TimeSymmetry.NONE`: a time-dependent parameter's values are not
    inspected.
    """
    static = all(isinstance(getattr(obj, n), Constant) for n in type(obj).param_objs)
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE


@dispatch
def eval_params(
    pot: AbstractPotential, t: Any, /, *, ustrip: bool = True
) -> dict[str, Any]:
    """Evaluate the parameters of a potential at time ``t``.

    Parameters
    ----------
    pot : `galax.potential.AbstractPotential`
        The potential.
    t : Any
        The time(s), anything `unxt.Quantity.from_` accepts as a time. A bare
        number is taken to be in the potential's time unit.
    ustrip : bool, keyword-only
        If `True` (default), strip each value to the potential's unit system
        and return plain arrays, ready to be passed to the potential's jitted
        functions. If `False`, return Quantities.

    Returns
    -------
    dict[str, Any]
        One entry per `galax.potential.params.ParameterField` of the
        potential, plus ``"G"`` from the potential's constants when it has
        one. For a composite potential, a dict of these for each component.
        A wrapper potential (e.g. a translated or flattened one) reports only
        its own parameters; use ``pot.base_potential.params(t)`` for the
        wrapped potential's.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> from galax.potential.params import eval_params

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> sorted(eval_params(pot, 0.0))
    ['G', 'm_tot']

    >>> eval_params(pot, 0.0, ustrip=False)["m_tot"]
    Q(1.e+12, 'solMass')

    """
    out = _eval_fields(pot, t, ustrip=ustrip)
    # `constants` need not hold G: not every potential uses it.
    if "G" in pot.constants:
        G = pot.constants["G"]
        out["G"] = G.value if ustrip else G
    return out
