"""Base class for composite potentials."""

__all__ = ["AbstractCompositePotential", "AbstractPreCompositedPotential"]


import functools as ft
import sys
import uuid
from dataclasses import MISSING, replace

from collections.abc import ItemsView, Iterator, KeysView, Mapping, ValuesView
from typing import TYPE_CHECKING, Any, cast, override

import equinox as eqx
import jax
import wadler_lindig as wl
from plum import dispatch

import dataclassish
import quaxed.numpy as jnp
from dataclassish import field_items
from dataclassish.flags import FilterRepr
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .base import AbstractPotential, _jax_constant, default_constants, eval_params
from .symmetry import (
    SpatialSymmetry,
    TimeSymmetry,
    common_symmetry,
    common_time_symmetry,
)
from galax.potential._src.utils import ustrip_float

if TYPE_CHECKING:
    import galax.potential  # noqa: ICN001


class AbstractCompositePotential(AbstractPotential):
    """Base class for composite potentials."""

    _data: eqx.AbstractVar[dict[str, AbstractPotential]]

    # `copy.replace` is new in 3.13. On 3.12 a `__replace__` would make
    # dataclassish's dispatch ambiguous on the pre-composited potentials.
    if sys.version_info >= (3, 13):

        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)

            # `@dataclass` writes a `__replace__` on each class without one of
            # its own, which would shadow the inherited method.
            type(cls).__setattr__(cls, "__replace__", cls.__replace__)

        def __replace__(self, /, **changes: Any) -> "AbstractCompositePotential":
            """Replace components, for `copy.replace`."""
            # The plum dispatch at module level, not `dataclasses.replace`.
            return replace(self, **changes)

    @property
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The symmetry every component shares.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.CompositePotential(
        ...     halo=gp.NFWPotential(m=1e12, r_s=20, units="galactic"),
        ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=3, b=0.3,
        ...                                    units="galactic"))
        >>> pot.spatial_symmetry
        <SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>

        """
        return common_symmetry(p.spatial_symmetry for p in self.values())

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The time symmetry of the sum of the components.

        It is `TimeSymmetry.STATIC` when every component is static, and
        `TimeSymmetry.ZROTATING` when exactly one component rotates about z and
        every other one is static and invariant under rotation about z.
        Anything else is `TimeSymmetry.NONE`.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> halo = gp.NFWPotential(m=1e12, r_s=20, units="galactic")
        >>> pot = gp.CompositePotential(halo=halo)
        >>> pot.time_symmetry
        <TimeSymmetry.STATIC: 'static'>

        A growing disk makes the sum time dependent:

        >>> m = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"),
        ...                      point_value=u.Q(1e11, "Msun"))
        >>> pot = gp.CompositePotential(
        ...     halo=halo,
        ...     disk=gp.MiyamotoNagaiPotential(m_tot=m, a=3, b=0.3,
        ...                                    units="galactic"))
        >>> pot.time_symmetry
        <TimeSymmetry.NONE: 'none'>

        """
        return common_time_symmetry(self.values())

    # === Potential ===

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        t = ustrip_float(self.units["time"], t)
        return jnp.sum(  # type: ignore[no-any-return]
            jnp.array([p._potential(xyz, t) for p in self.values()]),  # noqa: SLF001
            axis=0,
        )

    @ft.partial(jax.jit)
    def _gradient(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz3:
        xyz = ustrip_float(self.units["length"], xyz)
        t = ustrip_float(self.units["time"], t)
        return jnp.sum(  # type: ignore[no-any-return]
            jnp.array([p._gradient(xyz, t) for p in self.values()]),  # noqa: SLF001
            axis=0,
        )

    @ft.partial(jax.jit)
    def _laplacian(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        t = ustrip_float(self.units["time"], t)
        return jnp.sum(  # type: ignore[no-any-return]
            jnp.array([p._laplacian(xyz, t) for p in self.values()]),  # noqa: SLF001
            axis=0,
        )

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        t = ustrip_float(self.units["time"], t)
        return jnp.sum(  # type: ignore[no-any-return]
            jnp.array([p._density(xyz, t) for p in self.values()]),  # noqa: SLF001
            axis=0,
        )

    @ft.partial(jax.jit)
    def _hessian(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz33:
        xyz = ustrip_float(self.units["length"], xyz)
        t = ustrip_float(self.units["time"], t)
        return jnp.sum(  # type: ignore[no-any-return]
            jnp.array([p._hessian(xyz, t) for p in self.values()]),  # noqa: SLF001
            axis=0,
        )

    # ===========================================
    # Collection Protocol

    def __contains__(self, key: Any) -> bool:
        """Check if the key is in the composite potential.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.CompositePotential(
        ...     disk=gp.KeplerPotential(m_tot=1e11, units="galactic")
        ... )

        >>> "disk" in pot
        True

        """
        return key in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    # ===========================================
    # Mapping Protocol

    def __getitem__(self, key: str) -> AbstractPotential:
        return self._data[key]

    def keys(self) -> KeysView[str]:
        return cast("KeysView[str]", self._data.keys())

    def values(self) -> ValuesView[AbstractPotential]:
        return cast("ValuesView[AbstractPotential]", self._data.values())

    def items(self) -> ItemsView[str, AbstractPotential]:
        return cast("ItemsView[str, AbstractPotential]", self._data.items())

    # ===========================================
    # Extending Mapping

    def __or__(self, other: Any) -> "galax.potential.CompositePotential":
        # Deferred: `composite` imports this module.
        from .composite import CompositePotential

        if not isinstance(other, AbstractPotential):
            return NotImplemented

        return CompositePotential(  # combine the two dictionaries
            self._data
            | (  # make `other` into a compatible dictionary.
                other._data
                if isinstance(other, CompositePotential)
                else {str(uuid.uuid4()): other}
            )
        )

    def __ror__(self, other: Any) -> "galax.potential.CompositePotential":
        # Deferred: `composite` imports this module.
        from .composite import CompositePotential

        if not isinstance(other, AbstractPotential):
            return NotImplemented

        return CompositePotential(  # combine the two dictionaries
            (  # make `other` into a compatible dictionary.
                other._data
                if isinstance(other, CompositePotential)
                else {str(uuid.uuid4()): other}
            )
            | self._data
        )

    # ===========================================
    # Convenience

    def __add__(self, other: Any) -> "galax.potential.CompositePotential":
        return self | other  # type: ignore[no-any-return]


# =================


@dispatch(precedence=1)
def replace(
    obj: AbstractCompositePotential, /, **kwargs: Any
) -> AbstractCompositePotential:
    """Replace the parameters of a composite potential.

    Examples
    --------
    >>> from dataclassish import replace
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.CompositePotential(
    ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic"),
    ...     halo=gp.NFWPotential(m=1e12, r_s=20, units="galactic"),
    ... )

    >>> new_pot = replace(pot, disk=gp.MiyamotoNagaiPotential(m_tot=u.Q(1e12, "Msun"), a=6.5, b=0.26, units="galactic"))
    >>> new_pot["disk"].m_tot.value
    Q(1.e+12, 'solMass')

    """  # noqa: E501
    # TODO: directly call the Mapping implementation
    extra_keys = set(kwargs) - set(obj)
    kwargs = eqx.error_if(kwargs, any(extra_keys), f"invalid keys {extra_keys}.")

    return type(obj)(**{**obj, **kwargs}, units=obj.units, constants=obj.constants)


@dispatch(precedence=1)
def replace(
    obj: AbstractCompositePotential, replacements: Mapping[str, Mapping[str, Any]], /
) -> AbstractCompositePotential:
    """Replace the parameters of a composite potential.

    Examples
    --------
    >>> from dataclassish import replace
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.CompositePotential(
    ...     disk=gp.MiyamotoNagaiPotential(m_tot=1e11, a=6.5, b=0.26, units="galactic"),
    ...     halo=gp.NFWPotential(m=1e12, r_s=20, units="galactic"),
    ... )

    >>> new_pot = replace(pot, {"disk": {"m_tot": u.Q(1e12, "Msun")}})
    >>> new_pot["disk"].m_tot.value
    Q(1.e+12, 'solMass')

    """
    # No `units`: they follow the components, which this form can convert.
    return type(obj)(
        cast(
            "dict[str, AbstractPotential]",
            dataclassish.replace(dict(obj), replacements),
        ),
        constants=obj.constants,
    )


##############################################################################


@ft.cache
@jax.ensure_compile_time_eval()
def _component_default(
    cls: "type[AbstractPreCompositedPotential]", name: str, dtype: Any, /
) -> Any:
    """Return the default of field ``name`` of ``cls`` for floats of ``dtype``.

    A ``default_factory`` runs once per class, field and float precision, and
    the component it builds is shared by the instances. ``dtype`` is only the
    cache key. It runs under `jax.ensure_compile_time_eval`, so a
    first call inside a trace caches concrete arrays, not tracers.
    """
    del dtype  # only the cache key
    f = cls.__dataclass_fields__[name]
    if f.default_factory is MISSING:
        return f.default
    return f.default_factory()


class AbstractPreCompositedPotential(AbstractCompositePotential):
    """Base class for pre-defined composite potentials.

    Here the component potentials are defined as fields of the class. Give each
    one a ``default_factory`` (or a ``default``) that returns the default
    component. A factory runs the first time the class is constructed under
    each JAX float precision, so the component's arrays take the precision in
    effect then; a ``default`` is built once, when the class is defined.

    For examples, see:

    - `galax.potential.BovyMWPotential2014`
    - `galax.potential.LM10Potential`
    - `galax.potential.MilkyWayPotential`
    - `galax.potential.MilkyWayPotential2022`

    """

    _keys: tuple[str, ...] = eqx.field(repr=False, static=True)

    def __init__(
        self,
        mapping: Mapping[str, AbstractPotential] | None = None,
        /,
        *,
        units: Any = MISSING,
        constants: Any = default_constants,
        **kwargs: Any,
    ) -> None:
        # Merge the mapping and kwargs
        kwargs = dict(mapping or {}, **kwargs)

        # Get the fields, for conversion and validation
        fields = self.__dataclass_fields__

        # Units
        self.units = fields["units"].metadata["converter"](
            units if units is not MISSING else fields["units"].default
        )

        # Constants
        # TODO: some similar check that the same constants are the same, e.g.
        #       `G` is the same for all potentials. Or use `constants` to update
        #       the `constants` of every potential (before `super().__init__`)
        constants = fields["constants"].metadata["converter"](constants)
        self.constants = ImmutableMap(
            {k: _jax_constant(v, self.units) for k, v in constants.items()}
        )

        # Initialize the Parameter (potential) fields
        # TODO: more robust detection using the annotations: AbstractParameter
        # or Annotated[AbstractParameter, ...]
        # 1. Check the kwargs vs the fields
        dtype = jax.dtypes.canonicalize_dtype(float)  # the float precision now
        defaults = {k: _component_default(type(self), k, dtype) for k in fields}
        self._keys = tuple(
            k for k, d in defaults.items() if isinstance(d, AbstractPotential)
        )
        extra_keys = set(kwargs) - set(self._keys)
        if extra_keys:
            msg = f"invalid keys {extra_keys}"
            raise ValueError(msg)
        # 2. Iterate over the fields and set the values
        for k in self._keys:
            # `Any`: a component may be given as a dict of updates.
            v: Any = kwargs.get(k, MISSING)
            if v is MISSING or isinstance(v, dict | ImmutableMap):
                # Either the default or an update of it.
                pot = defaults[k] if v is MISSING else replace(defaults[k], **v)
            else:  # mypy's hook env lacks xmmutablemap, so sees this as unreachable
                pot = fields[k].metadata["converter"](v)  # type: ignore[unreachable]
            setattr(self, k, pot)

    @property
    def _data(self) -> ImmutableMap[str, AbstractPotential]:  # type: ignore[override]
        """Return the parameters as an ImmutableMap."""
        return ImmutableMap({k: getattr(self, k) for k in self._keys})

    @override
    def values(self) -> tuple[AbstractPotential, ...]:  # type: ignore[override]
        return tuple(getattr(self, k) for k in self._keys)

    # ===========================================
    # Collection Protocol

    @override
    def __contains__(self, key: str) -> bool:
        """Check if the key is in the composite potential.

        Examples
        --------
        >>> import galax.potential as gp
        >>> pot = gp.MilkyWayPotential()
        >>> "disk" in pot
        True

        """
        return key in self._keys

    @override
    def __iter__(self) -> Iterator[str]:
        """Check if the key is in the composite potential.

        Examples
        --------
        >>> import galax.potential as gp

        >>> pot = gp.MilkyWayPotential()
        >>> tuple(iter(pot))
        ('disk', 'halo', 'bulge', 'nucleus')

        """
        return iter(self._keys)

    @override
    def __len__(self) -> int:
        """Check if the key is in the composite potential.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.MilkyWayPotential()
        >>> len(pot)
        4

        """
        return len(self._keys)

    # ===========================================
    # Mapping Protocol

    @override
    def __getitem__(self, key: str, /) -> AbstractPotential:
        """Check if the key is in the composite potential.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.MilkyWayPotential()
        >>> pot["disk"]
        MiyamotoNagaiPotential(
            units=...,
            constants=ImmutableMap({'G': ...}),
            m_tot=Constant(...),
            a=Constant(...),
            b=Constant(...)
        )

        """
        key = eqx.error_if(key, key not in self._keys, f"key {key} not found")
        return cast("AbstractPotential", getattr(self, key))

    # ===========================================
    # Wadler-Lindig API

    def __pdoc__(self, **kwargs: Any) -> wl.AbstractDoc:
        """Return the Wadler-Lindig representation of this class.

        This is used for the `__repr__` and `__str__` methods or when using the
        `wadler_lindig` library.

        Examples
        --------
        >>> import galax.potential as gp
        >>> import wadler_lindig as wl

        >>> pot = gp.MilkyWayPotential()
        >>> wl.pprint(pot)
        MilkyWayPotential(
            disk=MiyamotoNagaiPotential(...),
            halo=NFWPotential(...),
            bulge=HernquistPotential(...),
            nucleus=HernquistPotential(...),
            units=...,
            constants=ImmutableMap({'G': ...})
        )

        """
        return wl.bracketed(
            begin=wl.TextDoc(f"{self.__class__.__name__}("),
            docs=wl.named_objs(
                list(field_items(FilterRepr, self)),  # type: ignore[call-arg]
                **{"use_short_name": True, **kwargs},
            ),
            sep=wl.comma,
            end=wl.TextDoc(")"),
            indent=kwargs.get("indent", 4),
        )


##############################################################################


@dispatch
def eval_params(
    pot: AbstractCompositePotential, t: Any, /, *, ustrip: bool = True
) -> dict[str, Any]:
    """Evaluate each component of a composite potential at time ``t``.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> from galax.potential.params import eval_params

    >>> kepler = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> composite = gp.CompositePotential(kepler=kepler)
    >>> list(eval_params(composite, 0.0))
    ['kepler']

    """
    return {k: eval_params(p, t, ustrip=ustrip) for k, p in pot.items()}


@dispatch
def replace(
    obj: AbstractPreCompositedPotential,
    replacements: Mapping[str, Mapping[str, Any]],
    /,
) -> AbstractPreCompositedPotential:
    """Replace the parameters of a pre-composited potential.

    The components are fields, not a Mapping, so dataclassish's recursive
    replace runs on a plain dict of them.

    Examples
    --------
    >>> from dataclassish import replace
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.MilkyWayPotential2022()
    >>> new_pot = replace(pot, {"disk": {"m_tot": u.Q(4.1e10, "Msun")}})
    >>> new_pot["disk"].m_tot.value
    Q(4.1e+10, 'solMass')

    """
    return type(obj)(
        cast(
            "dict[str, AbstractPotential]",
            dataclassish.replace(dict(obj), replacements),  # type: ignore[call-arg]
        ),
        units=obj.units,
        constants=obj.constants,
    )
