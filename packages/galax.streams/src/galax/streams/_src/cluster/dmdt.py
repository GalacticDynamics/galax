"""Fields for mass evolution."""

__all__ = [
    "MassVectorField",
    "AbstractMassRateField",
    "CustomMassRateField",
    "ZeroMassRate",
    "ConstantMassRate",
    "Baumgardt1998MassLossRate",
    "TidalPowerLawMassRate",
]

from abc import abstractmethod
from dataclasses import KW_ONLY

from jaxtyping import Array, Real, Shaped
from typing import (
    Any,
    Final,
    Protocol,
    TypeAlias,
    TypedDict,
    cast,
    final,
    runtime_checkable,
)

import equinox as eqx
import jax.numpy as jnp

import unxt as u
from dataclassish.converters import Unless
from unxt.quantity import AllowValue, Quantity as FastQ

from .api import relaxation_time, tidal_radius
from .radius import AbstractTidalRadiusMethod, King1962, tidal_strength
from .relax_time import AbstractRelaxationTimeMethod, Baumgardt1998
from galax.integrate import AbstractField
from galax.orbits import Orbit
from galax.potential.params import AbstractParameter

Time: TypeAlias = Any
ClusterMass: TypeAlias = Any
mass_loss_dimensions: Final = u.dimension_of(u.unit("kg/s"))
time_dimensions: Final = u.dimension_of(u.unit("s"))
tidal_strength_dimensions: Final = u.dimension_of(u.unit("1/s2"))

#: Floor on ``T / tidal_ref``. It keeps ``floor**alpha`` non-zero in float32 for
#: ``alpha`` up to about 6, and bounds the gradient for ``0 < alpha < 1``.
_TIDAL_RATIO_FLOOR: Final = 1e-6


class FieldArgs(TypedDict, total=False):
    orbit: Orbit | None
    # Add other optional keys here if needed


@runtime_checkable
class MassVectorField(Protocol):
    """Protocol for mass vector field.

    This is a function that returns the derivative of the mass vector with
    respect to time.

    Examples
    --------
    >>> from galax.streams.cluster import MassVectorField

    >>> def mass_deriv(t, Mc, args, **kwargs): pass

    >>> isinstance(mass_deriv, MassVectorField)
    True

    """

    def __call__(
        self, t: Time, Mc: ClusterMass, args: FieldArgs, /, **kwargs: Any
    ) -> Array: ...


class AbstractMassRateField(AbstractField):
    """ABC for mass fields.

    Methods
    -------
    __call__ : `galax.streams.cluster.MassVectorField`
        Compute the mass field.
    terms : the `diffrax.AbstractTerm` `jaxtyping.PyTree` for integration.

    """

    @abstractmethod
    def __call__(
        self, t: Time, Mc: ClusterMass, args: FieldArgs, /, **kwargs: Any
    ) -> Array:
        raise NotImplementedError  # pragma: no cover


#####################################################


class CustomMassRateField(AbstractMassRateField):
    """User-defined mass field.

    This takes a user-defined function of type
    `galax.streams.cluster.MassVectorField`.

    """

    #: User-defined mass derivative function of type
    #: `galax.streams.cluster.MassVectorField`
    mass_deriv: MassVectorField

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        converter=u.unitsystem, default="galactic", static=True
    )

    def __call__(
        self, t: Time, Mc: ClusterMass, args: FieldArgs, /, **kwargs: Any
    ) -> Array:
        return self.mass_deriv(t, Mc, args, **kwargs)


#####################################################


@final
class ZeroMassRate(AbstractMassRateField):
    r"""Constant mass (zero mass loss) field.

    $$
        \frac{dM(t)}{dt} = 0
    $$

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.streams.cluster as gsc

    >>> dmdt_fn = gsc.ZeroMassRate(units="galactic")

    Evaluating the vector field:

    >>> t = u.Q(0, "Gyr")
    >>> M = u.Q(1e4, "Msun")
    >>> dmdt = dmdt_fn(t, M, {})
    >>> dmdt
    Array(0., dtype=float64)

    Showing it in the mass solver:

    >>> mass_solver = gsc.MassSolver()
    >>> t0, t1 = u.Q([0, 1], "Gyr")
    >>> saveat = jnp.linspace(t0, t1, 5)
    >>> mass_history = mass_solver.solve(dmdt_fn, M, t0, t1, saveat=saveat)
    >>> mass_history.ys
    Array([10000., 10000., 10000., 10000., 10000.], dtype=float64)

    """

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        converter=u.unitsystem, default="galactic", static=True
    )

    def __call__(
        self,
        t: Time,  # noqa: ARG002
        M: ClusterMass,
        args: FieldArgs,  # noqa: ARG002
        /,
        **kwargs: Any,  # noqa: ARG002
    ) -> Shaped[Array, "{M}"]:
        return jnp.zeros_like(M)


######################################################


@final
class ConstantMassRate(AbstractMassRateField):
    r"""Constant mass rate, ie linear mass change.

    $$
        \frac{dM(t)}{dt} = x
    $$

    Where $x$ is a constant. It should be negative for mass loss, 0 for constant
    mass, and positive for mass gain.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.streams.cluster as gsc

    >>> dmdt_fn = gsc.ConstantMassRate(-1, units="galactic")

    Evaluating the vector field:

    >>> t = u.Q(0, "Gyr")
    >>> M = u.Q(1e4, "Msun")
    >>> dmdt = dmdt_fn(t, M, {})
    >>> dmdt
    Array(-1., dtype=float64)

    Showing it in the mass solver:

    >>> mass_solver = gsc.MassSolver()
    >>> t0, t1 = u.Q([0, 1], "Gyr")
    >>> saveat = jnp.linspace(t0, t1, 5)
    >>> mass_history = mass_solver.solve(dmdt_fn, M, t0, t1, saveat=saveat)
    >>> mass_history.ys
    Array([10000.,  9750.,  9500.,  9250.,  9000.], dtype=float64)

    The mass rate can also be a quantity:

    >>> dmdt_fn = gsc.ConstantMassRate(u.Q(-1, "Msun/Myr"), units="galactic")
    >>> mass_history = mass_solver.solve(dmdt_fn, M, t0, t1, saveat=saveat)
    >>> mass_history.ys
    Array([10000.,  9750.,  9500.,  9250.,  9000.], dtype=float64)

    The mass rate will be checked to make sure it has the correct dimensions:

    >>> try: dmdt_fn = gsc.ConstantMassRate(u.Q(-1, "km/s"), units="galactic")
    ... except ValueError as e: print(e)
    `dm_dt` must have dimensions of 'mass/time', but got speed/velocity

    """

    dm_dt: Real[Array | u.AbstractQuantity, ""] = eqx.field(
        converter=Unless(u.AbstractQuantity, jnp.asarray)
    )
    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        converter=u.unitsystem, default="galactic", static=True
    )

    def __check_init__(self) -> None:
        if (
            isinstance(self.dm_dt, u.AbstractQuantity)
            and u.dimension_of(self.dm_dt) != mass_loss_dimensions
        ):
            msg = (
                f"`dm_dt` must have dimensions of 'mass/time', "
                f"but got {u.dimension_of(self.dm_dt)}"
            )
            raise ValueError(msg)

    def __call__(
        self,
        t: Time,  # noqa: ARG002
        M: ClusterMass,
        args: FieldArgs,  # noqa: ARG002
        /,
        **kwargs: Any,  # noqa: ARG002
    ) -> Shaped[Array, "{M}"]:
        unit = self.units["mass"] / self.units["time"]
        _result = u.ustrip(AllowValue, unit, self.dm_dt) * jnp.ones_like(M)
        return _result  # type: ignore[no-any-return]


######################################################


class Baumgardt1998MassLossRate(AbstractMassRateField):
    r"""Mass loss field from Baumgardt (1998).

    This is the mass loss field from Baumgardt (1998) for modeling the mass loss
    of a star cluster due to tidal stripping.

    $$
        \frac{dM(t)}{dt} = -\xi_0 \sqrt{1 + (\alpha \frac{r_h}{r_t(t)})^3} \frac{M(t)}{t_{relax}(t)}
    $$

    where $\\xi_0$ and $\\alpha$ are constant, $r_h$ is the half-mass radius,
    $r_t$ is the tidal radius, $t_{relax}$ is the relaxation time, and $M(t)$ is
    the mass of the cluster at time $t$.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.streams.cluster as gsc

    >>> dMdt_fn = gsc.Baumgardt1998MassLossRate(units="galactic")
    >>> dMdt_fn.tidal_radius_flag
    <class 'galax.streams...King1962'>
    >>> dMdt_fn.relaxation_time_flag
    <class 'galax.streams...Baumgardt1998'>

    In order to evaluate the mass loss we need a `galax.orbits.Orbit` object.

    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    >>> pot = gp.MilkyWayPotential2022()
    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([8, 0, 0], "kpc"),
    ...                              p=u.Q([0, 180, 0], "km/s"),
    ...                              t=u.Q(0, "Gyr"))
    >>> orbit = go.integrate.evaluate_orbit(pot, w0, u.Q([0, 1], "Gyr"), dense=True)

    >>> kwargs = {"orbit": orbit, "potential": pot, "m_avg": u.Q(3, "Msun"),
    ...           "xi0": 0.001, "alpha": 14.9, "r_hm": u.Q(1, "pc")}

    >>> dMdt_fn(0, u.Q(1e4, "Msun"), kwargs)  # [Msun/Myr]
    Array(-1.10392877, dtype=float64)

    """  # noqa: E501

    #: Tidal radius method to use. See `galax.streams.cluster.radius` for more
    #: options. The default is `King1962`, which is $$ r_t^3 = \frac{G
    #: M_c}{\Omega^2 - \frac{d^2\Phi}{dr^2}} $$.
    tidal_radius_flag: AbstractTidalRadiusMethod = eqx.field(
        default=King1962, static=True
    )
    #: Relaxation time method to use. See `galax.streams.cluster.relax_time`
    #: for more options. The default is `Baumgardt1998`, which is : $$ t_r =
    #: \frac{0.138 \sqrt{M_c} r_{hm}^{3/2}}{\sqrt{G} m_{avg} \ln(0.4 N)} $$.
    relaxation_time_flag: AbstractRelaxationTimeMethod = eqx.field(
        default=Baumgardt1998, static=True
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        converter=u.unitsystem, default="galactic", static=True
    )

    def __call__(self, t: Time, M: ClusterMass, args: Any, /, **kw: Any) -> Array:  # noqa: ARG002
        # Setup
        orbit = args["orbit"]
        orbit = cast("Orbit", eqx.error_if(orbit, orbit is None, "need orbit"))
        pot = args["potential"]
        usys = self.units  # bare `t` and `M` are in the field's units
        tq = FastQ.from_(t, usys["time"])
        Mq = FastQ.from_(M, usys["mass"])

        # Compute
        r_t = tidal_radius(self.tidal_radius_flag, pot, orbit(tq), mass=Mq)
        r_t = r_t.uconvert("pc")
        t_relax = relaxation_time(
            self.relaxation_time_flag,
            Mq,
            args["r_hm"],
            args["m_avg"],
            G=pot.constants["G"],
        ).uconvert("Myr")
        r_ratio = u.ustrip("", args["r_hm"] / r_t)

        dmdt = (
            -args["xi0"] * jnp.sqrt(1.0 + (args["alpha"] * r_ratio) ** 3) * Mq / t_relax
        )
        _result = u.ustrip(usys["mass"] / usys["time"], dmdt)
        return _result  # type: ignore[no-any-return]


######################################################


class TidalPowerLawMassRate(AbstractMassRateField):
    r"""Mass loss as a power law in the tidal strength, times an envelope.

    $$
        \frac{dM(t)}{dt} = -A \left(\frac{T(t + \tau)}{T_{ref}}\right)^\alpha
            \prod_i f_i(t)
    $$

    where $T = \Omega^2 - d^2\Phi/dr^2$ is the tidal strength along the
    cluster's orbit (see `galax.streams.cluster.tidal_strength`), $\tau$ is how
    far the release leads the tidal-strength peak, $A$ is the amplitude and
    $f_i$ are the dimensionless functions of time in ``envelope``, such as
    `galax.potential.params.LogisticRamp` switches and a
    `galax.potential.params.PiecewiseConstant` residual. The rate does not
    depend on the mass. It is negative for mass loss.

    The orbit and potential come from ``args["orbit"]`` and
    ``args["potential"]``. The time $t + \tau$ is held at the ends of the
    orbit's time span, so $T$ keeps its end values beyond it. With a dense orbit
    $T$ is evaluated exactly at $t + \tau$, and the span is the interpolant's. A
    dense orbit integrated backward in time is not supported, because
    `galax.orbits.Orbit` rejects every time for it. An orbit saved on a grid
    without an interpolant works in either direction: $T$ is computed at the
    saved times and linearly interpolated.

    $T$ is floored at $10^{-6} T_{ref}$: where $T \leq 0$ there is no tidal
    limit, as for a nearly radial orbit through a cored centre. The factor is
    then $10^{-6 \alpha}$, which is small for $\alpha$ well above 0, and the
    gradients stay finite.

    Parameters
    ----------
    alpha : float
        The power-law exponent. A negative value is allowed but has no physical
        meaning.
    tau : float | Quantity[float, (), "time"]
        The time shift of the tidal strength. A bare number is in the field's time
        unit.
    amplitude : float | Quantity[float, (), "mass/time"]
        The rate at $T = T_{ref}$ with the envelope at 1. A bare number is in
        the field's mass per time unit. The default is 1.
    tidal_ref : float | Quantity[float, (), "1/time^2"]
        The reference tidal strength. A bare number is in the field's unit. The
        default, $10^{-3}\ \mathrm{Myr}^{-2}$, is about $\Omega^2$ at the solar
        circle.
    envelope : tuple[AbstractParameter, ...]
        Dimensionless functions of time that multiply the rate. An empty tuple gives 1.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp
    >>> import galax.streams.cluster as gsc

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> GM = pot.constants["G"] * u.Q(1e11, "Msun")
    >>> vc = u.ustrip("kpc/Myr", jnp.sqrt(GM / u.Q(8.0, "kpc")))
    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([8.0, 0, 0], "kpc"),
    ...                              p=u.Q([0, vc, 0], "kpc/Myr"),
    ...                              t=u.Q(0, "Myr"))
    >>> orbit = go.integrate.evaluate_orbit(
    ...     pot, w0, u.Q([0, 1], "Gyr"), dense=True)

    On a circular orbit $T = 3GM/r^3$ for all times, so with $\alpha = 1$ the
    rate is $-A\,T/T_{ref}$ whatever $\tau$ is:

    >>> dmdt_fn = gsc.TidalPowerLawMassRate(1.0, u.Q(50, "Myr"), amplitude=1e-3)
    >>> dmdt_fn(100.0, 1e4, {"orbit": orbit, "potential": pot})
    Array(-0.00263584, dtype=float64)

    """

    alpha: Real[Array, ""] = eqx.field(converter=jnp.asarray)
    tau: Real[Array | u.AbstractQuantity, ""] = eqx.field(
        converter=Unless(u.AbstractQuantity, jnp.asarray)
    )
    _: KW_ONLY
    amplitude: Real[Array | u.AbstractQuantity, ""] = eqx.field(
        default=1.0, converter=Unless(u.AbstractQuantity, jnp.asarray)
    )
    tidal_ref: Real[Array | u.AbstractQuantity, ""] = eqx.field(
        default_factory=lambda: u.Q(1e-3, "1/Myr2"),  # built per call, not at import
        converter=Unless(u.AbstractQuantity, jnp.asarray),
    )
    envelope: tuple[AbstractParameter, ...] = ()
    units: u.AbstractUnitSystem = eqx.field(
        converter=u.unitsystem, default="galactic", static=True
    )

    def __check_init__(self) -> None:
        for name, dims in (
            ("tau", time_dimensions),
            ("amplitude", mass_loss_dimensions),
            ("tidal_ref", tidal_strength_dimensions),
        ):
            value = getattr(self, name)
            if isinstance(value, u.AbstractQuantity) and u.dimension_of(value) != dims:
                msg = (
                    f"`{name}` must have dimensions of '{dims}', "
                    f"but got {u.dimension_of(value)}"
                )
                raise ValueError(msg)

    def __call__(
        self,
        t: Time,
        M: ClusterMass,
        args: Any,
        /,
        **kwargs: Any,  # noqa: ARG002
    ) -> Array:
        orbit = args["orbit"]
        orbit = cast("Orbit", eqx.error_if(orbit, orbit is None, "need orbit"))
        pot = args["potential"]
        usys = self.units
        tunit = usys["time"]
        t2 = tunit**-2

        t_arr = u.ustrip(AllowValue, tunit, t)
        t_lead = t_arr + u.ustrip(AllowValue, tunit, self.tau)
        if orbit.interpolant is not None:
            interp = orbit.interpolant
            iunit = interp.units["time"]  # clamp in its unit, so no round-off passes
            t_i = u.ustrip(AllowValue, iunit, FastQ.from_(t_lead, tunit))
            t_i = jnp.clip(t_i, jnp.max(interp.t0), jnp.min(interp.t1))
            strength = tidal_strength(pot, orbit(FastQ.from_(t_i, iunit)))
            strength = u.ustrip(AllowValue, t2, strength)
        else:
            t_orb = u.ustrip(AllowValue, tunit, orbit.t)
            saved = u.ustrip(AllowValue, t2, tidal_strength(pot, orbit))
            order = jnp.argsort(t_orb)  # `interp` needs increasing times
            strength = jnp.interp(t_lead, t_orb[order], saved[order])

        ref = u.ustrip(AllowValue, t2, self.tidal_ref)
        ratio = jnp.maximum(strength / ref, _TIDAL_RATIO_FLOOR)
        power = ratio**self.alpha

        # The envelope is evaluated at the unshifted time.
        tq = FastQ.from_(t_arr, tunit)
        for f in self.envelope:
            power = power * u.ustrip(AllowValue, "", f(tq))

        amp = u.ustrip(AllowValue, usys["mass"] / tunit, self.amplitude)
        result = -amp * power * jnp.ones_like(u.ustrip(AllowValue, usys["mass"], M))
        return result  # type: ignore[no-any-return]
