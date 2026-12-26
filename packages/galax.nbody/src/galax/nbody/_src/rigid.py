"""Rigid bodies that move under each other's gravity, with dynamical friction."""

__all__ = ["ChandrasekharFriction", "RigidBodyField"]

from dataclasses import KW_ONLY

from collections.abc import Mapping, Sequence
from jaxtyping import Array, Float
from typing import Any, final

import equinox as eqx
import jax.numpy as jnp

import unxt as u
from unxt.quantity import AllowValue

import galax.orbits.dynamical_friction as df
import galax.potential as gp
from .field import G_in_units
from galax.fields import AbstractField
from galax.orbits import AbstractOrbitField, OrbitSolver
from galax.orbits.utils import parse_to_t_y
from galax.potential.utils import ustrip_float


class ChandrasekharFriction(eqx.Module):
    r"""Chandrasekhar dynamical friction on one body from another.

    One term of a [`RigidBodyField`][galax.nbody.RigidBodyField]: the body
    named `satellite` is slowed by the body named `host`, with the
    acceleration of
    [`chandrasekhar`][galax.orbits.dynamical_friction.chandrasekhar]

    $$
    \mathbf{a} = \mathrm{chandrasekhar}\big(\mathbf{v}_s - \mathbf{v}_h;\;
        M(t),\ \rho_h(\mathbf{x}_s - \mathbf{x}_h, t),\ \sigma(r),\
        \ln\Lambda(r),\ G\big),
    \qquad r = |\mathbf{x}_s - \mathbf{x}_h|,
    $$

    where $\rho_h$ is the density of the host's potential, evaluated in the
    host's frame.

    Parameters
    ----------
    satellite
        Name of the body that feels the friction.
    host
        Name of the body whose density and velocity dispersion cause it.
    mass
        Mass $M$ of the satellite in Chandrasekhar's formula. The papers differ
        on what this is (the total mass, $M_{200}$, a mass that falls with
        time), so it is required and is not read from the satellite's
        potential. A Quantity, a number in the field's mass unit, or any
        `galax.potential.params` parameter, which may change with time. To make
        the friction follow a time-dependent mass, pass the same parameter
        object here and to the satellite's potential.
    coulomb_log
        The Coulomb logarithm $\ln\Lambda$: a number, or a function of the
        separation $r$ in the field's length unit, for example
        `eqx.Partial(df.log_ratio, b_min=2.0)` with
        [`log_ratio`][galax.orbits.dynamical_friction.log_ratio]. Arrays bound
        with `equinox.Partial` are leaves of the field, so a function that
        takes the field as an argument can differentiate or `jax.vmap` over
        them. Arrays closed over by a lambda or `functools.partial` are not
        leaves; they still get gradients when the field is built inside the
        differentiated function.
    velocity_dispersion
        The host's one-dimensional velocity dispersion $\sigma$ at the
        satellite: a Quantity, a number in the field's speed unit, or a
        function of $r$ in the field's length unit that returns $\sigma$ in its
        speed unit, for example
        [`zentner_bullock2003_sigma`][galax.orbits.dynamical_friction.zentner_bullock2003_sigma]
        or a spline of
        [`radial_velocity_dispersion`][galax.df.spherical_jeans.radial_velocity_dispersion].

    Examples
    --------
    The constant Coulomb logarithm and velocity dispersion of Vasiliev,
    Belokurov & Erkal (2021, Eq. 2):

    >>> import unxt as u
    >>> import galax.nbody as gn
    >>> fric = gn.ChandrasekharFriction(
    ...     "lmc", "mw", mass=u.Q(1.5e11, "Msun"), coulomb_log=3.0,
    ...     velocity_dispersion=u.Q(120, "km/s"))
    >>> fric.satellite, fric.host
    ('lmc', 'mw')

    A Coulomb logarithm that depends on the separation, with $b_\mathrm{min}$
    bound as an array leaf:

    >>> import equinox as eqx
    >>> import galax.orbits.dynamical_friction as df
    >>> fric = gn.ChandrasekharFriction(
    ...     "lmc", "mw", mass=u.Q(1.5e11, "Msun"),
    ...     coulomb_log=eqx.Partial(df.log_ratio, b_min=2.0),
    ...     velocity_dispersion=u.Q(120, "km/s"))
    >>> fric.coulomb_log(20.0)
    Array(2.30258509, dtype=float64, weak_type=True)

    """

    satellite: str = eqx.field(static=True)
    host: str = eqx.field(static=True)
    _: KW_ONLY
    mass: Any
    coulomb_log: Any
    velocity_dispersion: Any

    def __check_init__(self) -> None:
        if self.satellite == self.host:
            msg = f"satellite and host must differ, got {self.satellite!r} for both"
            raise ValueError(msg)

    def acceleration(
        self,
        t: Any,
        dx: Float[Array, "3"],
        dv: Float[Array, "3"],
        host: gp.AbstractPotential,
        /,
    ) -> Float[Array, "3"]:
        """Return the friction (3,) on the satellite.

        `dx` and `dv` are the satellite's position and velocity relative to the
        host's centre, `t` is the time, and `host` is the host's potential.
        `dx`, `dv` and `t` are plain arrays in the host potential's units.
        """
        us = host.units
        r = jnp.linalg.vector_norm(dx)
        m = self.mass
        if isinstance(m, gp.params.AbstractParameter):
            m = m(u.Q(t, us["time"]))
        sigma, lnl = self.velocity_dispersion, self.coulomb_log
        return df.chandrasekhar(
            dv,
            mass=u.ustrip(AllowValue, us["mass"], m),
            density=gp.density(host, dx, t),
            sigma=sigma(r)
            if callable(sigma)
            else u.ustrip(AllowValue, us["speed"], sigma),
            coulomb_log=lnl(r) if callable(lnl) else lnl,
            G=G_in_units(host),
        )


@final
class RigidBodyField(AbstractOrbitField):
    r"""Rigid bodies whose centres move under each other's gravity.

    Each body is a potential centred on its own origin that translates without
    rotating; its potential may still depend on time in its own frame. Body
    $i$ at $\mathbf{x}_i$ with velocity $\mathbf{v}_i$ accelerates as

    $$
    \mathbf{a}_i = -\sum_{j \in \mathrm{feels}(i)}
        \nabla\Phi_j(\mathbf{x}_i - \mathbf{x}_j, t)
        + \sum_{\text{friction on } i} \mathbf{a}_\mathrm{DF},
    $$

    so each body feels the other bodies' forces at its own centre, as in
    Vasiliev, Belokurov & Erkal (2021, Eq. 3) and Vasiliev (2023, Eq. 1). The
    friction terms are
    [`ChandrasekharFriction`][galax.nbody.ChandrasekharFriction].

    The state is `(q, p)`, two arrays of shape `(N, 3)` in the field's units,
    with row $i$ for the $i$-th body of `bodies`. `parse_inputs` and
    `OrbitSolver.solve` also take a mapping from body name to its initial
    conditions; see `parse_inputs` for the forms. The friction depends on
    velocity, so there is no position-velocity split for `Leapfrog`; use an
    ordinary ODE solver.

    Bodies at the same position are not guarded against. Each feels the other
    potential's gradient at its centre (0 for galax's NFW and Hernquist
    potentials). A friction term there uses the host's density at its centre,
    which for a cusp is finite in galax but enormous, so a constant Coulomb
    logarithm gives an enormous friction; `log_ratio` and `sqrt_log_ratio` are
    0 there.

    The friction uses the density of the host's whole potential, which for
    `MilkyWayPotential` includes the disk and bulge as well as the halo.

    **References**

    - Vasiliev E., Belokurov V., Erkal D., 2021, MNRAS, 501, 2279
      (arXiv:2009.10726)
    - Vasiliev E., 2023, Galaxies, 11, 59 (arXiv:2304.09136)

    Parameters
    ----------
    bodies
        Mapping from name to potential. All potentials must share one unit
        system, which is the field's. Raises `ValueError` otherwise.
    feels
        Mapping from a body's name to the names of the bodies whose gravity
        it feels. A body missing from the mapping feels none. `None` (the
        default) means every body feels every other. Unknown names, and a body
        that feels itself, raise `ValueError`. Stored as a tuple, aligned with
        `names`, of tuples of body indices.
    friction
        The dynamical friction terms, default none. Names that are not bodies
        raise `ValueError`.

    Examples
    --------
    The Milky Way and the LMC, each feeling the other, with the LMC slowed by
    friction from the Milky Way with the Coulomb logarithm and velocity
    dispersion of Vasiliev, Belokurov & Erkal (2021):

    >>> import unxt as u
    >>> import galax.nbody as gn
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    >>> mw = gp.MilkyWayPotential(units="galactic")
    >>> lmc = gp.NFWPotential(m=1e11, r_s=10, units="galactic")
    >>> fric = gn.ChandrasekharFriction(
    ...     "lmc", "mw", mass=u.Q(1.5e11, "Msun"), coulomb_log=3.0,
    ...     velocity_dispersion=u.Q(120, "km/s"))
    >>> field = gn.RigidBodyField({"mw": mw, "lmc": lmc}, friction=(fric,))
    >>> field.names, field.feels
    (('mw', 'lmc'), ((1,), (0,)))

    Initial conditions are given per body. Integrate back 1 Gyr:

    >>> w0 = {"mw": (u.Q([0, 0, 0], "kpc"), u.Q([0, 0, 0], "km/s")),
    ...       "lmc": (u.Q([-0.6, -41.3, -27.1], "kpc"),
    ...               u.Q([-63.9, -213.8, 206.6], "km/s"))}
    >>> soln = go.OrbitSolver().solve(field, w0, u.Q(0, "Gyr"), u.Q(-1, "Gyr"))
    >>> soln.ys[0].shape
    (1, 2, 3)

    """

    bodies: dict[str, gp.AbstractPotential]
    names: tuple[str, ...] = eqx.field(static=True)
    feels: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    friction: tuple[ChandrasekharFriction, ...]

    def __init__(
        self,
        bodies: Mapping[str, gp.AbstractPotential],
        feels: Mapping[str, Sequence[str]] | None = None,
        friction: Sequence[ChandrasekharFriction] = (),
    ) -> None:
        names = tuple(bodies)
        if not names:
            msg = "pass at least one body"
            raise ValueError(msg)
        units = bodies[names[0]].units
        if any(bodies[n].units != units for n in names):
            msg = "all bodies' potentials must share one unit system"
            raise ValueError(msg)
        if feels is None:
            feels = {n: [m for m in names if m != n] for n in names}

        def index(name: str) -> int:
            if name not in names:
                msg = f"unknown body {name!r}; the bodies are {names}"
                raise ValueError(msg)
            return names.index(name)

        for target in feels:
            index(target)
        coupling = tuple(tuple(index(s) for s in feels.get(n, ())) for n in names)
        if any(len(set(srcs)) != len(srcs) for srcs in coupling):
            msg = "a body is listed twice in `feels`"
            raise ValueError(msg)
        if any(i in srcs for i, srcs in enumerate(coupling)):
            msg = "a body cannot feel itself"
            raise ValueError(msg)
        for f in friction:
            index(f.satellite)
            index(f.host)

        self.bodies = dict(bodies)
        self.names = names
        self.feels = coupling
        self.friction = tuple(friction)

    @property  # type: ignore[misc]
    def units(self) -> u.AbstractUnitSystem:
        """The bodies' common unit system."""
        return self.bodies[self.names[0]].units

    def acceleration(
        self, t: Any, q: Float[Array, "N 3"], p: Float[Array, "N 3"]
    ) -> Float[Array, "N 3"]:
        """Return the accelerations (N, 3) of the bodies' centres.

        `t`, `q` and `p` are plain arrays in the field's units.
        """
        pots = [self.bodies[n] for n in self.names]
        # The coupling is static, so these loops unroll at trace time.
        a = [
            -sum((gp.gradient(pots[j], q[i] - q[j], t) for j in srcs), jnp.zeros(3))
            for i, srcs in enumerate(self.feels)
        ]
        for f in self.friction:
            i, h = self.names.index(f.satellite), self.names.index(f.host)
            a[i] = a[i] + f.acceleration(t, q[i] - q[h], p[i] - p[h], pots[h])
        return jnp.stack(a)

    def __call__(
        self, t: Any, qp: tuple[Any, Any], args: Any = None, /
    ) -> tuple[Float[Array, "N 3"], Float[Array, "N 3"]]:
        """Return the time derivative `(p, a)` of the state `(q, p)`.

        `q` and `p` may be Quantities or plain arrays in the field's units;
        `t` is a plain number in its time unit.
        """
        del args
        us = self.units
        q = ustrip_float(us["length"], qp[0])
        p = ustrip_float(us["speed"], qp[1])
        dtype = jnp.result_type(q, p)
        return p.astype(dtype), self.acceleration(t, q, p).astype(dtype)


@AbstractField.parse_inputs.dispatch  # type: ignore[attr-defined,misc]
def parse_inputs(
    self: RigidBodyField,
    t0: Any,
    w0: Mapping[str, Any],
    /,
    *,
    ustrip: bool = True,
) -> tuple[Array, tuple[Array, Array]]:
    """Stack per-body initial conditions into the `(q, p)` state.

    `w0` maps every body's name to its position and velocity, in any form
    `galax.orbits.OrbitSolver` takes for one orbit without a time: a `(q, p)`
    tuple of Quantities, of plain arrays in the field's units or of
    `coordinax` vectors, or a `galax.coordinates.PhaseSpacePosition`. Raises
    `ValueError` if the names differ from the bodies'. The state is always
    plain arrays, so `ustrip` is ignored.

    >>> import unxt as u
    >>> import galax.nbody as gn
    >>> import galax.potential as gp
    >>> pot = gp.KeplerPotential(m_tot=1e10, units="galactic")
    >>> field = gn.RigidBodyField({"a": pot, "b": pot})
    >>> t0, (q, p) = field.parse_inputs(
    ...     u.Q(1, "Gyr"),
    ...     {"b": (u.Q([1, 0, 0], "kpc"), u.Q([0, 0, 0], "km/s")),
    ...      "a": (u.Q([0, 0, 0], "pc"), u.Q([0, 0, 0], "km/s"))})
    >>> t0, q
    (Array(1000., dtype=float64, weak_type=True),
     Array([[0., 0., 0.],
            [1., 0., 0.]], dtype=float64))
    """
    del ustrip
    if set(w0) != set(self.names):
        msg = f"initial conditions are for {sorted(w0)}, the bodies are {self.names}"
        raise ValueError(msg)
    # Each body's entry is parsed as `OrbitSolver` parses one orbit's.
    qs, ps = zip(
        *(parse_to_t_y(None, 0.0, w0[n], ustrip=self.units)[1] for n in self.names),
        strict=True,
    )
    return u.ustrip(AllowValue, self.units["time"], t0), (jnp.stack(qs), jnp.stack(ps))


@OrbitSolver.solve.dispatch  # type: ignore[attr-defined,misc]
def solve(
    self: OrbitSolver,
    field: RigidBodyField,
    w0: Mapping[str, Any],
    t0: Any,
    t1: Any,
    /,
    **kwargs: Any,
) -> Any:
    """Solve from per-body initial conditions; see `RigidBodyField.parse_inputs`."""
    t0, qp0 = field.parse_inputs(t0, w0)
    return self.solve(
        field, qp0, t0, u.ustrip(AllowValue, field.units["time"], t1), **kwargs
    )
