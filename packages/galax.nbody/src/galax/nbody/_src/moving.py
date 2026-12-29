"""The potential of rigid bodies that move along tabulated paths."""

__all__ = ["moving_potential"]

from typing import Any

import interpax
import jax
import jax.numpy as jnp

import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
from .rigid import RigidBodyField
from galax.potential.utils import ustrip_float


def _splined(t: Any, spline: interpax.CubicSpline, t_unit: Any, unit: Any) -> Any:
    """Evaluate a spline at a time in `t_unit`'s unit, as a Quantity of `unit`."""
    return spline(u.ustrip(AllowValue, t_unit.unit, t)) * unit


def moving_potential(
    field: RigidBodyField,
    t: Any,
    q: Any,
    p: Any,
    /,
    *,
    frame: str | None = None,
) -> gp.CompositePotential:
    r"""Return the potential of the bodies of a field along tabulated paths.

    The paths are normally the output of `galax.orbits.OrbitSolver` on
    `field`: times of shape `(N, T)`, and positions and velocities of shape
    `(N, T, 3)` with row $i$ for the $i$-th body of `field.names`. Each body
    becomes its potential translated along a cubic spline of its positions, so
    a tracer in the returned potential feels the bodies as they move.

    With `frame=None` the potential is in the frame of the paths. With
    `frame="<body name>"` it is centred on that body: the positions of the
    others are taken relative to it, the body itself sits untranslated at the
    origin, and a component `"frame"`, a
    [`UniformAccelerationPotential`][galax.potential.UniformAccelerationPotential],
    holds minus that body's acceleration. That acceleration is the field's,
    evaluated at the tabulated states and then splined, so it is exact at the
    tabulated times.

    The splines do not extrapolate: at times outside the table the potential
    is NaN. They are built without `interpax`'s checks of the values, so that
    `moving_potential` works under `jax.jit`; the times must be distinct and
    the table finite.

    Parameters
    ----------
    field
        The field whose bodies moved along the paths.
    t
        Times of shape `(T,)`, or `(N, T)` with the same row for every body as
        the solver gives, increasing or decreasing, in the field's time unit or
        as a Quantity.
    q, p
        Positions and velocities of shape `(N, T, 3)`, in the field's units or
        as Quantities. The velocities are used only for the frame's
        acceleration, which can depend on them, for example through dynamical
        friction on the frame body. Raises `ValueError` unless `t` has shape
        `(T,)` or `(N, T)` with $T \ge 2$ and `q` and `p` have shape
        `(N, T, 3)` for the field's `N` bodies.
    frame
        `None` (default) for the frame of the paths, or the name of the body
        to centre on. Raises `ValueError` for an unknown name, or, when
        `frame` names a body, if a body is itself called `"frame"`.

    Returns
    -------
    galax.potential.CompositePotential
        One component per body, keyed by its name, and `"frame"` when `frame`
        names a body.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.nbody as gn
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    >>> field = gn.RigidBodyField({
    ...     "mw": gp.NFWPotential(m=1e12, r_s=15.0, units="galactic"),
    ...     "lmc": gp.NFWPotential(m=1e11, r_s=10.0, units="galactic")})
    >>> w0 = {"mw": (jnp.zeros(3), jnp.zeros(3)),
    ...       "lmc": (jnp.array([-0.6, -41.3, -27.1]),
    ...               jnp.array([-0.065, -0.219, 0.211]))}
    >>> ts = jnp.linspace(0.0, -2000.0, 201)
    >>> soln = go.OrbitSolver().solve(field, w0, ts[0], ts[-1],
    ...                               saveat=ts)
    >>> pot = gn.moving_potential(field, soln.ts, *soln.ys, frame="mw")
    >>> list(pot.keys())
    ['mw', 'lmc', 'frame']

    A tracer at the Sun's position feels the Milky Way, the LMC and the
    frame's fictitious force:

    >>> pot.acceleration(u.Q([-8.1, 0.0, 0.0], "kpc"), u.Q(-1, "Gyr")).shape
    (3,)

    """
    units = field.units
    t = ustrip_float(units["time"], t)
    q = ustrip_float(units["length"], q)
    p = ustrip_float(units["speed"], p)
    n, t_shape = len(field.names), t.shape
    if t.ndim == 2 and t.shape[0] == n:
        t = t[0]  # the bodies are solved together, so every row is the same
    if t.ndim != 1 or t.shape[0] < 2:
        msg = f"t must have shape (T,) or ({n}, T) with T >= 2, got {t_shape}"
        raise ValueError(msg)
    shape = (n, t.shape[0], 3)
    if q.shape != shape or p.shape != shape:
        msg = f"q and p must have shape {shape}, got {q.shape} and {p.shape}"
        raise ValueError(msg)
    # Time first from here on, the axis the splines run along.
    q, p = jnp.moveaxis(q, 0, 1), jnp.moveaxis(p, 0, 1)

    # interpax needs increasing times, and its checks cannot run under jit, so
    # sort here and build the splines with check=False.
    order = jnp.argsort(t)
    t, q, p = t[order], q[order], p[order]

    def spline(y: Any) -> interpax.CubicSpline:
        return interpax.CubicSpline(t, y, extrapolate=False, check=False)

    names = field.names
    if frame is None:
        origin = 0.0
    elif frame not in names:
        msg = f"frame {frame!r} is not one of the bodies {names}"
        raise ValueError(msg)
    elif "frame" in names:
        msg = "a body is called 'frame', which clashes with the frame component"
        raise ValueError(msg)
    else:
        origin = q[:, names.index(frame)]

    components: dict[str, gp.AbstractPotential] = {}
    for i, name in enumerate(names):
        body = field.bodies[name]
        components[name] = (
            body
            if name == frame
            else gp.TranslatedPotential(
                body,
                translation=gp.params.TimeDependentTranslationParameter(
                    spline(q[:, i] - origin), units=units
                ),
            )
        )

    if frame is not None:
        a = jax.vmap(field.acceleration)(t, q, p)[:, names.index(frame)]
        components["frame"] = gp.UniformAccelerationPotential(
            a=gp.params.Custom(
                func=_splined,
                args=(
                    spline(-a),
                    u.Q(1.0, units["time"]),
                    u.Q(1.0, units["acceleration"]),
                ),
            ),
            units=units,
        )

    return gp.CompositePotential(components)
