"""Dispatch stubs for action-angle-frequency estimation."""

__all__ = [
    "staeckel_fudge_delta",
    "staeckel_fudge",
    "actions_angles_freqs",
]

from typing import Any

from plum import dispatch


@dispatch.abstract
def staeckel_fudge_delta(*args: Any, **kwargs: Any) -> Any:
    """Estimate the focal distance Δ for the Staeckel fudge.

    Overloads:

    - ``(pot, q, t)``
    - ``(pot, w)``

    Δ is the focal distance of the prolate-spheroidal coordinates the fudge
    works in: eq. 9 of Sanders (2012), evaluated at each given point, as in
    gala. Only positions are used, so the velocities of ``w`` are ignored.

    Parameters
    ----------
    pot : `galax.potential.AbstractPotential`
        The potential. The Staeckel fudge assumes it is axisymmetric about the
        z axis.
    q : Quantity[length] or Array, shape (..., 3)
        Cartesian positions. A bare array is in ``pot.units``.
    t : Quantity[time] or Array, shape (...)
        Times, broadcast against the batch shape of ``q``. For per-point
        times with ``q`` of shape (N, 3), use ``t`` of shape (N,): shape
        (N, 1) broadcasts to (N, N).
    w : `galax.coordinates.AbstractPhaseSpaceCoordinate`
        A phase-space coordinate or orbit, e.g. a `galax.dynamics.Orbit`.

    Returns
    -------
    Quantity[length] or Array, shape (...)
        Δ in ``pot.units``, with the batch shape of the input. It is a
        Quantity if any input is one, and always a Quantity for ``w``.

    Notes
    -----
    - Δ is exactly 0 everywhere, without evaluating the Hessian, for a
      potential declaring `galax.potential.SpatialSymmetry.SPHERICAL` (including a
      composite of spherical parts). A spherical potential that does not
      declare it gets 0 up to round-off, and NaN on the plane and the axis.
    - Otherwise Δ is NaN where it is undefined: where Δ² < 0; on the z axis
      (R = 0 or subnormal); on the symmetry plane of a plane-symmetric
      potential (a razor-thin disc such as Kuzmin gives its one-sided value);
      and for a separable potential.
    - Δ is also NaN, rather than finite and wrong, where the potential's
      second derivatives are inconsistent, e.g. for one evaluated near the
      bottom of the float range.
    - Use 64-bit floats (``jax_enable_x64``). In float32 a genuine
      Δ ≲ 0.02 r is rounded to 0. Δ itself is scale-free, but in float32
      SI units a mass above ~1.7e8 Msun (3.4e38 kg) does not fit, and the
      potential must not overflow on lengths ~1e20 m.
    - A potential not declaring `~galax.potential.SpatialSymmetry.SPHERICAL` whose
      own Hessian is imprecise can give a spurious Δ, 0 or NaN there, and
      which one can change with batch size or jit; no built-in does. A
      potential separable analytically but not in floating point (e.g. an
      l ≤ 2, m = 0 interior multipole) gives an arbitrary Δ instead of NaN.
    - Δ is not differentiable: the output is wrapped in
      `jax.lax.stop_gradient`.
    - The Staeckel fudge assumes a potential axisymmetric about the z axis
      through the origin. For a non-axisymmetric or off-centre one, Δ is
      only a heuristic, and it can be finite on z = 0.

    The fudge wants one Δ per orbit, but the per-point values along an orbit
    scatter. ``quaxed.numpy.nanmedian(staeckel_fudge_delta(pot, orbit),
    axis=-1, keepdims=True)`` gives one Δ per orbit, skipping the NaN points
    on the plane and the axis. Plain `jax.numpy` rejects a Quantity.

    References
    ----------
    Sanders J. L., 2012, MNRAS, 426, 128.
    gala's ``get_staeckel_fudge_delta``
    (https://github.com/adrn/gala/pull/649).

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> from galax.actionangle import staeckel_fudge_delta
    >>> pot = gp.MiyamotoNagaiPotential(m_tot=u.Q(1e11, "Msun"),
    ...                                 a=u.Q(3.0, "kpc"), b=u.Q(0.5, "kpc"),
    ...                                 units="galactic")
    >>> delta = staeckel_fudge_delta(pot, u.Q([8.0, 0, 1.0], "kpc"), u.Q(0.0, "Myr"))
    >>> delta.shape, str(delta.unit), round(float(delta.value), 2)
    ((), 'kpc', 3.69)

    One Δ for an orbit, as the median over its points:

    >>> import quaxed.numpy as jnp
    >>> import galax.coordinates as gc
    >>> import galax.dynamics as gd
    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([8.0, 0, 1.0], "kpc"),
    ...                              p=u.Q([0.0, 200, 20], "km/s"),
    ...                              t=u.Q(0.0, "Myr"))
    >>> orbit = gd.evaluate_orbit(pot, w0, u.Q(jnp.linspace(0, 1000, 201), "Myr"))
    >>> deltas = staeckel_fudge_delta(pot, orbit)
    >>> deltas.shape
    (201,)
    >>> delta = jnp.nanmedian(deltas, axis=-1, keepdims=True)
    >>> delta.shape, str(delta.unit), round(float(delta.value[0]), 1)
    ((1,), 'kpc', 3.9)
    """
    raise NotImplementedError  # pragma: no cover


@dispatch.abstract
def staeckel_fudge(*args: Any, **kwargs: Any) -> Any:
    """Estimate actions, angles and frequencies with the Staeckel fudge.

    Overloads:

    - ``(pot, q, p, t, delta, *, phi_inf=None)``
    - ``(pot, w, delta, *, phi_inf=None)``
    """
    raise NotImplementedError  # pragma: no cover


@dispatch.abstract
def actions_angles_freqs(*args: Any, **kwargs: Any) -> Any:
    """Compute actions, angles and frequencies.

    Overloads:

    - ``(pot, q, p, t)`` and ``(pot, w)``: exact, for a potential with an
      exact rule (`galax.potential.IsochronePotential` and
      `galax.potential.HarmonicOscillatorPotential`).
    - ``(pot, q, p, t, method)`` and ``(pot, w, method)``: with a method,
      e.g. `O2GF`, for any potential.

    The rule is picked from the type of ``pot`` and of ``method``. Any other
    potential without a method raises `TypeError`.

    Parameters
    ----------
    pot : `galax.potential.AbstractPotential`
        The potential. It supplies the units of bare arrays.
    q, p : Quantity or Array, shape (..., 3)
        Cartesian positions and velocities. Bare arrays are in ``pot.units``.
        A method may need more axes, e.g. a time axis for `O2GF`.
    t : Quantity[time] or Array
        Times, broadcast against the batch shape.
    w : `galax.coordinates.AbstractPhaseSpaceCoordinate`
        A phase-space coordinate or orbit.
    method : optional, positional-only
        How to compute them, e.g. `O2GF`, passed last.

    Returns
    -------
    `ActionsAnglesFrequencies`
        With Quantities if any input is one (always for ``w``). ``info``
        holds what the method adds, and is ``None`` for the exact rules.

    Notes
    -----
    Isochrone rule. Angles are in ``[0, 2 pi)``; unbound points give NaN
    (except ``J_phi``). Values and gradients of bound points are finite.
    Enable 64-bit floats (``jax_enable_x64``) for precision; the transform
    is scale-free, so float32 works in any unit system that can hold the
    mass: in SI, at most ~1.7e8 Msun (3.4e38 kg). ``J_r`` goes
    through ``E``: near circular orbits its absolute precision is
    ``~ eps L`` (relative ``~ eps / delta^2``, ``delta`` the fractional
    offset from the circular speed). Coordinate singularities:

    - Radial orbits (``L = 0``, numerically ``1 - e^2 <= 1e-30``): ``theta_r``
      is correct; ``theta_z`` and ``theta_phi`` (undefined) are set to 0.
      Near-radial orbits get all three angles.
    - The origin at rest (``E = Phi(0)``): all angles are set to 0.
    - Circular orbits: ``theta_r`` (undefined) is 0.
    - Planar orbits (inclination ``< 1e-10``): ``theta_z`` is undefined (it
      is conjugate to ``J_z = 0``); the value follows gala's convention
      (``psi = pi/2``) and ``theta_phi`` stays continuous.
    - On the z axis ``theta_phi`` is defined (through the longitude of the
      ascending node) whenever the orbit is not planar.
    - ``L_z = 0``: ``Omega_phi = 0`` and ``theta_phi`` is the node longitude
      (no ``theta_z`` term, ``sign(0) = 0``), consistent with the orbit.

    Harmonic-oscillator rule. Each Cartesian axis is an independent
    oscillator, so the results are in (x, y, z) order with
    ``J_i = (v_i^2 + omega_i^2 x_i^2) / (2 omega_i)`` and
    ``Omega_i = omega_i``. The angles follow gala's convention,
    ``x_i = sqrt(2 J_i / omega_i) cos(theta_i)`` and
    ``v_i = -sqrt(2 J_i omega_i) sin(theta_i)``, and lie in ``[0, 2 pi)``.
    A scalar ``omega`` is used for all three axes.

    The angle of an axis is undefined where ``J_i = 0``, a particle
    at rest at the origin of that axis, and is set to 0 there, with a
    gradient of 0. The transform is the toy for box orbits in the Sanders &
    Binney (2014) formalism.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.actionangle as ga
    >>> import galax.potential as gp

    An isochrone potential has an exact rule:

    >>> pot = gp.IsochronePotential(m_tot=u.Q(1e11, "Msun"),
    ...                             r_s=u.Q(2.0, "kpc"), units="galactic")
    >>> res = ga.actions_angles_freqs(
    ...     pot, u.Q([8.0, 0, 0], "kpc"), u.Q([0.0, 150, 0], "km/s"), u.Q(0.0, "Myr"))
    >>> res.actions.shape, str(res.angles.unit), str(res.freqs.unit), res.info
    ((3,), 'rad', 'rad / Myr', None)

    So does a harmonic oscillator, axis by axis:

    >>> pot = gp.HarmonicOscillatorPotential(
    ...     omega=u.Q([1.0, 2.0, 3.0], "1 / Myr"), units="galactic")
    >>> res = ga.actions_angles_freqs(
    ...     pot, u.Q([1.0, 0, 0], "kpc"), u.Q([0.0, 1, 0], "kpc/Myr"), u.Q(0.0, "Myr"))
    >>> res.freqs
    Q([1., 2., 3.], 'rad / Myr')

    Any other potential needs a method:

    >>> pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"),
    ...                       units="galactic")
    >>> ga.actions_angles_freqs(
    ...     pot, u.Q([8.0, 0, 0], "kpc"), u.Q([0.0, 150, 0], "km/s"), u.Q(0.0, "Myr"))
    Traceback (most recent call last):
    ...
    TypeError: NFWPotential has no exact rule; pass a method after t, e.g. ga.O2GF(6)
    """
    raise NotImplementedError  # pragma: no cover
