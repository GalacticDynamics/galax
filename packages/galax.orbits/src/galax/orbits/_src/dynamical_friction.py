"""Private module for `galax.orbits.dynamical_friction`."""

__all__ = [
    "chandrasekhar",
    "jethwa2016_b_min",
    "log_ratio",
    "sqrt_log_ratio",
    "zentner_bullock2003_sigma",
]

import functools as ft
import math

import jax.numpy as jnp
from jax.scipy.special import erf

import galax.orbits.custom_types as gt

# Below X^2 = 0.1 the bracket over X^3 is evaluated from its Taylor series,
# B(X) / X^3 = 4 / sqrt(pi) sum_k (-X^2)^k / (k! (2k + 3)). Ten terms
# leave a relative truncation error below 1e-17 at the switch. Just above it
# the closed form loses about one digit to the cancellation between its terms.
_X2_SERIES = 0.1
_SERIES = tuple(
    4 / math.sqrt(math.pi) * (-1) ** k / (math.factorial(k) * (2 * k + 3))
    for k in reversed(range(10))
)


def chandrasekhar(
    dv: gt.Sz3,
    /,
    *,
    mass: gt.Sz0,
    density: gt.Sz0,
    sigma: gt.Sz0,
    coulomb_log: gt.Sz0,
    G: gt.Sz0,
) -> gt.Sz3:
    r"""Chandrasekhar's dynamical friction acceleration on a satellite.

    For a satellite of mass $M$ moving with velocity $\mathbf{v}$ relative to a
    host whose density at the satellite is $\rho$ and whose local
    one-dimensional velocity dispersion is $\sigma$, the acceleration is

    $$
    \frac{d\mathbf{v}}{dt} = -\frac{4 \pi G^2 M \rho \ln\Lambda}{v^2}
        \left[\operatorname{erf}(X) - \frac{2X}{\sqrt{\pi}} e^{-X^2}\right]
        \frac{\mathbf{v}}{v},
    \qquad X = \frac{v}{\sqrt{2}\,\sigma},
    $$

    as written in Eq. 3 of Jethwa, Erkal & Belokurov (2016). It assumes a
    Maxwellian distribution of host velocities (Chandrasekhar 1943).

    As $v \to 0$ the bracket goes as $4X^3 / (3\sqrt{\pi})$, so the
    acceleration goes to 0 linearly in $\mathbf{v}$. For $X^2 < 0.1$ the
    function uses the Taylor series of the bracket over $X^3$, so the value and
    its gradient are finite at $\mathbf{v} = 0$.

    Parameters
    ----------
    dv
        Velocity of the satellite relative to the host's centre, shape `(3,)`.
    mass
        Mass $M$ of the satellite.
    density
        Density $\rho$ of the host at the satellite's position.
    sigma
        One-dimensional velocity dispersion $\sigma > 0$ of the host at the
        satellite's position.
    coulomb_log
        Coulomb logarithm $\ln\Lambda$, for example from
        [`log_ratio`][galax.orbits.dynamical_friction.log_ratio].
    G
        Gravitational constant.

    Returns
    -------
    Array
        The acceleration, shape `(3,)`.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import galax.orbits.dynamical_friction as df

    >>> kw = {"mass": 1e11, "density": 1e6, "sigma": 0.1,
    ...       "coulomb_log": 3.0, "G": 4.498502151469554e-12}  # galactic units
    >>> df.chandrasekhar(jnp.array([0.2, 0.0, 0.0]), **kw)
    Array([-0.00140857, -0.        , -0.        ], dtype=float64)

    The friction vanishes at zero relative velocity, with a finite gradient.

    >>> df.chandrasekhar(jnp.zeros(3), **kw)
    Array([-0., -0., -0.], dtype=float64)
    >>> jax.jacfwd(lambda dv: df.chandrasekhar(dv, **kw))(jnp.zeros(3))[0, 0]
    Array(-0.02029017, dtype=float64)

    """
    # Scale by 1 / sigma first and work in X, multiplying by 1 / X rather than
    # dividing by X^3, so in float32 the intermediates stay near the size of the
    # result and no derivative forms v^-6, sigma^-6 or X^-6.
    inv_sigma = 1 / sigma
    u = dv * inv_sigma
    x2 = jnp.dot(u, u) / 2
    small = x2 < _X2_SERIES
    # Double `where`: each branch sees a dummy input outside its region (the
    # closed form X = 1, the series X^2 = 0), so neither makes an inf or NaN
    # that leaks into the gradient.
    x = jnp.sqrt(jnp.where(small, 1.0, x2))
    ix = 1 / x
    bracket = erf(x) - 2 / jnp.sqrt(jnp.pi) * x * jnp.exp(-x * x)
    closed = bracket * ix * ix * (ix * u)  # u / X is of order 1
    # Horner's rule on Python floats keeps the input dtype (float32 stays float32).
    x2s = jnp.where(small, x2, 0.0)
    series = ft.reduce(lambda y, c: y * x2s + c, _SERIES, 0.0) * u
    # bracket / v^3 * dv = (bracket / X^3) / (2 sqrt(2)) * u / sigma^2
    pref = 4 * jnp.pi * G**2 * mass * density * coulomb_log / (2 * jnp.sqrt(2.0))
    return -pref * inv_sigma * inv_sigma * jnp.where(small, series, closed)


def log_ratio(r: gt.Sz0, b_min: gt.Sz0, /) -> gt.Sz0:
    r"""Coulomb logarithm $\ln\Lambda = \max(0, \ln(r / b_\mathrm{min}))$.

    The separation $r$ between the satellite and the host stands in for the
    maximum impact parameter, and $b_\mathrm{min}$ is the minimum one. This is
    the form of Jethwa, Erkal & Belokurov (2016, Eq. 4), Correa Magnus &
    Vasiliev (2022) and Vasiliev (2024), which differ in their $b_\mathrm{min}$.

    The papers write the bare logarithm. The clamp at zero is a galax choice:
    without it, a satellite closer than $b_\mathrm{min}$ would be pushed
    forward instead of slowed down. The gradient is finite everywhere,
    including at $r = 0$, and is zero for $r < b_\mathrm{min}$.

    Parameters
    ----------
    r
        Separation between the satellite and the host's centre.
    b_min
        Minimum impact parameter $b_\mathrm{min} > 0$, in the unit of `r`. For
        example
        [`jethwa2016_b_min`][galax.orbits.dynamical_friction.jethwa2016_b_min].

    Examples
    --------
    >>> import galax.orbits.dynamical_friction as df
    >>> df.log_ratio(10.0, 2.0)
    Array(1.60943791, dtype=float64, weak_type=True)
    >>> df.log_ratio(1.0, 2.0)
    Array(0., dtype=float64, weak_type=True)

    """
    # log(max(r, b)) - log(b) rather than log(r / b): the gradient is finite at
    # r = 0 and exactly zero below b_min, for r and for b_min.
    return jnp.log(jnp.maximum(r, b_min)) - jnp.log(b_min)


def sqrt_log_ratio(r: gt.Sz0, b_min: gt.Sz0, /) -> gt.Sz0:
    r"""Coulomb factor $\sqrt{\max(0, \ln(r / b_\mathrm{min}))}$.

    The factor of Agama's `example_lmc_mw_interaction.py` script, where a
    comment calls it an approximation that best matches the results of N-body
    simulations. It is 0 for $r \le b_\mathrm{min}$, where its gradient is 0.
    Just above $b_\mathrm{min}$ the gradient grows without bound, as for any
    square root at zero.

    Parameters
    ----------
    r
        Separation between the satellite and the host's centre.
    b_min
        Minimum impact parameter, in the unit of `r`.

    Examples
    --------
    >>> import galax.orbits.dynamical_friction as df
    >>> df.sqrt_log_ratio(10.0, 2.0)
    Array(1.26863624, dtype=float64, weak_type=True)
    >>> df.sqrt_log_ratio(1.0, 2.0)
    Array(0., dtype=float64, weak_type=True)

    """
    lnr = log_ratio(r, b_min)
    outside = lnr > 0
    # Double `where`: the sqrt never sees 0, so its infinite slope there does
    # not turn the clamped gradient into NaN.
    return jnp.where(outside, jnp.sqrt(jnp.where(outside, lnr, 1.0)), 0.0)


def jethwa2016_b_min(r_s: gt.Sz0, /) -> gt.Sz0:
    r"""Minimum impact parameter of Jethwa, Erkal & Belokurov (2016), Eq. 7.

    $$
    b_\mathrm{min} =
    \begin{cases}
        2.2\, r_s - 14 & r_s \ge 8 \\
        0.45\, r_s & r_s < 8
    \end{cases}
    $$

    with $r_s$ the scale radius of the satellite's NFW halo. Both $r_s$ and the
    result are in kpc, the unit the coefficients assume; convert other units
    before and after the call. The paper calibrated the rule on N-body
    simulations of the LMC and calls scale radii outside 8 to 14 kpc
    extrapolations. The two branches meet at $r_s = 8$ kpc, where
    $b_\mathrm{min} = 3.6$ kpc. Use it with
    [`log_ratio`][galax.orbits.dynamical_friction.log_ratio].

    Parameters
    ----------
    r_s
        Scale radius of the satellite's NFW halo, in kpc.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.orbits.dynamical_friction as df
    >>> df.jethwa2016_b_min(10.0)
    Array(8., dtype=float64, weak_type=True)
    >>> r_s = u.Q(5.0, "kpc")
    >>> u.Q(df.jethwa2016_b_min(u.ustrip("kpc", r_s)), "kpc")
    Q(2.25, 'kpc')

    """
    return jnp.where(r_s >= 8, 2.2 * r_s - 14, 0.45 * r_s)


def zentner_bullock2003_sigma(r: gt.Sz0, /, r_s: gt.Sz0, v_max: gt.Sz0) -> gt.Sz0:
    r"""Velocity dispersion of an NFW halo, Zentner & Bullock (2003), Eq. 6.

    $$
    \sigma(x) \simeq V_\mathrm{max}
        \frac{1.4393\, x^{0.354}}{1 + 1.1756\, x^{0.725}},
    \qquad x = r / r_s,
    $$

    a fit to the one-dimensional dispersion of the isotropic Jeans solution for
    an NFW halo. The paper states it is accurate to 1% for $x$ from 0.01 to 100.
    Against a direct quadrature of the Jeans solution the tests find it within
    1% for $x$ from 0.015 to 75 and within 2% for $x$ from 0.01 to 100.
    Jethwa, Erkal & Belokurov (2016) use it for the host halo in
    Chandrasekhar's formula.

    Parameters
    ----------
    r
        Distance from the halo's centre, $r > 0$.
    r_s
        NFW scale radius, in the unit of `r`.
    v_max
        Maximum circular speed of the NFW halo, which is reached at
        $r \approx 2.16\, r_s$. The result is in its unit.

    Examples
    --------
    >>> import galax.orbits.dynamical_friction as df
    >>> df.zentner_bullock2003_sigma(20.0, 20.0, 200.0)
    Array(132.31292517, dtype=float64, weak_type=True)

    """
    x = r / r_s
    return v_max * 1.4393 * jnp.power(x, 0.354) / (1 + 1.1756 * jnp.power(x, 0.725))
