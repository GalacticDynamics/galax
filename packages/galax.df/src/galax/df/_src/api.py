"""The abstract functions of `galax.df`, with their docstrings.

The methods are in the modules of the anisotropy models, the Jeans equation and
the distribution functions. The reference pages show the docstrings here.
"""

__all__ = [
    "aperture_velocity_dispersion",
    "beta",
    "density",
    "distribution_function",
    "log_jeans_factor",
    "mean_velocity",
    "projected_mean_velocity",
    "projected_velocity_dispersion",
    "radial_velocity_dispersion",
    "tangential_velocity_dispersion",
    "velocity_dispersion_tensor",
]

from typing import TYPE_CHECKING, Any

from plum import Dispatcher, dispatch

if TYPE_CHECKING:
    from .anisotropy import AbstractAnisotropy

# Not plum's shared dispatcher, which merges functions by name: `density` would
# become `galax.potential.density`, whose methods take a call that leaves out the
# time and raise an error that doesn't name this one.
df_dispatch = Dispatcher(warn_redefinition=True)


@dispatch.abstract
def beta(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the anisotropy $\beta(r)$ of `model` at radius `r`.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc"))
    >>> gdf.anisotropy.beta(model, u.Q([1.0, 2.0, 4.0], "kpc"))
    Array([0.2, 0.5, 0.8], dtype=float64)

    """


@dispatch.abstract
def log_jeans_factor(model: "AbstractAnisotropy", r: Any, /) -> Any:
    r"""Return the log of the Jeans integrating factor of `model` at radius `r`.

    $g(r) = \exp \int 2 \beta(r) / r \, dr$, so that the spherical Jeans
    equation reads $d(g \nu \sigma_r^2)/dr = -g \nu \, d\Phi/dr$. $\ln g$ is
    defined up to an additive constant, which depends on the model (and, for
    `Constant`, on the length unit), so only its differences are meaningful.

    `r` is a Quantity, or an array in the units of the model's radii. A
    Quantity `r` needs the model's radii as Quantities. The result is a bare
    array.

    Examples
    --------
    For `OsipkovMerritt`, $g(r) = r^2 + r_a^2$:

    >>> import jax.numpy as jnp
    >>> import galax.df as gdf

    >>> model = gdf.anisotropy.OsipkovMerritt(2.0)
    >>> lng = gdf.anisotropy.log_jeans_factor(model, jnp.array([1.0, 2.0]))
    >>> jnp.exp(lng[1] - lng[0])
    Array(1.6, dtype=float64)

    """


@df_dispatch.abstract
def distribution_function(*args: Any, **kwargs: Any) -> Any:
    r"""Return the distribution function $f$ at points in phase space.

    Overloads:

    - `distribution_function(potential, df, q, p, t, /, *, order=96)`
    - `distribution_function(potential, df, w, /, *, order=96)`

    `q` and `p` are positions and velocities from the centre: Cartesian
    Quantities or arrays in the units of `potential` of shape `(..., 3)`, or two
    coordinax vectors of the same shape. `t` is the time. The batch shapes
    broadcast. `w` is a phase-space coordinate, which carries its own time.

    The result is in the tracer's mass density per velocity cubed, a Quantity if
    `q` is one. $f = 0$ for unbound stars. A DF with $\beta_0 > 0$ diverges
    as $L \to 0$.

    The energy is measured from $\Phi(\infty)$, which is
    $\Phi(r) + \int_r^\infty (d\Phi/dr') \, dr'$. The integral is a
    Gauss-Legendre rule of fixed `order`, so the gradient of the potential is
    evaluated `order` times for each point. It needs $r > 0$: at the centre itself
    the result is NaN. Below $10^{-3}$ scale radii raise `order`: at the default
    the result can be inaccurate or NaN there, even with an accurate table.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), t)
    >>> df = gdf.solve(problem, method)

    >>> q = u.Q([8.0, 0, 0], "kpc")
    >>> p = u.Q([[0, 220.0, 0], [0, 900.0, 0]], "km/s")
    >>> f = gdf.distribution_function(pot, df, q, p, t)
    >>> f.uconvert("Msun s3 / (kpc3 km3)").round(4)
    Q([0.1339, 0.    ], 's3 solMass / (km3 kpc3)')

    >>> w = gc.PhaseSpaceCoordinate(q=q, p=p[0], t=t)
    >>> gdf.distribution_function(pot, df, w).uconvert(
    ...     "Msun s3 / (kpc3 km3)").round(4)
    Q(0.1339, 's3 solMass / (km3 kpc3)')

    """


@df_dispatch.abstract
def density(*args: Any, **kwargs: Any) -> Any:
    r"""Return the density $\nu = \int f \, d^3v$ of a distribution function.

    `density(potential, df, q, t, /, *, order=192)`

    `q` is a position from the centre: a coordinax vector, or a Quantity or an
    array in the units of `potential` of shape `(..., 3)`. The result is a mass
    density, a Quantity if `q` has units, and NaN at the centre itself.

    The potential must be the one that `df` was made for. The result is then the
    density of the tracer in its `galax.df.CuddefordProblem`, to the accuracy of
    the table and of the Gauss-Legendre rules of `order` nodes used here. Below
    $10^{-4}$ scale radii raise `order`: at the default the result can be
    inaccurate or NaN there, even with an accurate table.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), t)
    >>> df = gdf.solve(problem, method)
    >>> q = u.Q([8.0, 0, 0], "kpc")
    >>> gdf.density(pot, df, q, t).round(-1)
    Q(34112430., 'solMass / kpc3')
    >>> gp.density(pot, q, t).round(-1)
    Q(34112430., 'solMass / kpc3')

    """


@df_dispatch.abstract
def radial_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return the radial velocity dispersion $\sigma_r$ of a spherical population.

    Overloads:

    - `radial_velocity_dispersion(potential, stars, r, t, /, *, order=96)`: for a
      `galax.df.SphericalTracer`, from the Jeans equation
    - `radial_velocity_dispersion(potential, df, r, t, /, *, order=192)`: for a
      `galax.df.SphericalDF`, from its integrals over velocity

    The two agree for the same tracer in the same potential, up to the error of
    the table that holds the distribution function. For a DF raise `order` at
    small radii, as for `galax.df.density`. The equation, limits and accuracy
    below are for a tracer.

    For a tracer of density $\nu$ with anisotropy $\beta(r)$ in the potential
    $\Phi$, the Jeans equation gives

    $$
    \sigma_r^2(r) = \frac{1}{g(r) \nu(r)}
        \int_r^\infty g(r') \nu(r') \frac{d\Phi}{dr'} \, dr' ,
    $$

    with the integrating factor $g(r) = \exp \int 2 \beta(r) / r \, dr$ from
    `galax.df.anisotropy.log_jeans_factor`. For a constant $\beta$,
    $g(r) = r^{2\beta}$.

    This assumes spherical symmetry: $\nu$ and $d\Phi/dr$ are evaluated along
    the positive $x$ axis.

    The integral is computed by Gauss-Legendre quadrature of fixed `order` after
    the substitution $r' = r (1 - s)^{-4}$, which maps $[r, \infty)$ to
    $s \in [0, 1)$. The map scales with $r$, so at radii far inside the scale
    radius the nodes that resolve the scale radius are few and the error grows.
    It also grows at every radius when the integrand falls off slowly. For a
    tracer $\nu \propto r^{-\gamma}$ in a potential with a flat rotation curve
    the integrand falls off as $r'^{2\beta - \gamma - 1}$, so the integral
    converges only for $\beta < \gamma / 2$, with $\beta$ the anisotropy at
    large radii. Near that limit, for example $\gamma = 2$ with $\beta$ near 1,
    the default order is not accurate, and a higher `order` brings the error
    back down in float64 only slowly. At and beyond the limit $\sigma_r$ is
    infinite, and the result grows with `order` instead of converging. For a
    model whose $\beta$ nears its outer value only far outside $r$ that growth
    can be too small to see, so check $\beta < \gamma / 2$ at large radii
    directly.

    The result has the precision of `r` and `t`, unless the potential, the
    density or the anisotropy model holds a float64 array. The quadrature nodes
    are in the dtype of `r` and `t`, so such a float64 result from float32
    inputs is accurate to float32. In float32 use the default order. Its last
    node is at $r' \approx 2 \times 10^{15} r$, so the density and gradient must
    stay finite that far out. In float32 `NFWPotential`, and so any
    model with an NFW halo, such as `MilkyWayPotential`, gives NaN beyond about
    $10^4$ in its length unit, which matters in parsecs: use float64 there. A
    higher order moves the last node further out and can overflow at any radius.
    Take gradients in float64: in float32 they can be NaN, or finite and wrong,
    even where $\sigma_r$ itself is accurate, for common models such as
    Hernquist, Plummer and Jaffe.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    stars, df
        The tracer or the distribution function. The tracer's density must be
        positive at `r`. For a constant anisotropy below $\beta \approx -100$ the
        default `order` loses accuracy, so raise it.
    r
        The radius, $r > 0$, a Quantity or an array in the units of
        `potential`. Any shape.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `r`.
    order
        The order of the Gauss-Legendre rules. At the default for a tracer, 96,
        the tests hold $\sigma_r$ for a Hernquist model with $\beta = 0$ and a Plummer
        model with $\beta$ of $-0.5$, $0$, $0.5$, $0.9$ and $1$ to a relative
        error below $10^{-10}$ for $r$ from $10^{-3}$ to $10^3$ scale radii.
        They do the same for a Plummer model with `OsipkovMerritt(a)`,
        `Cuddeford(-0.5, 2a)` and `BaesVanHese(-0.3, 0.5, a, 0.75)`, with $a$
        the scale radius. A sharp transition (large $\delta$) far outside $r$
        needs a higher `order`: `BaesVanHese(-0.3, 0.5, a, 5)` has an error
        below $10^{-4}$ at $r = 10^{-3} a$ at the default, and needs 256 for
        $10^{-10}$.

    Returns
    -------
    sigma_r
        The radial velocity dispersion, a Quantity in the velocity unit of
        `potential` if `r` is a Quantity, otherwise an array in it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    The particles of a halo, on isotropic orbits:

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> gdf.radial_velocity_dispersion(
    ...     pot, gdf.SphericalTracer(), u.Q(10, "kpc"), t
    ... ).uconvert("km/s")
    Q(193.26389664, 'km / s')

    A tracer with its own density and a constant, tangentially biased anisotropy:

    >>> density = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                               units="galactic")
    >>> stars = gdf.SphericalTracer(density, beta=-0.5)
    >>> r = u.Q([1, 5], "kpc")
    >>> gdf.radial_velocity_dispersion(pot, stars, r, t).uconvert("km/s")
    Q([118.94867941, 153.64411022], 'km / s')

    The same from a distribution function:

    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> df = gdf.solve(gdf.CuddefordProblem(pot, stars, t), method)
    >>> gdf.radial_velocity_dispersion(pot, df, r, t).uconvert("km/s").round(3)
    Q([118.949, 153.644], 'km / s')

    The same density with nearly isotropic orbits well inside 2 kpc and radial
    orbits well outside:

    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))
    >>> stars = gdf.SphericalTracer(density, beta=om)
    >>> gdf.radial_velocity_dispersion(pot, stars, r, t).uconvert("km/s")
    Q([193.67281107, 254.45591366], 'km / s')

    """


@df_dispatch.abstract
def tangential_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return $\sigma_\theta = \sigma_\phi$ of a spherical population.

    Overloads:

    - `tangential_velocity_dispersion(potential, stars, r, t, /, *, order=96)`
    - `tangential_velocity_dispersion(potential, df, r, t, /, *, order=192)`

    This is the dispersion of one tangential component,
    $\sigma_r \sqrt{1 - \beta(r)}$. The arguments, the result and its limits are
    those of `galax.df.radial_velocity_dispersion`. Where $\beta$ is close to 1 the
    subtraction loses digits, and in float32 the result can be inaccurate there.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    At the anisotropy radius of an Osipkov-Merritt model $\beta = 1/2$:

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(10, "kpc"))
    >>> stars = gdf.SphericalTracer(beta=om)
    >>> r, t = u.Q(10, "kpc"), u.Q(0, "Gyr")
    >>> gdf.radial_velocity_dispersion(pot, stars, r, t).uconvert("km/s").round(3)
    Q(251.946, 'km / s')
    >>> gdf.tangential_velocity_dispersion(pot, stars, r, t).uconvert("km/s").round(3)
    Q(178.153, 'km / s')

    """


@df_dispatch.abstract
def projected_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return the velocity dispersion along the line of sight.

    Overloads:

    - `projected_velocity_dispersion(potential, stars, R, t, /, *, order=96)`: for
      a `galax.df.SphericalTracer`, at the projected radius `R`
    - `projected_velocity_dispersion(potential, stars, xy, t, /, *, inclination,
      order=96)`: for a `galax.df.AxisymmetricTracer`, at the position `xy` on the
      sky

    The observer is far away, so the lines of sight are parallel.

    **For a spherical tracer** $R$ is the distance from the centre to a line of
    sight. The system is assumed to be spherical, so $\sigma_{\rm los}(R)$ is the
    same from every direction.

    For a tracer of density $\nu$ with anisotropy $\beta(r)$ and radial
    dispersion $\sigma_r$, seen at projected radius $R$ (Binney & Mamon 1982),

    $$
    \Sigma(R) \, \sigma_{\rm los}^2(R) = 2 \int_R^\infty
        \left( 1 - \beta(r) \frac{R^2}{r^2} \right)
        \frac{\nu(r) \, \sigma_r^2(r) \, r}{\sqrt{r^2 - R^2}} \, dr ,
    \qquad
    \Sigma(R) = 2 \int_R^\infty \frac{\nu(r) \, r}{\sqrt{r^2 - R^2}} \, dr .
    $$

    $\sigma_r$ is the one that `galax.df.radial_velocity_dispersion` gives for
    the same `potential` and `stars` from the Jeans equation, with the same
    assumption of spherical symmetry.

    Putting the Jeans solution for $\sigma_r^2$ into the first integral and
    swapping the order of integration leaves one integral of
    $\nu \, d\Phi/dr$ times a kernel, as in Mamon & Lokas (2005). The kernel is
    itself an integral of the anisotropy model, computed by quadrature, so any
    model works. Both rules have the fixed `order`: the density and the
    potential's gradient are evaluated `order` times for each `R`, and the
    anisotropy model about `order`$^2$ times.

    $\Sigma$ is finite only if $\nu$ falls off faster than $1/r$. If the rotation
    curve rises far out, $\nu \, r \, d\Phi/dr$ must do so too, or
    $\sigma_{\rm los}$ is infinite. Where $\Sigma$ is infinite the result can
    still look converged as `order` rises, so check that condition directly. The
    other conditions, and the behaviour at radii far inside the scale radius and
    in float32, are those of `galax.df.radial_velocity_dispersion`.

    **For an axisymmetric tracer** the result is the spread about the mean,
    $\sigma_{\rm los}^2 = \langle v_{\rm los}^2 \rangle - \langle v_{\rm los}
    \rangle^2$, with the mean from `galax.df.projected_mean_velocity`. With
    $l$ the distance along the line of sight, $R$ here the distance of a point on
    it from the symmetry axis, $\cos\phi = x / R$ and $i$ the inclination
    (Cappellari 2008),

    $$
    \Sigma \, \langle v_{\rm los}^2 \rangle = \int \nu \left[
        \langle v_z^2 \rangle \cos^2 i +
        \left( \langle v_R^2 \rangle \sin^2\phi +
               \langle v_\phi^2 \rangle \cos^2\phi \right) \sin^2 i
        \right] dl ,
    \qquad
    \Sigma = \int \nu \, dl .
    $$

    The moments are those of `galax.df.velocity_dispersion_tensor`, with the same
    assumptions, and the axes on the sky are described in
    `galax.df.projected_mean_velocity`. Here too $\Sigma$ is finite only if $\nu$
    falls off faster than $1/r$. With `kappa = 0` the result is
    $V_{\rm rms} = \langle v_{\rm los}^2 \rangle^{1/2}$, which does not depend on
    how fast the stars rotate.

    A line of sight can hide a place where the equations ask for a negative
    variance: such a place enters the integral as it is, and it gives NaN only if
    it makes the whole $\sigma_{\rm los}^2$ negative. So check the eigenvalues of
    `galax.df.velocity_dispersion_tensor` over the region of interest.

    Gradients of the mean velocity, and of the dispersion of a rotating tracer, can
    be wrong if $\langle v_\phi^2 \rangle - \langle v_R^2 \rangle$ changes sign on
    the line of sight, and a higher `order` does not cure it. In a Miyamoto-Nagai
    disc in its own potential that happens for $\beta_z > 0$. For a tracer with a
    rounder part, such as a bulge, it also happens for lower $\beta_z$. Fit
    $V_{\rm rms}$, which is the dispersion at `kappa = 0`, for the mass, the
    inclination and $\beta_z$. Then fit `kappa` to the mean velocity.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    stars
        The tracer, a `galax.df.SphericalTracer` or a
        `galax.df.AxisymmetricTracer`. The normalization of its density does not
        matter, unless $\nu$ is so small that it underflows in float32, but $\Sigma$
        must not be zero.
    R
        The projected radius for a spherical tracer, $R > 0$, a Quantity or an
        array in the units of `potential`. Any shape.
    xy
        The position on the sky for an axisymmetric tracer, a Quantity or an array
        in the units of `potential` of shape `(..., 2)`.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `R`, or against the batch shape of `xy`.
    inclination
        The angle between the line of sight and the symmetry axis, a Quantity or
        an array in the angle unit of `potential`: 0 is face-on and 90 degrees is
        edge-on. It broadcasts against the batch shape of `xy`. An axisymmetric
        tracer needs it, and a spherical one doesn't take it.
    order
        The order of the Gauss-Legendre rules. For a spherical tracer at the
        default, 96, the tests hold $\sigma_{\rm los}$ for an isotropic Plummer
        model to a relative error below $10^{-10}$ for $R$ from $10^{-3}$ to
        $10^3$ scale radii, and do the same for constant $\beta$ of $-0.4$,
        $0.3$, $0.9$ and $1$ and for `OsipkovMerritt(a)`, with $a$ the scale
        radius, at three radii from $10^{-2} a$ to $30 a$. A sharp transition in
        $\beta$ far outside $R$ needs a higher `order` than it does for
        $\sigma_r$.

        For an axisymmetric tracer the tests hold $V_{\rm rms}$ in a
        Miyamoto-Nagai disc with $b / a$ of 1, 0.1 and 0.01, $\beta_z$ of $-0.3$,
        0 and 0.2, and six inclinations from 5 to 90 degrees to a relative error
        below $10^{-5}$, at distances from $0.004 a$ to $10 a$ from the centre.
        For `kappa = 1` the error of $\sigma_{\rm los}$ is below $10^{-5}$ of
        $V_{\rm rms}$ for $\beta_z \leq 0$, and below $10^{-3}$ for
        $\beta_z = 0.2$. The memory grows with `order` times the number of
        positions.

    Returns
    -------
    sigma_los
        The line-of-sight velocity dispersion, a Quantity in the velocity unit
        of `potential` if `R` or `xy` is a Quantity, otherwise an array in it. For
        an axisymmetric tracer it is NaN at `xy = (0, 0)`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> density = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                               units="galactic")
    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))
    >>> stars = gdf.SphericalTracer(density, beta=om)
    >>> gdf.projected_velocity_dispersion(
    ...     pot, stars, u.Q([1, 5], "kpc"), u.Q(0, "Gyr")
    ... ).uconvert("km/s")
    Q([197.82531435, 149.44989652], 'km / s')

    A disc in this halo, seen 60 degrees from face-on. The dispersion with
    `kappa=0` is $V_{\rm rms}$:

    >>> disc = gp.MiyamotoNagaiPotential(m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"),
    ...                                  b=u.Q(0.3, "kpc"), units="galactic")
    >>> both = gp.CompositePotential(disc=disc, halo=pot)
    >>> xy, t = u.Q([[2.0, 0.5], [6, 1]], "kpc"), u.Q(0, "Gyr")
    >>> def sigma(kappa):
    ...     stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=kappa)
    ...     return gdf.projected_velocity_dispersion(
    ...         both, stars, xy, t, inclination=u.Q(60, "deg")
    ...     ).uconvert("km/s").round(2)
    >>> sigma(1.0)
    Q([68.28, 38.35], 'km / s')
    >>> sigma(0.0)
    Q([215.07, 285.48], 'km / s')

    """


@df_dispatch.abstract
def aperture_velocity_dispersion(*args: Any, **kwargs: Any) -> Any:
    r"""Return the velocity dispersion of a spherical tracer in a circular aperture.

    `aperture_velocity_dispersion(potential, stars, R_ap, t, /, *, order=96)`

    This is the line-of-sight velocity dispersion of all the tracer inside
    projected radius $R_{\rm ap}$, as a spectrum of the whole aperture measures
    it:

    $$
    \sigma_{\rm ap}^2(R_{\rm ap}) =
        \frac{\int_0^{R_{\rm ap}} \Sigma \, \sigma_{\rm los}^2 \, R \, dR}
             {\int_0^{R_{\rm ap}} \Sigma \, R \, dR} ,
    $$

    with $\Sigma$ and $\sigma_{\rm los}$ as in
    `galax.df.projected_velocity_dispersion`. For a tracer whose density
    falls off faster than $r^{-3}$, in a potential whose rotation curve is flat or
    falling far out, it tends in a very large aperture to the virial value, which
    does not depend on $\beta$.

    The integral over $R$ is done in closed form. The rest is computed as in
    `galax.df.projected_velocity_dispersion`, with separate rules inside and
    outside the sphere of radius $R_{\rm ap}$: the density and the potential's
    gradient are evaluated `2 * order` times for each `R_ap`, and the anisotropy
    model about `order`$^2$ times.

    The conditions and limits of `galax.df.projected_velocity_dispersion`
    apply. An aperture also contains the centre, where $\nu$ must be shallower than
    $r^{-3}$ and $\nu \, d\Phi/dr$ shallower than $r^{-4}$. Around a point mass
    the second condition needs $\nu$ shallower than $r^{-2}$. Near these limits
    the default order is not accurate, and a higher `order` brings the error
    down only slowly. At and beyond them the result has no meaning, even where
    it looks converged as `order` rises, so check the conditions directly.

    The first node is at $r \approx 4 \times 10^{-12} R_{\rm ap}$. In float32
    the density and gradient must stay finite that far in, which a point mass
    or a steep cusp can break in a small aperture.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    stars
        The tracer, a `galax.df.SphericalTracer`. The normalization of its
        density does not matter, unless $\nu$ is so small that it underflows in
        float32. It can be zero at `R_ap`, for an aperture larger than the
        tracer.
    R_ap
        The radius of the aperture, $R_{\rm ap} > 0$, a Quantity or an array in
        the units of `potential`. Any shape.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `R_ap`.
    order
        The order of the Gauss-Legendre rules. At the default, 96, the tests
        hold $\sigma_{\rm ap}$ for an isotropic Plummer model to a relative
        error below $10^{-10}$ for $R_{\rm ap}$ from $10^{-3}$ to $10^3$ scale
        radii. In a larger aperture the error grows: at $10^4$ scale radii it is
        below $10^{-6}$ at the default, and 256 brings it below $10^{-10}$.

    Returns
    -------
    sigma_ap
        The velocity dispersion in the aperture, a Quantity in the velocity unit
        of `potential` if `R_ap` is a Quantity, otherwise an array in it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> density = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                               units="galactic")
    >>> stars = gdf.SphericalTracer(density, beta=0.3)
    >>> gdf.aperture_velocity_dispersion(
    ...     pot, stars, u.Q(3, "kpc"), u.Q(0, "Gyr")
    ... ).uconvert("km/s")
    Q(163.31657441, 'km / s')

    """


@df_dispatch.abstract
def mean_velocity(*args: Any, **kwargs: Any) -> Any:
    r"""Return the mean velocity of a flattened population at a point.

    `mean_velocity(potential, stars, q, t, /, *, order=96)`

    The stars turn about the $z$ axis, with

    $$
    \langle v_\phi \rangle = \kappa
        \sqrt{\langle v_\phi^2 \rangle - \langle v_R^2 \rangle} ,
    $$

    where the two moments come from the axisymmetric Jeans equations given in
    `galax.df.velocity_dispersion_tensor`, and $\kappa$ is the field `kappa` of
    the tracer. Where the difference under the root is negative the mean velocity
    is 0, whatever $\kappa$ is. That is normal: a constant $\beta_z > 0$ makes it
    negative somewhere in every self-consistent Miyamoto-Nagai disc (De Deo,
    Ciotti & Pellegrini 2024), and a tracer rounder than the potential has it
    negative at $\beta_z = 0$.

    The gradient grows without limit close to the place where the rotation
    switches off. Gradients in $\kappa$ are not affected.

    Parameters
    ----------
    potential
        The potential $\Phi$, symmetric about the $z$ axis and the plane $z = 0$.
    stars
        The tracer, a `galax.df.AxisymmetricTracer`. Its density must be positive
        at `q`.
    q
        The position from the centre, with $z$ the symmetry axis: a coordinax
        vector, or a Quantity or an array in the units of `potential` of shape
        `(..., 3)`.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against the batch shape of `q`.
    order
        The order of the Gauss-Legendre rule. At the default, 96, the tests hold
        the mean velocity in a Miyamoto-Nagai disc with $b / a$ of 1, 0.1 and
        0.01 and $\beta_z = 0$ to a relative error below $10^{-5}$, for $R$ from
        $0.01 a$ to $10 a$ and $|z|$ up to $3 a$.

    Returns
    -------
    v
        The Cartesian mean velocity, of shape `(..., 3)`: a Quantity in the
        velocity unit of `potential` if `q` has units, otherwise an array in it.
        It is 0 on the $z$ axis and NaN at the centre.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> disc = gp.MiyamotoNagaiPotential(m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"),
    ...                                  b=u.Q(0.3, "kpc"), units="galactic")
    >>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                        units="galactic")
    >>> pot = gp.CompositePotential(disc=disc, halo=halo)
    >>> stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)
    >>> q, t = u.Q([8.0, 0, 0], "kpc"), u.Q(0, "Gyr")
    >>> gdf.mean_velocity(pot, stars, q, t)[1].uconvert("km/s").round(3)
    Q(217.311, 'km / s')

    """


@df_dispatch.abstract
def velocity_dispersion_tensor(*args: Any, **kwargs: Any) -> Any:
    r"""Return the velocity dispersion tensor of a flattened population at a point.

    `velocity_dispersion_tensor(potential, stars, q, t, /, *, order=96)`

    The tensor is $\langle v_i v_j \rangle - \langle v_i \rangle \langle v_j
    \rangle$ in Cartesian components. Along $R$, $\phi$ and $z$ it is diagonal,
    and the axisymmetric Jeans equations (Cappellari 2008) give

    $$
    \nu \langle v_z^2 \rangle =
        \int_z^\infty \nu \frac{\partial\Phi}{\partial z'} \, dz' ,
    \qquad
    \langle v_R^2 \rangle = b \langle v_z^2 \rangle ,
    \qquad
    b = \frac{1}{1 - \beta_z} ,
    $$

    $$
    \nu \frac{\langle v_\phi^2 \rangle - \langle v_R^2 \rangle}{R} =
        b \int_z^\infty \left(
            \frac{\partial\nu}{\partial R} \frac{\partial\Phi}{\partial z'} -
            \frac{\partial\nu}{\partial z'} \frac{\partial\Phi}{\partial R}
        \right) dz'
        + (1 - b) \, \nu \frac{\partial\Phi}{\partial R} .
    $$

    The second form is that of De Deo, Ciotti & Pellegrini (2024). The spread in
    $v_\phi$ is $\langle v_\phi^2 \rangle - \langle v_\phi \rangle^2$, with the
    mean from `galax.df.mean_velocity`.

    This assumes a steady state, symmetry about the $z$ axis and about the plane
    $z = 0$, and a velocity ellipsoid that lines up with $R$ and $z$ and has the
    same $\beta_z$ everywhere. With $\beta_z = 0$, no rotation and a spherical
    density in a spherical potential, it is $\sigma_r^2$ times the unit matrix.

    The equations can ask for a negative variance along $\phi$, and the tensor
    then holds it. That can happen for $|\kappa| > 1$ and for large $\beta_z$: above
    1/6 there is such a place in every self-consistent Miyamoto-Nagai disc (De
    Deo et al. 2024). For a tracer much rounder than the potential, such as a
    small bulge in a disc, it can happen at $\beta_z = 0$ too. A line of sight can
    hide it, so before you trust `galax.df.projected_velocity_dispersion` check
    that every eigenvalue of this tensor is positive over the region of interest.
    This is necessary and not sufficient: positive variances don't prove that a
    distribution function exists.

    Parameters
    ----------
    potential
        The potential $\Phi$, symmetric about the $z$ axis and the plane $z = 0$.
    stars
        The tracer, a `galax.df.AxisymmetricTracer`. Its density must be positive
        at `q`.
    q
        The position from the centre, with $z$ the symmetry axis: a coordinax
        vector, or a Quantity or an array in the units of `potential` of shape
        `(..., 3)`.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against the batch shape of `q`.
    order
        The order of the Gauss-Legendre rule. At the default, 96, the tests hold
        the tensor in a Miyamoto-Nagai disc of scale length $a$, whose scale height
        is 1, 0.1 and 0.01 times $a$, for $\beta_z$ of $-0.3$, 0 and 0.2, to
        $10^{-5}$ of the larger of
        $\langle v_z^2 \rangle$ and $\langle v_\phi^2 \rangle$, for $R$ from
        $0.01 a$ to $10 a$ and $|z|$ up to $3 a$.

    Returns
    -------
    tensor
        The Cartesian tensor, of shape `(..., 3, 3)`: a Quantity in the velocity
        unit of `potential` squared if `q` has units, otherwise an array in it.
        It is NaN at the centre.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> disc = gp.MiyamotoNagaiPotential(m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"),
    ...                                  b=u.Q(0.3, "kpc"), units="galactic")
    >>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                        units="galactic")
    >>> pot = gp.CompositePotential(disc=disc, halo=halo)
    >>> stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)

    On the $x$ axis the components along $x$, $y$ and $z$ are those along $R$,
    $\phi$ and $z$. With `kappa=1` the first two are equal:

    >>> q, t = u.Q([8.0, 0, 0], "kpc"), u.Q(0, "Gyr")
    >>> tensor = gdf.velocity_dispersion_tensor(pot, stars, q, t)
    >>> tensor.uconvert("km2/s2").round(1)
    Q([[264.7,   0. ,   0. ],
       [  0. , 264.7,   0. ],
       [  0. ,   0. , 211.8]], 'km2 / s2')

    Every variance is positive there:

    >>> bool((jnp.linalg.eigvalsh(tensor.ustrip("km2/s2")) > 0).all())
    True

    """


@df_dispatch.abstract
def projected_mean_velocity(*args: Any, **kwargs: Any) -> Any:
    r"""Return the mean velocity of a flattened population along the line of sight.

    `projected_mean_velocity(potential, stars, xy, t, /, *, inclination, order=96)`

    With $l$ the distance along the line of sight, $R$ the distance of a point on
    it from the symmetry axis, $\cos\phi = x / R$ and $i$ the inclination
    (Cappellari 2008),

    $$
    \Sigma \, \langle v_{\rm los} \rangle =
        \sin i \int \nu \, \langle v_\phi \rangle \cos\phi \, dl ,
    \qquad
    \Sigma = \int \nu \, dl ,
    $$

    with $\langle v_\phi \rangle$ from `galax.df.mean_velocity`. A positive result
    recedes from the observer.

    On the sky $x$ runs along the major axis and $y$ along the projected symmetry
    axis. With $x$ to the right and $y$ up, the line of sight points away from the
    observer, and between 0 and 90 degrees the $+z$ axis points up and away. So a
    positive `kappa` recedes at positive $x$. Face-on, the observer is on the $-z$
    side and sees a positive `kappa` turn clockwise.

    Where $\langle v_\phi^2 \rangle < \langle v_R^2 \rangle$ the mean velocity is
    0, and such places on the line of sight add nothing to the integral. A line of
    sight can also hide a negative variance, as
    `galax.df.projected_velocity_dispersion` explains.

    Gradients of the mean velocity, and of the dispersion of a rotating tracer, can
    be wrong if $\langle v_\phi^2 \rangle - \langle v_R^2 \rangle$ changes sign on
    the line of sight, and a higher `order` does not cure it. In a Miyamoto-Nagai
    disc in its own potential that happens for $\beta_z > 0$. For a tracer with a
    rounder part, such as a bulge, it also happens for lower $\beta_z$. The
    gradient in `kappa` is not affected. Fit $V_{\rm rms}$, which is
    `galax.df.projected_velocity_dispersion` at `kappa = 0`, for the mass, the
    inclination and $\beta_z$. Then fit `kappa` to the mean velocity.

    Parameters
    ----------
    potential
        The potential $\Phi$, symmetric about the $z$ axis and the plane $z = 0$.
    stars
        The tracer, a `galax.df.AxisymmetricTracer`. The normalization of its
        density does not matter, but $\Sigma$ must not be zero.
    xy
        The position on the sky, a Quantity or an array in the units of
        `potential` of shape `(..., 2)`.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against the batch shape of `xy`.
    inclination
        The angle between the line of sight and the symmetry axis, a Quantity or
        an array in the angle unit of `potential`: 0 is face-on and 90 degrees is
        edge-on. It broadcasts against the batch shape of `xy`.
    order
        The order of the Gauss-Legendre rules. At the default, 96, the tests hold
        the mean velocity for `kappa = 1` in a Miyamoto-Nagai disc with $b / a$ of
        1, 0.1 and 0.01, at six inclinations from 5 to 90 degrees and at distances
        from $0.004 a$ to $10 a$ from the centre. The error is below $10^{-5}$ of
        $V_{\rm rms}$ for $\beta_z$ of $-0.3$ and 0, and below $10^{-3}$ for 0.2.
        The memory grows with `order` times the number of positions.

    Returns
    -------
    v_los
        The mean velocity along the line of sight, a Quantity in the velocity unit
        of `potential` if `xy` is a Quantity, otherwise an array in it. It is NaN
        at `xy = (0, 0)`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> disc = gp.MiyamotoNagaiPotential(m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"),
    ...                                  b=u.Q(0.3, "kpc"), units="galactic")
    >>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                        units="galactic")
    >>> pot = gp.CompositePotential(disc=disc, halo=halo)
    >>> stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)

    The two sides of the disc, seen 60 degrees from face-on:

    >>> xy, t = u.Q([[-6.0, 1], [6, 1]], "kpc"), u.Q(0, "Gyr")
    >>> gdf.projected_mean_velocity(
    ...     pot, stars, xy, t, inclination=u.Q(60, "deg")
    ... ).uconvert("km/s").round(2)
    Q([-170.36,  170.36], 'km / s')

    """
