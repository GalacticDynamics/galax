.. _galax-getting-started:

***************
Getting Started
***************

Welcome to the :mod:`galax` documentation!

.. TODO: in the paragraph below, switch the matplotlib link to :mod:`matplotlib`
.. when they add a top-level module definition

For practical reasons, this documentation generally assumes that you are
familiar with the Python programming language, including numerical and
computational libraries like :mod:`numpy`, :mod:`scipy`, and `matplotlib
<https://matplotlib.org/>`_. If you need a refresher on Python programming, we
recommend starting with the `official Python tutorial
<https://docs.python.org/3/tutorial/>`_, but many other good resources are
available on the internet, such as tutorials and lectures specifically designed
for `using Python for scientific applications <https://scipy-lectures.org/>`_.

On this introductory page, we will demonstrate a few common use cases for :mod:`galax`
and give an overview of the package functionality. For the examples
below, we will assume that the following imports have already been executed
because these packages will be generally required::

    >>> import unxt as u
    >>> import jax.numpy as jnp


Computing your first stellar orbit
==================================

One of the most common use cases for :mod:`galax` is to compute an orbit for a star
within a mass model for the Milky Way. To do this, we need to specify two
things: (1) the model of the Milky Way that we would like to use to represent
the mass distribution, and (2) the initial conditions of the star's orbit.

Mass models in :mod:`galax` are specified using Python classes that represent
standard gravitational potential models. For example, most of the standard,
parametrized gravitational potential models introduced in Binney & Tremaine,
*Galactic Dynamics* (2nd ed., Princeton University Press, 2008) are available
as classes in the :mod:`galax.potential` module. The standard Milky
Way model recommended for use in :mod:`galax` is the
:class:`~galax.potential.MilkyWayPotential`, which is a pre-defined,
multi-component mass model with parameters set to fiducial values that match the
rotation curve of the Galactic disk and the mass profile of the dark matter
halo. We can create an instance of this model with the fiducial parameters by
instantiating the :class:`~galax.potential.MilkyWayPotential` class without any
input::

    >>> import galax.potential as gp
    >>> mw = gp.MilkyWayPotential()
    >>> mw
    MilkyWayPotential(
      disk=MiyamotoNagaiPotential(...),
      halo=NFWPotential(...),
      bulge=HernquistPotential(...),
      nucleus=HernquistPotential(...),
      units=...,
      constants=...
    )

This model, by default, contains four distinct potential components as listed in
the output above: disk, bulge, nucleus, and halo components. You can configure
any of the parameters of these components, or create your own "composite"
potential model using other potential models defined in :mod:`galax.potential`,
but for now we will use the fiducial model as we defined it, the variable
``mw``.

All of the :mod:`galax.potential` class instances have a set of standard methods
that enable fast calculations of computed or derived quantities. For example,
we could compute the potential energy or the acceleration at a Cartesian
position near the Sun::

    >>> xyz = u.Q([-8., 0, 0], "kpc")
    >>> mw.potential(xyz, t=0).uconvert("kpc2 / Myr2")
    Q(-0.16440296, 'kpc2 / Myr2')
    >>> mw.acceleration(xyz, t=0)
    Q([ 0.00702262, -0. , -0. ], 'kpc / Myr2')

The values that are returned by most methods in :mod:`galax` are provided as
Astropy :class:`~astropy.units.Quantity` objects, which represent numerical data
with associated physical units. :class:`~astropy.units.Quantity` objects can be
re-represented in any equivalent units, so, for example, we could display the
energy or acceleration in other units::

    >>> mw.potential(xyz, t=0).uconvert("kpc2/Myr2")
    Q(-0.16440296, 'kpc2 / Myr2')
    >>> mw.acceleration(xyz, t=0)
    Q([ 0.00702262, -0. , -0. ], 'kpc / Myr2')

Now that we have a potential model, if we want to compute an orbit, we need to
specify a set of initial conditions to initialize the numerical orbit
integration. In :mod:`galax`, initial conditions and other positions in
phase-space (locations in position and velocity space) are defined using the
:class:`~galax.coordinates.PhaseSpacePosition` class. This class allows a number of
possible inputs, but one of the most common inputs are Cartesian position and
velocity vectors. As an example orbit, we will use a position and velocity that
is close to the Sun's Galactocentric position and velocity::

    >>> import galax.coordinates as gc
    >>> psp = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"),
    ...                             p=u.Q([13, 245, 8.], "km/s"))

By convention, I typically use the variable ``w`` to represent phase-space
positions, so here ``psp`` is meant to imply "initial conditions." Note that,
when passing in Cartesian position and velocity values, we typically have to
pass them in as :class:`~astropy.units.Quantity` objects (i.e., with units).
This is required whenever the potential class you are using has a unit system,
which you can check by calling the
:obj:`~galax.potential.AbstractPotential.units` attribute of your potential
object::

    >>> mw.units
    unitsystem(kpc, Myr, solMass, rad)

Here, our Milky Way potential model has a unit system with dimensional units.
Note that we could have used any length unit for the position and any velocity
unit for the velocity, because :mod:`galax` handles the unit conversions
internally.

Now with a potential model defined and a set of initial conditions, we are set
to compute an orbit! To do this, we use the numerical integration system defined
in :mod:`galax.dynamics.integrate`, via the
:func:`~galax.dynamics.evaluate_orbit` function, which takes the potential as
its first argument::

    >>> import galax.dynamics as gd
    >>> t = jnp.arange(0.0, 2.0, step=1/1000) # Gyr
    >>> orbit = gd.evaluate_orbit(mw, psp.w(units=mw.units), t=t)

By default, this uses Leapfrog integration, which is a fast, symplectic
integration scheme. The returned object is an instance of the
:class:`~galax.dynamics.Orbit` class, which is similar to the
:class:`~galax.coordinates.PhaseSpacePosition` but represents a collection of
phase-space positions at times::

    >>> orbit
    Orbit(
      q=CartesianPos3D( x=Q([-8.1 , ...], 'kpc'), ... ), p=CartesianVel3D(...),
      t=Q([...], 'Myr'), frame=SimulationFrame(), interpolant=None )

:class:`~galax.dynamics.Orbit` objects have many of their own useful methods for
performing common tasks, like plotting an orbit::

    >>> orbit.plot(['x', 'y'])  # doctest: +SKIP

.. plot::
    :align: center
    :context: close-figs
    :width: 60%

    import matplotlib.pyplot as plt
    import jax.numpy as jnp
    import unxt as u
    import galax.coordinates as gc
    import galax.dynamics as gd
    import galax.potential as gp

    mw = gp.MilkyWayPotential()
    psp = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"),
                                p=u.Q([13, 245, 8.], "km/s"))
    ts = u.Q(jnp.arange(0, 2_000, step=1), "Myr")
    orbit = gd.evaluate_orbit(psp, ts)

    orbit.plot(['x', 'y'])

:class:`~galax.dynamics.Orbit` objects by default assume and use Cartesian
coordinate representations, but these can also be transformed into other
representations, like Cylindrical coordinates. For example, we could
re-represent the orbit in cylindrical coordinates and then plot the orbit in the
"meridional plane"::

    >>> fig = orbit.cylindrical.plot(['rho', 'z'])  # doctest: +SKIP

.. plot::
    :align: center
    :context: close-figs
    :width: 60%

    fig = orbit.cylindrical.plot(['rho', 'z'])

.. TODO:
.. Or estimate the pericenter, apocenter, and eccentricity of the orbit::

..     >>> orbit.pericenter()
..     <Quantity 8.00498069 kpc>
..     >>> orbit.apocenter()
..     <Quantity 9.30721946 kpc>
..     >>> orbit.eccentricity()
..     <Quantity 0.07522087>

:mod:`galax.potential` ``Potential`` objects and :class:`~galax.dynamics.Orbit`
objects have many more possibilities, so please do check out the narrative
documentation for :mod:`galax.potential` and :mod:`galax.dynamics` if you would
like to learn more!


What else can ``galax`` do?
===========================

This page is meant to demonstrate a few initial things you may want to do with
:mod:`galax`. There is much more functionality that you can discover either
through the :ref:`tutorials <tutorials>` or by perusing the :ref:`user guide
<galax-user-guide>`. Some other commonly-used functionality includes:

* :ref:`Generating simulated "mock" stellar stream models <galax-mockstreams>`
* :ref:`Stellar stream and great circle coordinate systems <galax-coordinates>`
* :ref:`Transformations to action-angle coordinates <galax-actionangle>`
* :ref:`Nonlinear dynamics and chaos indicators <galax-nonlinear-dynamics>`


Where to go from here
=====================

The two places to learn more are the tutorials and the user guide:

* The :ref:`galax-tutorials` are narrative demonstrations of functionality that
  walk through simplified, real-world use cases for the tools available in
  ``galax``.
* The :ref:`galax-user-guide` contains more exhaustive descriptions of all of the
  functions and classes available in ``galax``, and should be treated more like
  reference material.


Precision
=========

:mod:`galax` follows the precision of its inputs. With ``jax_enable_x64`` on,
float32 positions and times give float32 results, and float64 inputs give
float64. A potential that holds a strongly typed float64 array (a NumPy float64
parameter, or a ``u.Q([1.5, 0, 0], "kpc")`` built from a list of floats), or a
float64 time, promotes the result to float64, as in JAX. Python numbers are
weakly typed and do not promote. An integer array becomes the default float
type (float64 with ``jax_enable_x64`` on), so an integer array time also
promotes.

The default ``G`` is weakly typed too, so it takes the dtype of what it meets.
With float64 positions and parameters given as float32 arrays, ``G * m`` is
rounded to float32, which moves a result by about 5e-8 relative (float64
parameters and float64 positions are unchanged).

Orbits follow the precision of the initial conditions and the times too: a
float32 orbit needs float32 arrays for them. A time given as a Python number or
a list (``ts``, or the end time) is made float64 by diffrax and promotes the
orbit to float64, as on main. The default
:class:`~galax.orbits.OrbitSolver` asks for ``rtol = atol = 1e-8``, which is
below the round-off of float32 (about 1e-7), so its step-size controller can
take very many steps, or reach ``max_steps``, for a float32 orbit. Use float64
initial conditions, or a looser controller:

.. code-block:: python

    import diffrax
    import galax.orbits as go

    solver = go.OrbitSolver(stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-5))

Float32 is fine in :mod:`galax`'s default units (kpc, Myr and Msun). In SI or
CGS units, masses such as ``1e41`` kg are outside the range of float32, so the
potential functions overflow or underflow and return zero or NaN. Use float64
inputs with those unit systems.
