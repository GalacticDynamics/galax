---
description:
  How galax.interop.expcode maps EXP's spherical and cylindrical basis-function
  expansions onto galax potentials, and how closely the result matches EXP.
---

# EXP expansions in galax

[EXP](https://github.com/EXP-code/EXP) represents a simulated halo or galaxy as
a basis-function expansion.
[`load_spherical`][galax.interop.expcode.load_spherical] reads a spherical
expansion from EXP's files and
[`load_cylindrical`][galax.interop.expcode.load_cylindrical] a cylindrical one,
used for disks. Both return an ordinary galax potential, evaluated in JAX. This
page explains how EXP's conventions map onto galax, where the two differ, and by
how much. It takes the spherical expansion first;
[Cylindrical expansions](#cylindrical-expansions) says what changes for a disk,
and the sections after it hold for both unless they say otherwise. For the steps
to load a file, see
[How to load an EXP expansion](../how-to/load-an-exp-expansion.md).

## The three files of a sphere

EXP's spherical basis (`SLGridSph`) is a set of radial functions $u_{nl}(r)$,
the Sturm-Liouville eigenfunctions of a spherical model. EXP tabulates them once
and keeps the table in an HDF5 basis cache. The cache stores each eigenfunction
`ef`, divided by the model's potential $\Phi_0$, and its eigenvalue `ev`. EXP
builds the basis at each knot as

$$
u_{nl}(r_i) = \mathrm{ef}_l[n, i] \, \Phi_0(r_i) / \sqrt{\mathrm{ev}_l[n]}
$$

(`SLGridSph::get_pot` in `exputil/SLGridMP2.cc`). So the loader needs the model
file too, to read $\Phi_0$. The cache records only the path the model had when
the cache was built, so the loader compares file names and warns when they
differ.

The coefficients are in a third file, written by EXP's N-body code or by pyEXP.
It holds one group of complex coefficients per saved time, with the time, the
expansion centre and a rotation matrix as attributes.

## From EXP's expansion to galax's

EXP evaluates the expansion (`Spherical::sph_eval` in `expui/BiorthBasis.cc`) as

$$
\Phi(x) = \frac{g}{s} \sum_{lmn} N_{lm} c_m P_l^m(\cos\theta)
    [a_{lmn} \cos m\phi + b_{lmn} \sin m\phi] \, u_{nl}(r / s),
$$

at $x$ minus the snapshot's centre. Here $g$ is the run's value of the
gravitational constant (see [Units](#units)), $s$ is the file's `scale`,
$a + ib$ is the stored coefficient, $N_{lm} = \sqrt{(2l+1)(l-m)!/(4\pi(l+m)!)}$,
and $c_m = \sqrt{2}$ for $m > 0$ and 1 for $m = 0$. $P_l^m$ carries the
Condon-Shortley phase.

galax's `SphericalBasisPotential` uses the spherical harmonics
$Y_l^m = N_{lm} P_l^m(\cos\theta) e^{im\phi}$, with the same normalisation and
phase. The loader therefore sets their cosine and sine coefficients to
$S_{nlm} = c_m a_{lmn}$ and $T_{nlm} = c_m b_{lmn}$, scales the knot radii by
$s$, and scales the basis by $g/s$. It builds the potential from EXP's own
tables and fits only the spline through them.

## Between and beyond the knots

Between knots, EXP interpolates the eigenfunction table and the model's
potential at the knots separately, each linearly in its mapped radius $\xi$, and
multiplies them. It reads the model's potential at the knots by linear
interpolation in $r$, and the loader does the same. galax fits a cubic spline in
$\ln r$ through the same knot values, so galax and EXP agree at the knots and
differ slightly between them. The spline is least accurate where the knots are
far apart in $\ln r$. For EXP's default mapping (`cmap = 1`) that is near both
ends of the table; for `cmap = 0` it is near the inner end; for `cmap = 2` the
knots are uniform in $\ln r$.

Past the outermost knot, at $s$ times the cache's `rmax`, galax continues each
term as $r^{-(l+1)}$, the vacuum solution. EXP's N-body code switches to the
same continuation at `rmax` itself, which is the same radius only when $s = 1$.
pyEXP extrapolates the table linearly in $\xi$ instead. Inside the innermost
knot galax continues each term as $r^l$, and pyEXP again extrapolates linearly.
An orbit that stays between the innermost and outermost knots never reaches
these continuations.

## Cylindrical expansions

EXP's disk basis (`EmpCylSL`) is a set of functions of $R$ and $z$ for each
azimuthal order $m$. EXP finds them from a model disk, as the combinations of
spherical basis functions that describe it best, and tabulates each one on an
$(R, z)$ grid in the basis cache. The cache is self-contained, so
`load_cylindrical` takes two files: the cache and the coefficients.

EXP evaluates the expansion (`EmpCylSL::accumulated_eval` in
`exputil/EmpCylSL.cc`) as

$$
\Phi(x) = g \sum_{mn} \left[ a_{mn} \cos m\phi \, \Phi^c_{mn}(R, z)
    + b_{mn} \sin m\phi \, \Phi^s_{mn}(R, z) \right],
$$

at $x$ minus the snapshot's centre, with $a + ib$ the stored coefficient and
$\Phi^c$ and $\Phi^s$ the cosine and sine tables in the cache. The tables hold
the potential with its sign and normalisation, including the $\sqrt{2}$ for
$m > 0$ that the spherical loader has to put in by hand. galax's
[`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential] sums
the same series, so its coefficients are $S_{nm} = a_{mn}$ and $T_{nm} = b_{mn}$
and its tables are $g$ times EXP's. EXP averages the model disk over `pnum`
azimuthal nodes when it builds the basis. With the default of one node the sine
tables equal the cosine ones, and the loader keeps one copy. With more nodes
they can differ, and then the loader keeps both.

The grid is uniform in a mapped radius and a mapped height (`xi_to_r` and
`y_to_z`), and reaches $R_t = a\,$`rmax`$/\sqrt{2}$ in $R$ and in $|z|$, where
$a$ is the cache's radial scale `ascl`. It starts just off the axis, at
$a\,$`rmin`. galax's grid starts on the axis, so the loader replaces the first
row by one at $R = 0$: zero for $m > 0$, and for $m = 0$ the parabola in $R$
through the first two rows. This also drops a wrong node. For $m > 0$, EXP
v7.10.1 stores zero at $z = 0$ in its first row, where the value should be close
to those on either side, and a spline through that zero would spoil the force
near the centre. The $m = 0$ values at that node are slightly off too, and the
loader keeps them. So the force within about $0.01 a$ of the centre is not
reliable, in EXP or in galax.

EXP keeps separate tables of the potential and the two force components, and
interpolates each of them bilinearly between nodes. So its force is not exactly
the gradient of its potential, and it has a kink at every cell edge. galax fits
one bicubic spline through the potential tables and differentiates it. The two
potentials agree at the nodes, and where the nodes resolve the disk the forces
differ by EXP's interpolation error. They do not resolve it far from the plane
when the cache was made with `cmapz = 2`. For EXP's default scales the outermost
cell in $z$ then runs from about 1 to 14 disk scale lengths, and neither
interpolation is accurate in it, in the potential or the force. EXP's force can
be off by a factor of a few. galax's can be further off, and its radial part can
point outward. Do not use either potential there. The loader warns about such a
cache and names the heights. EXP's default, `cmapz = 1`, does not have this
problem. With `cmapz = 0` the heights are evenly spaced, so a thin disk needs
many more of them.

The loader does not read the force tables. EXP up to v7.10.1 also has an error
in them: a cache made by a single process, as pyEXP usually makes it, holds the
$R$ force where the sine terms' $z$ force should be
(`EmpCylSL::compute_even_odd` and `EmpCylSL::compute_eof_grid`). EXP's own
vertical force is then wrong wherever the $\sin m\phi$ terms matter, and galax's
is not.

pyEXP's `getAccel` up to v7.10.1 has another error for a cylindrical basis: it
adds the torque $-\partial\Phi/\partial\phi$ where the azimuthal force
$-R^{-1}\,\partial\Phi/\partial\phi$ belongs (`Cylindrical::computeAccel` in
`expui/BiorthBasis.cc`). The N-body code divides by $R$, as galax does. If you
compare accelerations with pyEXP yourself, divide its azimuthal component by $R$
first, with $R$ measured from the expansion centre.

Past the edge of the grid, galax continues each term as a sum of multipoles that
decay as $r^{-(l+1)}$, fitted to the tables on the edge. pyEXP returns zero for
$r > R_t$. EXP's N-body code goes over smoothly from the expansion to $-M/r$
between $r = 0.75 R_t$ and $R_t$, with $M$ the component's mass inside `rcylmax`
scale lengths. Orbits that go beyond $0.75 R_t$ can therefore differ from the
run's own.

## Units

EXP works in units where the gravitational constant is a fixed number: 1, unless
the coefficient file's `Units` table records another value. A length and a mass
scale then fix the time unit as $\sqrt{g L^3 / (G M)}$, with $g$ the run's value
of the constant and $G$ its physical value. For a run in kpc and
$10^{10}\,M_\odot$ with $g = 1$, that is 4.71483 Myr.
[`exp_units`][galax.interop.expcode.exp_units] builds this unit system. It takes
the time from the file's `time` scale when there is one, then from a velocity
scale, and computes it from $g$ only when neither is recorded.

pyEXP records the scales in the `Units` table, and EXP's N-body code writes
`"none"` for each of them. When the file records scales, the length unit passed
to a loader must be the recorded one, and its time unit the one that the
recorded time, velocity or mass fixes. A unit system with other scales would
relabel the numbers without converting them, so the loader raises an error. When
the file records no scales, the loader cannot check them, and the units you pass
define the run.

## Snapshots and time

The loaders read the snapshot groups the way pyEXP does (`SphCoefs` and
`CylCoefs` in `expui/Coefficients.cc`). They read groups up to the file's
`count`, so groups left over from an unfinished write are ignored. They round
each time to 8 decimals, sort the snapshots by time, and keep the later group
when two have the same rounded time. `snapshots=` then picks among them by
position in that time order.

With several snapshots, the coefficients and the centre are linear in time
between the snapshot times, as in pyEXP's `AllTimeAccel`. Outside the first and
last snapshot times the potential is NaN, where pyEXP raises an error. NaN keeps
the potential usable under `jax.jit` and `jax.vmap`, and makes an orbit that
runs past the simulation easy to spot. With one snapshot the potential does not
depend on time.

Because the potential is linear in time within each interval, its time
derivative is the slope of that interval. A float32 time can round to just
outside the run. For a run from $t = 0.7$ to $100.3$, both ends do: in float32,
0.7 rounds down and 100.3 rounds up. A time that lies outside an end by at most
4 float32 epsilons times the largest absolute snapshot time is moved onto that
end. The move keeps the derivative with respect to time, so `jax.grad` in $t$ at
an end snapshot gives the slope of the end interval, not NaN.

## The expansion centre

Each snapshot records the expansion centre, and EXP evaluates the expansion at
$x$ minus that centre. When any centre is non-zero, the loader wraps the
`SphericalBasisPotential` or `CylindricalBasisPotential` in a
`TranslatedPotential` whose translation is the centre, linear in time like the
coefficients. When every centre is zero it returns the potential alone. A
missing centre is taken as zero, as in EXP.

Snapshots also carry a `Rotation` matrix. The loader accepts only the identity
and raises `NotImplementedError` for any other. Rotating expansions need a
time-dependent rotation about any axis, and `galax.potential` only has one about
$z$, [`ops.ZRotation`][galax.potential.ops.ZRotation].

## Basis flags

For a spherical basis, the flags `NO_L0`, `NO_L1`, `EVEN_L`, `EVEN_M` and
`M0_ONLY` make EXP skip terms when it evaluates an expansion, although their
coefficients are still in the file. EXP's N-body code saves the basis
configuration in the coefficient file's `config` attribute, so the loader reads
the flags from it and drops the same terms. pyEXP's coefficient files do not
record the flags. For coefficients made with pyEXP from a basis with these
flags, the loader keeps those terms. pyEXP's `N1` and `N2`, which limit the
radial orders it evaluates, are not recorded in its files either, so the loader
does not apply them.

A cylindrical basis has two such settings: `EVEN_M` drops the odd $m$, and
`mlim` drops the $m$ above it. The loader applies both when the file records
them. EXP's GPU code up to v7.10.1 applies only `mlim` to a cylindrical basis
(`src/cudaCylinder.cu`), so a GPU run with `EVEN_M` also felt the odd $m$, which
galax drops.

With `EVEN_M`, EXP up to v7.10.1 evaluates a sphere's terms with even $m \geq 2$
wrongly. The CPU code (pyEXP, and N-body runs without a GPU) uses the
coefficients of a lower $m$, and the GPU code uses the azimuthal angle
$(m/2)\phi$. galax evaluates each term with its own coefficients and angle. When
the file records `EVEN_M` and keeps terms with $m \geq 2$, `load_spherical`
warns that its result differs from EXP's. The bug was reported as
[EXP#232](https://github.com/EXP-code/EXP/issues/232) and fixed on EXP's
development branch by [EXP#233](https://github.com/EXP-code/EXP/pull/233), which
is not in a release yet.

## How closely galax matches EXP

The package's tests bound the differences, each relative to the largest value on
the sample of points. For a sphere:

| Compared with                                                      | Potential | Acceleration |
| ------------------------------------------------------------------ | --------- | ------------ |
| A Hernquist SCF potential, for a 400-knot cache, $0.05 < r/s < 20$ | 5e-6      | 2e-5         |
| pyEXP itself, two unit systems with a moving centre                | 1e-5      | 5e-4         |
| The float64 result, loaded and evaluated in float32                | 1e-6      | 1e-4         |

For a disk:

| Compared with                                                     | Potential | Acceleration |
| ----------------------------------------------------------------- | --------- | ------------ |
| A closed-form disk series, for a cache with $112 \times 96$ cells | 1e-4      | 1e-3         |
| pyEXP itself, $128 \times 128$ cells, $0.05 < r/a < 10$           | 5e-4      | 1e-2         |
| The float64 result, loaded and evaluated in float32               | 1e-5      | 1e-3         |

Most of the difference from pyEXP comes from EXP's side. For a sphere it
interpolates the eigenfunctions and $\Phi_0$ linearly between knots and takes
the force from a three-point derivative, where galax differentiates the spline.
For a disk it interpolates the tables bilinearly. The disk comparison divides
pyEXP's torque by $R$ first. It also corrects the sine terms' vertical force
tables in the cache when the sine and cosine tables are equal, and leaves out
the vertical force when they differ, since EXP's own is wrong. The comparisons
with pyEXP run only where pyEXP is installed, which it is not in CI. The SCF
bound depends on the number of knots in the cache and grows towards the ends of
the table.

## Bases the loader cannot tell apart

The loaders refuse coefficients that name another basis of the N-body code (the
Bessel basis for a sphere, `FlatDisk` and `CBDisk` for a disk) or one of pyEXP's
field bases. pyEXP writes no basis name for the coefficients it computes, nor
for cylindrical ones it reads and writes again, so coefficients from its Bessel
and flat-disk bases load without an error. Pass only coefficients made with the
cache's own basis.
