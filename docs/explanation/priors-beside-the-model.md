---
description:
  Why galax keeps numpyro priors in a mapping next to a potential instead of
  inside it, and how this compares with numpyro's random_eqx_module and with
  unxts.interop.numpyro.unitful.
---

# Priors beside the model

[`gnp.sample`][galax.interop.numpyro.sample] takes a potential, or any object
that holds one, and a separate mapping from paths to distributions. The
potential never holds a distribution. This page explains that choice and how the
pieces fit with numpyro.

## One object, many fits

A galax potential is a description of a mass model: a profile, its parameter
values and a unit system. The same potential is used to compute an orbit, to
draw a contour plot, to build a distribution function and to fit data. If the
priors lived inside it, every one of those uses would have to know what to do
with a distribution in place of a number, and the potential would describe one
particular fit rather than the model.

Keeping the priors beside the potential leaves it as it is. The mapping says
which parameters a fit varies and how, and anything not named stays fixed at the
potential's value. Two fits of the same potential with different priors need two
mappings and one potential. A fitted model can ship the same way: a potential
with its best-fit values, and its priors and draws next to it.

The priors can be written for parameters anywhere in a larger object. A path
such as `"halo.m"` reaches into a composite potential, and `"pot.halo.m"` into a
dict or another object that holds it, so a fit can vary the potential and the
other parts of a model together.

## Names a reader recognizes

Sample sites are named by the path, under a prefix: `"mw/halo.m"`. That is how a
person refers to the parameter, and it is the name that appears in MCMC output,
in `numpyro.handlers.condition`, and in
[`gnp.from_draws`][galax.interop.numpyro.from_draws].

numpyro has its own way to put priors on an equinox module,
`numpyro.contrib.module.random_eqx_module`. It names each prior by the JAX key
path of an array leaf, and for a galax potential those paths follow how the
values are stored: the halo mass of `gp.MilkyWayPotential2022` is
`halo.m.value.value`. It also samples the stored number directly, in whatever
unit it is stored in, and treats every array leaf alike, so the gravitational
constant and a parameter look the same to it. `gnp.sample` stops at the
parameter, names it by its path, and reads the prior in a unit system it chooses
on purpose.

## Units chosen on purpose

A bare prior such as `dist.Normal(15.0, 1.0)` has no unit. `gnp.sample` reads it
in the unit system of the innermost object on the path that has one, found
through `unxt.unitsystem_of`. For a parameter of a potential in `galactic`
units, a length is read in kpc and a mass in Msun. This is the unit system the
potential computes in, so the draw is used as given and the MCMC output is in
the same units as the potential's own values.

A prior written in quantities, such as
`dist.Normal(u.Q(15, "kpc"), u.Q(1, "kpc"))`, carries its own units.
`gnp.sample` converts it to the same unit system with `unitful` from
`unxts.interop.numpyro`, a numpyro handler that strips the units of a
distribution's parameters in a given unit system. The sample site then holds a
bare number in kpc, exactly as for a bare prior, and the log density is per kpc.
So bare and quantity priors give the same sites and the same output, and you can
write whichever reads better.

When no object on the path has a unit system and the leaf has a dimension,
`gnp.sample` cannot know what unit a bare prior means, nor which unit system a
quantity prior should become bare numbers in. It raises an error that names the
path, rather than guess from the unit the value happens to be stored in.

## Plain functions

`gnp.sample` and `gnp.from_draws` are plain functions. galax registers most of
its functions with plum, so that one name works on many types. These two are
kept off that shared registry, because plum joins functions of the same name
across packages, and `sample` is a name other parts of galax will want for other
purposes.
