---
description:
  galax.interop.numpyro, priors on any parameter of a galax object inside a
  numpyro model, and posterior draws turned back into galax objects.
---

# galax.interop.numpyro

`galax.interop.numpyro` puts [numpyro](https://num.pyro.ai) priors on the
parameters of galax potentials and of anything that holds them, and turns
posterior draws back into one batched galax object. Install it with the
`interop-numpyro` extra of `galax`. The examples import it as
`import galax.interop.numpyro as gnp`.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`sample`][galax.interop.numpyro.sample] | Return `tree` with the leaves named in `prior` drawn from it. |
| [`from_draws`][galax.interop.numpyro.from_draws] | Return `tree` with one leading draw axis on every array leaf. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->

## Paths

A path names one parameter, written the way you read the model: `"halo.m"` for
the halo mass of `gp.MilkyWayPotential2022`. Each segment is a key of a mapping,
a field of a galax object, or a key of a composite potential. Write the path to
the parameter, `"halo.m"`, which is also the site's name. A path can go on into
a part of a parameter, such as `"halo.m.slope"` for a
`galax.potential.params.Linear` mass. On a composite that has its own
`constants`, such as `gp.MilkyWayPotential2022`, a path to `"constants.G"`
writes the value into the composite and every component, so they agree;
`"halo.constants.G"` changes one component.

A path that names nothing raises a `KeyError` that lists the valid paths. Two
paths that overlap, such as `"halo"` and `"halo.m"`, raise a `ValueError`. A
mapping key that contains a dot, a static field such as `integration_order`, and
a property such as a transformed potential's `base` cannot be reached by a path.
Write the field instead: `"base_potential.constants.G"`, not `"constants.G"`, on
a `galax.potential.TransformedPotential`.

## Units

`gnp.sample` reads a bare prior in a unit system it finds along the path. It
walks from the root to the parameter and takes the unit system of the innermost
object for which `unxt.unitsystem_of` gives one. Potentials and densities give
their own `units`. With none on the path it uses the `units=` argument.

- A bare prior on a mass in a `galactic` potential is read in Msun, and one on a
  length in kpc, whatever unit the value was written in.
- A prior whose parameters are quantities, such as
  `dist.Normal(u.Q(15, "kpc"), u.Q(1, "kpc"))`, is converted to the same unit
  system with `unxts.interop.numpyro.unitful`. Either way, the sample site holds
  a bare number in the tree's own units.
- A prior on a parameter with a dimension, bare or in quantities, with no unit
  system on its path and no `units=`, raises a `ValueError` that names the path.
- A bare number in a tree with no unit system, such as an array in a plain dict,
  stays a bare number.
- numpyro's `LogNormal` has no unit rule in `unitful`, so give a log-normal
  prior bare. Give a prior on a dimension with no name, such as the mass per
  time of a `Linear` slope, bare too.
- An outer `unitful` around the whole model changes nothing: `gnp.sample`
  converts each prior with its own.

A draw goes back into the tree as a `galax.potential.params.Constant` for a
parameter, a quantity for a quantity, or a bare number, at the old leaf's
precision. An integer leaf becomes a float, so a draw is never truncated.

## Guides and background

- How-to:
  [put a prior on any parameter](../../../../how-to/put-a-prior-on-any-parameter.md).
- How-to:
  [use an orbit in a likelihood](../../../../how-to/use-an-orbit-in-a-likelihood.md).
- Tutorial:
  [fit a potential with numpyro](../../../../tutorials/fit-a-potential-with-numpyro.md).
- Explanation:
  [priors beside the model](../../../../explanation/priors-beside-the-model.md).
