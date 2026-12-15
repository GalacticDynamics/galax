---
description:
  The orbit summaries in galax.orbits, namely pericenter, apocenter, zmax,
  eccentricity and estimate_period.
---

# Orbit summaries

The functions below reduce a sampled orbit to a few numbers. Each
[`AbstractOrbit`][galax.orbits.AbstractOrbit] has a method of the same name that
calls the function. For a guide to using them, see
[How to summarize an orbit](../../../how-to/summarize-an-orbit.md).

<!-- prettier-ignore-start -->
::: galax.orbits.pericenter
    options:
      show_root_heading: true

::: galax.orbits.apocenter
    options:
      show_root_heading: true

::: galax.orbits.zmax
    options:
      show_root_heading: true

::: galax.orbits.eccentricity
    options:
      show_root_heading: true

::: galax.orbits.estimate_period
    options:
      show_root_heading: true
      show_signature: false

::: galax.orbits.AbstractOrbit
    options:
      show_root_heading: true
      members:
        - pericenter
        - apocenter
        - zmax
        - eccentricity
        - estimate_period
<!-- prettier-ignore-end -->
