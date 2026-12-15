---
description:
  The orbit summaries in galax.orbits, namely pericenter, apocenter, zmax,
  eccentricity and estimate_period.
---

# Orbit summaries

The functions below reduce a sampled orbit to a few numbers. Each
[`AbstractOrbit`][galax.orbits.AbstractOrbit] has a method of the same name that
calls the function.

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
