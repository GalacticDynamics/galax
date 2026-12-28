---
description:
  galax.interop.expcode, loaders for the basis-function expansions of the EXP
  N-body code.
---

# galax.interop.expcode

`galax.interop.expcode` reads the basis-function expansions that
[EXP](https://github.com/EXP-code/EXP) and pyEXP write, and returns galax
potentials. It needs neither of them. Install it with the `interop-expcode`
extra of `galax`.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`load_spherical`][galax.interop.expcode.load_spherical] | Load an EXP spherical expansion as a galax potential. |
| [`load_cylindrical`][galax.interop.expcode.load_cylindrical] | Load an EXP cylindrical (disk) expansion as a galax potential. |
| [`exp_units`][galax.interop.expcode.exp_units] | Build the galax unit system of an EXP run. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->

## Guides and background

- How-to: [load an EXP expansion](../../../../how-to/load-an-exp-expansion.md).
- Explanation:
  [EXP expansions in galax](../../../../explanation/exp-conventions.md), how the
  loaders map EXP's conventions onto galax, and how closely the result matches
  EXP.

## Not yet written

- A tutorial on orbits in an EXP run whose centre moves.
