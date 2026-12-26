# Float range checks

This module checks whether a potential stays inside the range of a float dtype.
Each kernel notes the highest powers of a length, a mass and other units it
forms, and `fits_dtype` checks a potential's parameters against those notes. The
[precision explanation](../../../explanation/precision.md) says when this
matters.

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| [`precision.fits_dtype`][galax.potential.precision.fits_dtype] | Check ``pot``'s values against the notes of its module's kernels. |
| [`precision.Powers`][galax.potential.precision.Powers] | The highest powers of a length and a mass that a kernel forms. |
| [`precision.powers_of`][galax.potential.precision.powers_of] | Return the `Powers` note of ``fn``'s return annotation, or `None`. |
| [`precision.dtype_bound`][galax.potential.precision.dtype_bound] | Return the largest ``\|log10\|`` of a value raised to its power in ``dtype``. |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
