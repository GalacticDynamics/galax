---
description: Terms used in the galax documentation.
---

# Glossary of Documentation Terms

- **(`n`,)**: A parenthesized number followed by a comma denotes a tuple with
  one element. The trailing comma distinguishes a one-element tuple from a
  parenthesized `n`. This is from NumPy; see
  <https://numpy.org/doc/stable/glossary.html>.
- **number**: Any numeric type. eg float or int or any of the `numpy.number`.
- **-like**: Used to indicate on object of that type or that can instantiate the
  type. E.g. [`Quantity`][astropy.units.Quantity]-like includes `"2 * u.km"`
  because `astropy.units.Quantity("2 * u.km")` works.
- **unit-like**: Must be an [`UnitBase`][astropy.units.UnitBase] (subclass)
  instance or a string or other instance parseable by
  [`Unit`][astropy.units.Unit].
- **quantity-like**: Must be an [`Quantity`][astropy.units.Quantity] (or
  subclass) instance or a string parseable by
  [`Quantity`][astropy.units.Quantity]. Note that the interpretation of units in
  strings depends on the class -- `Quantity("180d")` is 180 **days**, while
  `Angle("180d")` is 180 **degrees** -- so check the string parses as intended
  for `Quantity`.
- **coordinate-like**: A Coordinate-type object such as a
  [`BaseCoordinateFrame`][astropy.coordinates.BaseCoordinateFrame] subclass
  instance or a [`SkyCoord`][astropy.coordinates.SkyCoord] (or subclass)
  instance.
- **writable file-like object**: In the context of a
  [file-like object](https://docs.python.org/3/glossary.html#term-file-like-object)
  object, anything that supports writing with a method `write`.
- **readable file-like object**: In the context of a
  [file-like object](https://docs.python.org/3/glossary.html#term-file-like-object)
  object, anything that supports writing with a method `read`.
