---
description: Terms used in the galax documentation.
---

# Glossary of Documentation Terms

- **(`n`,)**: A parenthesized number followed by a comma denotes a tuple with
  one element. The trailing comma distinguishes a one-element tuple from a
  parenthesized `n`. This is from NumPy; see
  <https://numpy.org/doc/stable/glossary.html>.
- **number**: Any numeric type. eg float or int or any of the `numpy.number`.
- **-like**: Used to indicate an object of that type or one that can instantiate
  the type.
- **quantity-like**: A [`Quantity`][unxt.quantity.Quantity], or a value that
  `unxt.Quantity.from_` accepts together with a unit. Strings such as `"2 km"`
  are not accepted.
