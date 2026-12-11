# Parameter / argument naming conventions

- `m_tot`: total mass
- `m`: characteristic or scale mass
- `r_s`: scale radius
- `q_y`, `q_z`: flattening (axis ratio) along the `y` or `z` axes with respect
  to the `x` axis. This is defined such that, e.g., `z_new = z / q_z`, so a
  value `q_z < 1` means that the `z` axis is shorter than the `x` axis.

# Docstrings

New docstrings are Markdown; see
[`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md#docstrings).
