# Reference files of the spray tests

`time_map/` holds the streams `test_time_map_matches_base` compares with, one
text file per case, written with `%.17e`. They are the values of #1195's code,
from before a `Uniform` lattice's times came from its scalars, so they pin the
time map against that base.

The test compares at rtol 1e-9 and not at round-off. One ulp of change in an
input moves the outputs by less than 5e-10 relative, and XLA fuses operations
and uses fused multiply-add differently on the macOS arm64 machine that wrote
these files than on Linux x86, where CI runs. The tolerance of 1e-9 is above
that bound. The live comparison `test_uniform_map_matches_its_lattice` checks
the same map against its own lattice array at round-off on whatever machine runs
it.
