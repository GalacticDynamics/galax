# Reference files of the spray tests

`time_map/` holds the streams `test_time_map_matches_base` compares with, one
text file per case, written with `%.17e`. They are the values of #1195's code,
from before a `Uniform` lattice's times came from its scalars, so they pin the
time map against that base.

The test compares at rtol 1e-10 and not at round-off. One ulp of change in the
input moves the outputs by up to 3.9e-11, and XLA fuses operations and uses
fused multiply-add differently on the macOS arm64 machine that wrote these files
than on Linux x86, where CI runs. The tolerance of 1e-10 is above the largest
shift seen from a one-ulp change of the input, 3.9e-11. The live comparison
`test_uniform_map_matches_its_lattice` checks the same map against its own
lattice array at round-off on whatever machine runs it.
