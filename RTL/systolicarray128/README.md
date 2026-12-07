# 128×128 weight-stationary array

Each PE holds one BF16 weight. The array multiplies BF16 operands and accumulates in FP32. The input, weight, and output SRAMs provide 5, 5, and 10 MiB, respectively, with two ping-pong banks each.

## Reproduce the array report

From the DyCache root with the [shared environment](../../README.md#setup) active, run the three evidence commands.

```bash
python -B RTL/systolicarray128/ae/reproduce.py verify
python -B RTL/systolicarray128/ae/reproduce.py report --work RTL/ae-work/ws128-reference
python -B RTL/systolicarray128/ae/reproduce.py unpack --work RTL/ae-work/ws128-raw
```

The report writes `results/ws128.csv` and `results/ws128.json` within its work directory. The mesh and SRAM report areas sum to **68.68457 mm²** after expanding the reduced ILMs to the full blocks. The mesh setup slack is **+46.4 ps**. The raw archives contain reports, logs, netlists, and ILMs.

## Run array simulation and synthesis

Install the tools and configure the PDK as specified in the [RTL guide](../README.md#run-rtl-simulation-and-synthesis). Run the tool check and build from the DyCache root.

```bash
python -B RTL/systolicarray128/ae/reproduce.py doctor
python -B RTL/systolicarray128/ae/reproduce.py full --work RTL/ae-work/ws128-fresh --cpus 16
```

The `rtl` phase checks all 16,384 outputs against an independent golden result. Its default memory depth is 10,240. The `synthesis` phase maps the FMA leaf, the mesh, the SRAM buffers, and the chip at a 1.428 ns clock target.
