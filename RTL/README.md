# DyCache RTL

The RTL includes a 128×128 BF16/FP32 weight-stationary systolic array, 20 MiB of ping-pong SRAM, a 128-lane FP32 vector unit, a streaming TopK engine, and the Rank-Kernel residency arithmetic.

## Reproduce Fig. 12 results

Run from the DyCache root with the [shared environment](../README.md#setup) active.

```bash
python -B RTL/ae/reproduce.py evidence --work RTL/ae-work/evidence
```

The workflow verifies the bundled files and writes the following outputs under `RTL/ae-work/evidence/results/`.

| Output | Contents |
| --- | --- |
| `hardware.csv`, `hardware.json`, `hardware.svg` | Component area and vectorless power from Genus, including one synthesized TopK engine |
| `paper-comparison.csv` | Report totals and the Fig. 12 projection |

The Genus reports include one TopK engine and sum to **74.03118 mm²** and **39.65930 W**. The Fig. 12 projection uses six TopK engine equivalents and **12.5 W** of assumed DRAM power. It gives **74.19 mm²** and **52.26 W** total, with **0.47%** added area and **0.34%** added power. Some component and inset percentages differ from the corresponding projected values.

To inspect the systolic-array synthesis logs, databases and mapped outputs, unpack the raw reports. Allow about 1.1 GiB in the work directory and temporary space for the joined archive.

```bash
python -B RTL/systolicarray128/ae/reproduce.py unpack --work RTL/ae-work/raw
```

## Run RTL simulation and synthesis

Use Synopsys VCS X-2025.06, Cadence Genus 25.10-p002_1, the corresponding licenses, and the TSMC N28 libraries for the 700 MHz flow. The setup corner is SSG 0.72 V at 125 °C. Allow at least 256 GB RAM and 26–28 hours with 16 CPUs.

With the tools on your PATH, point `N28_PDK_ROOT` to the installed PDK and run from the DyCache root.

```bash
export N28_PDK_ROOT=/path/to/pdk/N28
python -B RTL/systolicarray128/ae/reproduce.py doctor
python -B RTL/ae/reproduce.py full --work RTL/ae-work/fresh --cpus 16
```

The `full` command runs four testbenches, synthesizes the blocks, and writes reports under the work directory. The `rtl` and `synthesis` commands run individual phases. Use a new work directory for a separate attempt.

Component guides describe the [systolic array](systolicarray128/README.md), [TopK engine](top256/README.md), [residency arithmetic](exp_win_sum/README.md), and [vector unit](vpu128/README.md).
