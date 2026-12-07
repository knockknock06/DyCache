# Rank-Kernel residency arithmetic

`exp_win_sum` uses a lookup table for exponential rank weights and computes a four-step sliding sum per lane.

## Run the testbench

With Synopsys VCS on your PATH, run this command from the DyCache root.

```bash
make -C RTL/exp_win_sum/tb run
```

The self-checking simulation reports `PASS` in its log. The [RTL evaluation guide](../README.md) provides the synthesis command and the Fig. 12 report workflow.
