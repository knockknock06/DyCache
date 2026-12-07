# 128-lane vector unit

The FP32 vector unit uses 128 nine-stage lanes with cross-lane reductions and broadcasts. The 700 MHz synthesis flow maps a lane and then the top-level vector unit.

## Run the testbench

With Synopsys VCS on your PATH, run this command from the DyCache root.

```bash
make -C RTL/vpu128/tb run
```

The self-checking simulation reports `PASS` in its log. The [RTL evaluation guide](../README.md) provides the synthesis command and the Fig. 12 report workflow.
