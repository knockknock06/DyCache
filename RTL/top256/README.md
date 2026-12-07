# Streaming TopK

`top256_sorter` selects the top 256 BF16 scores from a stream that supplies one candidate per cycle.

## Run the testbench

With Synopsys VCS on your PATH, run this command from the DyCache root.

```bash
make -C RTL/top256/tb run
```

The self-checking simulation reports `PASS` in its log. The [RTL evaluation guide](../README.md) provides the synthesis command and the Fig. 12 report workflow.
