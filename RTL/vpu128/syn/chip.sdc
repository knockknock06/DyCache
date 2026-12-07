# chip.sdc — synthesis SDC for vpu128
# Period in nanoseconds.  Candidate critical paths: the s4 exp-LUT + 128-input
# sum tree, the s2 128-lane max tree, and the s5 log2 + BF16 encode cloud.
# 1.4286 ns (700 MHz) — same target as top256/ and exp_win_sum/.
# Clock: 700 MHz, 50 ps uncertainty and transition.
set period_ns 1.4286
set half_ns   [expr { $period_ns / 2.0 }]
create_clock [get_ports clk] -name clk -period $period_ns -waveform "0 $half_ns"
set_clock_uncertainty 0.050 [get_clocks clk]
set_clock_transition -rise 0.050 [get_clocks clk]
set_clock_transition -fall 0.050 [get_clocks clk]
# Zero block-level I/O delays; max_area 0 = minimise area.
set_input_delay  0 -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]
set_max_area 0
