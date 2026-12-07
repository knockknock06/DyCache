# chip.sdc — synthesis SDC for top256_sorter
# Period in nanoseconds.  The critical path is one W-bit comparator + a 3:1 mux
# per slot (insert network), plus the combinational read-out mux (rd_addr->rd_data).
# 1.4286 ns (700 MHz) — matches the reference PE's target frequency.
# Clock definition on port clk, 50% duty cycle.
set period_ns 1.4286
set half_ns   [expr { $period_ns / 2.0 }]
create_clock [get_ports clk] -name clk -period $period_ns -waveform "0 $half_ns"
# 50 ps uncertainty and 50 ps clock transition.
set_clock_uncertainty 0.050 [get_clocks clk]
set_clock_transition -rise 0.050 [get_clocks clk]
set_clock_transition -fall 0.050 [get_clocks clk]
# Zero I/O delays (block-level, registered boundary); minimise area.
set_input_delay  0 -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]
set_max_area 0
