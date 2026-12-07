# chip_lane.sdc — lane-only synthesis SDC for vpu_lane (phase-1 ILM synthesis).
# Identical to chip.sdc, plus an input delay budget on the s8 broadcast mantissa
# rm7_i.  At the vpu128 top, rm7_i is driven by rm7_q and fanned out to all 128
# lanes (~74 ps of register-CK->Q + broadcast buffering before it reaches a lane
# input), whereas the standalone lane sees rm7_i with zero external delay.  Since
# rm7_i is a multiplier operand, retiming otherwise balances its first register
# to exactly the period (0 ps slack), which then fails by that ~74 ps once the
# broadcast is added at the top.  Reserving 0.12 ns here makes retiming pull that
# first register closer to rm7_i, leaving headroom for the top broadcast.
# rm7_i and max2_i both need this: they each feed a large datapath op the cycle
# they arrive (rm7_i -> s8 multiply, max2_i -> s3 softmax subtract), so retiming
# balances their first register to ~0 ps slack.  The other broadcasts
# (emax2_i/S_i/lq_i/sum_nz_i/t7_i/vz7_i) are used later / more simply and already
# keep >200 ps of slack, so they need no reservation.
# Clock definition (same period as the top).
set period_ns 1.4286
set half_ns   [expr { $period_ns / 2.0 }]
create_clock [get_ports clk] -name clk -period $period_ns -waveform "0 $half_ns"
# 0.100 (not the 0.050 the top uses): +50 ps hierarchical setup guardband.  The
# lane meets standalone at exactly 0 ps on paths whose registers also drive the
# boundary nets (x1_q/A3_q/w4_q -> exports, broadcast inputs); at the top those
# nets pick up ~26 ps of interconnect/load, so the standalone-0 paths go slightly
# negative.  Reserving the guardband here makes retiming/opt leave that headroom.
set_clock_uncertainty 0.100 [get_clocks clk]
set_clock_transition -rise 0.050 [get_clocks clk]
set_clock_transition -fall 0.050 [get_clocks clk]
# I/O delays: zero by default, 0.12 ns reserved on the two critical broadcast inputs; max_area 0 = minimise.
set_input_delay  0 -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]
set_input_delay  0.12 -clock clk [get_ports rm7_i*]
set_input_delay  0.12 -clock clk [get_ports max2_i*]
set_max_area 0
