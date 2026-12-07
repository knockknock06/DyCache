# filelist_chip.f — ILM synthesis filelist for chip_ws_std (128×128 WS mesh + three buffers, no L2)
# array_top_ws2 thin-shell RTL (inner mesh enters as a macro via wrapper) + d127 synthesis blackbox + chip top RTL.
# No main_mem_u/mem_top_ws_u (no L2). mesh/om netlists come in via MACRO_WRAPPERS + ILM_READS.
${WS128_ROOT}/sources/array_top/array_top_ws2.sv
${WS128_ROOT}/sources/mem/unified/d127_sram_bb.sv
${WS128_ROOT}/rtl/chip_ws_std.sv
