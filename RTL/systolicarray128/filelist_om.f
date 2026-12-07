# filelist_om.f — macro pre-synthesis filelist for operand_mem_ws2m (three ping-pong wide buffers)
# Reuses repo originals ppbuf_u + d127 synthesis blackbox; local depth-stacked buffer + operand_mem.
${WS128_ROOT}/sources/mem/unified/d127_sram_bb.sv
${WS128_ROOT}/sources/mem/unified/ppbuf_u.sv
${WS128_ROOT}/rtl/ppbuf_deep_ws2m.sv
${WS128_ROOT}/rtl/operand_mem_ws2m.sv
