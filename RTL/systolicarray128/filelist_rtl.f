# filelist_rtl.f — full-RTL simulation filelist for the standard WS chip (chip_ws_std)
# PE/mesh/array_top_ws2 (repo originals) + reused ppbuf_u (original) + local depth-stacked buffer/operand/chip
# + d127 behavioral macro model (1024-deep flavor) + GEMM TB. No L2 (no main_mem_u/mem_top_ws_u).
+incdir+${WS128_ROOT}/sources/vendor/cvfpu/src
+incdir+${WS128_ROOT}/sources/vendor/cvfpu/src/common_cells/include
${WS128_ROOT}/sources/vendor/cvfpu/src/common_cells/src/cf_math_pkg.sv
${WS128_ROOT}/sources/vendor/cvfpu/src/common_cells/src/lzc.sv
${WS128_ROOT}/sources/vendor/cvfpu/src/fpnew_pkg.sv
${WS128_ROOT}/sources/vendor/cvfpu/src/fpnew_classifier.sv
${WS128_ROOT}/sources/vendor/cvfpu/src/fpnew_rounding.sv
${WS128_ROOT}/sources/vendor/cvfpu/src/fpnew_fma_multi.sv
${WS128_ROOT}/sources/baseline_ws/PE/bf16_fp32/ttsa_fp_pkg.sv
${WS128_ROOT}/sources/baseline_ws/PE/bf16_fp32/fpnew_bf16_fp32_fma.sv
${WS128_ROOT}/sources/baseline_ws/PE/bf16_fp32/pe_baseline_bf16_fp32.sv
${WS128_ROOT}/sources/baseline_ws2/mesh/bf16_fp32/sa_baseline2_bf16_fp32.sv
${WS128_ROOT}/sources/array_top/array_top_ws2.sv
${WS128_ROOT}/sources/mem/unified/ppbuf_u.sv
${WS128_ROOT}/rtl/ppbuf_deep_ws2m.sv
${WS128_ROOT}/rtl/operand_mem_ws2m.sv
${WS128_ROOT}/rtl/chip_ws_std.sv
${WS128_ROOT}/sources/mem/unified/tb/d127_sram_behavioral.sv
${WS128_ROOT}/tb/tb_chip_ws_std_gemm.sv
