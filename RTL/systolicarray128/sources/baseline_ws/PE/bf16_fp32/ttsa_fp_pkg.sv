// ttsa_fp_pkg.sv — FP format widths, FPnew format masks and MAC latency helper
// shared by the systolic-array PEs.
package ttsa_fp_pkg;

  // Bit widths of the FPnew formats used by the PE variants.
  localparam int unsigned FP8_W  = fpnew_pkg::fp_width(fpnew_pkg::FP8);
  localparam int unsigned FP16_W = fpnew_pkg::fp_width(fpnew_pkg::FP16);
  localparam int unsigned BF16_W = fpnew_pkg::fp_width(fpnew_pkg::FP16ALT);
  localparam int unsigned FP32_W = fpnew_pkg::fp_width(fpnew_pkg::FP32);
  localparam int unsigned TF32_W = fpnew_pkg::fp_width(fpnew_pkg::TF32);

  // Format-enable mask: FP8 + FP16.
  function automatic fpnew_pkg::fmt_logic_t fp8_fp16_fmt_mask();
    automatic fpnew_pkg::fmt_logic_t cfg = '0;
    cfg[fpnew_pkg::FP8]  = 1'b1;
    cfg[fpnew_pkg::FP16] = 1'b1;
    return cfg;
  endfunction

  // Format-enable mask: BF16 (FP16ALT) + FP32 — the mask used by this design.
  function automatic fpnew_pkg::fmt_logic_t bf16_fp32_fmt_mask();
    automatic fpnew_pkg::fmt_logic_t cfg = '0;
    cfg[fpnew_pkg::FP16ALT] = 1'b1;
    cfg[fpnew_pkg::FP32]    = 1'b1;
    return cfg;
  endfunction

  // Format-enable mask: BF16 (FP16ALT) + TF32.
  function automatic fpnew_pkg::fmt_logic_t bf16_tf32_fmt_mask();
    automatic fpnew_pkg::fmt_logic_t cfg = '0;
    cfg[fpnew_pkg::FP16ALT] = 1'b1;
    cfg[fpnew_pkg::TF32]    = 1'b1;
    return cfg;
  endfunction

  // Elaboration-time constants built from the mask functions above.
  localparam fpnew_pkg::fmt_logic_t FP8_FP16_FMT_MASK  = fp8_fp16_fmt_mask();
  localparam fpnew_pkg::fmt_logic_t BF16_FP32_FMT_MASK = bf16_fp32_fmt_mask();
  localparam fpnew_pkg::fmt_logic_t BF16_TF32_FMT_MASK = bf16_tf32_fmt_mask();

  // MAC latency in cycles = FPnew pipeline registers + the PE output register.
  function automatic int unsigned mac_latency(input int unsigned num_pipe_regs);
    return num_pipe_regs + 1;
  endfunction

endpackage
