// fma_macro_wrap.sv — shared-FMA leaf-as-macro wrapper (synthesis-only, 2026-07-13).
// Used only in the synthesis filelist; simulation / RTL filelists keep using the
// vendor FPnew RTL (the RTL is unchanged, existing testbenches are unaffected).
// Same method as the T-cube run_syn_bf16_fp32_array_macro.tcl: a parametrized
// signature lets the upper-level RTL elaborate, while internally it instantiates
// fpnew_bf16_fp32_fma_impl with fixed parameters (16/32/32) — the step0_fma
// standalone mapped netlist, kept dont_touch.
// Parametrized stub with the same name, parameters and ports as the vendor FMA module.
module fpnew_bf16_fp32_fma #(
    parameter int unsigned W_A = ttsa_fp_pkg::BF16_W,
    parameter int unsigned W_C = ttsa_fp_pkg::FP32_W,
    parameter int unsigned W_P = ttsa_fp_pkg::FP32_W
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic [W_A-1:0] a_i,
    input  logic [W_A-1:0] b_i,
    input  logic [W_C-1:0] c_i,
    output logic [W_P-1:0] result_o
);

    // Pre-mapped BF16 x BF16 + FP32 -> FP32 FMA netlist; plain port-for-port pass-through.
    fpnew_bf16_fp32_fma_impl u_impl (
        .clk      ( clk      ),
        .rst_n    ( rst_n    ),
        .a_i      ( a_i      ),
        .b_i      ( b_i      ),
        .c_i      ( c_i      ),
        .result_o ( result_o )
    );
endmodule
