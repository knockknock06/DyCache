// array_top_ws2.sv — WS2 array-only top (array-level accounting, docs/plan_20260709_array_level.md S2)
//
// Array = plain mesh (sa_baseline2_bf16_fp32; the triangle skew registers live inside the mesh).
// Interface = SRAM boundary: left edge a_in (input-buffer port), top edge w_top_in (weight-buffer
// port), bottom edge c_out (output-buffer port). No fission/reconfiguration control bits at all,
// so "control" logic is essentially just the skew registers.

module array_top_ws2 #(
    // D = array size, TRI = skew-triangle group size, W_A/W_P = activation/psum widths
    parameter int unsigned D   = 32,
    parameter int unsigned TRI = 8,
    parameter int unsigned W_A = 16,
    parameter int unsigned W_P = 32
) (
    input  logic                  clk,
    input  logic                  rst_n,
    // ---- SRAM boundary: weight buffer read side ----
    input  logic [D-1:0][W_A-1:0] w_top_in,
    input  logic                  w_latch,
    // ---- SRAM boundary: input buffer read side ----
    input  logic [D-1:0][W_A-1:0] a_in,
    // ---- SRAM boundary: output buffer write side ----
    output logic [D-1:0][W_P-1:0] c_out
);

    // the whole array is one WS2 mesh instance; ports pass straight through
    sa_baseline2_bf16_fp32 #(
        .D(D), .TRI(TRI), .W_A(W_A), .W_P(W_P)
    ) u_mesh (
        .clk      (clk),
        .rst_n    (rst_n),
        .w_top_in (w_top_in),
        .w_latch  (w_latch),
        .a_in     (a_in),
        .c_out    (c_out)
    );

endmodule

// ===== Fixed-size synthesis tops =====
// 32x32 variant: all parameters bound, ports connected by name (.*)
module array_top_ws2_d32 (
    input  logic                clk,
    input  logic                rst_n,
    input  logic [31:0][15:0]   w_top_in,
    input  logic                w_latch,
    input  logic [31:0][15:0]   a_in,
    output logic [31:0][31:0]   c_out
);
    array_top_ws2 #(.D(32), .TRI(8), .W_A(16), .W_P(32)) u (.*);
endmodule

// 128x128 variant used by the chip-level flow
module array_top_ws2_d128 (
    input  logic                clk,
    input  logic                rst_n,
    input  logic [127:0][15:0]  w_top_in,
    input  logic                w_latch,
    input  logic [127:0][15:0]  a_in,
    output logic [127:0][31:0]  c_out
);
    array_top_ws2 #(.D(128), .TRI(8), .W_A(16), .W_P(32)) u (.*);
endmodule
