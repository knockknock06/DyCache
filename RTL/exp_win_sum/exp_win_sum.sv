// exp_win_sum.sv — sliding-window exponential sum over a stream of int8 vectors.
//
// Every cycle a vector of N=256 int8 elements arrives on `in_vec` (qualified by
// `in_valid`).  Each incoming element is mapped through an exponential LUT
// (exp_lut_pkg::exp_lut_f, e.g. 1.0 -> e^1) ONCE, and the resulting exp-vector is
// written into a DEPTH=4 circular buffer (each new vector overwrites the OLDEST).
// For every lane j an adder then sums the DEPTH buffered exp values:
//
//     out_vec[j] = sum_{d=0..DEPTH-1} exp_buf[d][j]      (j = 0..N-1)
//
// => 256 adders, each summing DEPTH(=4) numbers — a per-lane windowed exp-sum
// (the shape used for a softmax denominator over a length-4 window).
//
// Pipeline (2-cycle latency, 1 vector/cycle throughput):
//   stage 1 : LUT the incoming vector (256 LUTs) + write it into the circular
//             buffer (replace oldest)
//   stage 2 : DEPTH-input add per lane, register out
// out_valid is in_valid delayed by 2 cycles.
//
// This is the "LUT-on-input / store-exp" variant: only N LUTs per cycle (not
// N*DEPTH), so ~DEPTH x less combinational logic than storing raw int8 and
// LUT-ing all DEPTH on read.  Output is identical; the TB's store-raw reference
// (exp_win_sum_ref.sv) cross-checks that equivalence.

import exp_lut_pkg::*;

module exp_win_sum #(
    parameter int unsigned N     = 256,                       // lanes / adders
    parameter int unsigned W_IN  = 8,                         // int8 input
    parameter int unsigned DEPTH = 4,                         // window / buffer depth
    // ---- derived (do not override) ----
    parameter int unsigned W_LUT = exp_lut_pkg::W_LUT,        // LUT output width (16)
    parameter int unsigned W_OUT = W_LUT + $clog2(DEPTH)      // sum width (no overflow)
) (
    input  logic                     clk,
    input  logic                     rst_n,

    input  logic                     in_valid,
    input  logic [N*W_IN-1:0]        in_vec,     // packed: lane j = [j*W_IN +: W_IN]

    output logic                     out_valid,
    output logic [N*W_OUT-1:0]       out_vec     // packed: lane j = [j*W_OUT +: W_OUT]
);
    // Write-pointer width for the DEPTH-entry circular buffer.
    localparam int unsigned PW = (DEPTH > 1) ? $clog2(DEPTH) : 1;

    // ---------------------------------------------------------------------
    // Stage 1: LUT the incoming vector, store exp values in a circular buffer.
    // Empty (post-reset) slots hold exp_lut_f(0) so a not-yet-filled window sums
    // the same as a raw buffer that reset to zero-vectors (warmup semantics).
    // ---------------------------------------------------------------------
    logic [W_LUT-1:0] ebuf_q [DEPTH][N];   // circular buffer of exp'd vectors
    logic [PW-1:0]    wptr_q;               // next slot to overwrite (oldest)
    logic             v1_q, v2_q;           // valid pipeline (stage 1 / stage 2)

    // Stage-1 register: on a valid input, LUT all N lanes and overwrite the
    // oldest buffer slot; advance the write pointer (wraps at DEPTH-1).
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int d = 0; d < int'(DEPTH); d++)
                for (int j = 0; j < int'(N); j++)
                    ebuf_q[d][j] <= exp_lut_f('0);
            wptr_q <= '0;
            v1_q   <= 1'b0;
        end else begin
            v1_q <= in_valid;
            if (in_valid) begin
                for (int j = 0; j < int'(N); j++)
                    ebuf_q[wptr_q][j] <= exp_lut_f(in_vec[j*W_IN +: W_IN]);
                wptr_q <= (wptr_q == PW'(DEPTH-1)) ? '0 : wptr_q + 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------------
    // Stage 2: per-lane DEPTH-input add of the buffered exp values.
    // ---------------------------------------------------------------------
    logic [N*W_OUT-1:0] sum_c;   // combinational per-lane window sums

    // One DEPTH-input adder per lane over the buffered exp values.
    always_comb begin
        for (int j = 0; j < int'(N); j++) begin
            logic [W_OUT-1:0] acc;
            acc = '0;
            for (int d = 0; d < int'(DEPTH); d++)
                acc = acc + W_OUT'(ebuf_q[d][j]);   // 4 numbers into one adder
            sum_c[j*W_OUT +: W_OUT] = acc;
        end
    end

    // Stage-2 register: capture the sums and delay valid by one more cycle.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_vec <= '0;
            v2_q    <= 1'b0;
        end else begin
            v2_q <= v1_q;
            if (v1_q) out_vec <= sum_c;   // register a result only for a valid window
        end
    end

    // out_valid = in_valid delayed by the two pipeline stages.
    assign out_valid = v2_q;

endmodule
