// exp_win_sum_ref.sv — INDEPENDENT reference model for exp_win_sum (TB-only).
//
// Deliberately a DIFFERENT microarchitecture than the DUT so a shared conceptual
// bug can't hide: the DUT applies the LUT on the INPUT and stores EXP values in a
// circular buffer; this reference stores RAW int8 (circular buffer, replace
// oldest) and applies the LUT on READ (DEPTH LUTs per lane).  Same interface,
// same 2-cycle latency, so its registered output is bit-identical to a correct
// DUT on every cycle — including warmup, since both treat an empty (reset) slot
// as contributing exp_lut_f(0).
`timescale 1ns/1ps
import exp_lut_pkg::*;

module exp_win_sum_ref #(
    parameter int unsigned N     = 256,
    parameter int unsigned W_IN  = 8,
    parameter int unsigned DEPTH = 4,
    parameter int unsigned W_LUT = exp_lut_pkg::W_LUT,
    parameter int unsigned W_OUT = W_LUT + $clog2(DEPTH)
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                in_valid,
    input  logic [N*W_IN-1:0]   in_vec,
    output logic                out_valid,
    output logic [N*W_OUT-1:0]  out_vec
);
    // Write-pointer width for the DEPTH-entry circular buffer.
    localparam int unsigned PW = (DEPTH > 1) ? $clog2(DEPTH) : 1;

    // State: raw sample buffer, write pointer, and the 2-stage valid pipeline.
    logic [W_IN-1:0] buf_q [DEPTH][N];   // circular buffer of RAW int8 vectors
    logic [PW-1:0]   wptr_q;
    logic            v1_q, v2_q;

    // stage 1: write raw int8 (replace oldest).  Reset raw to 0 -> empty slots
    // contribute exp_lut_f(0), matching the DUT's exp-buffer reset.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int d = 0; d < int'(DEPTH); d++)
                for (int j = 0; j < int'(N); j++) buf_q[d][j] <= '0;
            wptr_q <= '0;
            v1_q   <= 1'b0;
        end else begin
            v1_q <= in_valid;
            if (in_valid) begin
                for (int j = 0; j < int'(N); j++)
                    buf_q[wptr_q][j] <= in_vec[j*W_IN +: W_IN];
                wptr_q <= (wptr_q == PW'(DEPTH-1)) ? '0 : wptr_q + 1'b1;
            end
        end
    end

    // stage 2: LUT the DEPTH raw values per lane, sum, register
    logic [N*W_OUT-1:0] sum_c;
    always_comb begin
        for (int j = 0; j < int'(N); j++) begin
            logic [W_OUT-1:0] acc; acc = '0;
            for (int d = 0; d < int'(DEPTH); d++)
                acc = acc + W_OUT'(exp_lut_f(buf_q[d][j]));
            sum_c[j*W_OUT +: W_OUT] = acc;
        end
    end

    // output register: capture sums for a valid window, delay valid once more
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin out_vec <= '0; v2_q <= 1'b0; end
        else begin v2_q <= v1_q; if (v1_q) out_vec <= sum_c; end
    end
    // out_valid = in_valid delayed by 2 cycles (same as the DUT)
    assign out_valid = v2_q;
endmodule
