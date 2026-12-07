// tb_exp_win_sum.sv — DUT vs an independent reference module, compared every cycle.
//
// The DUT (store-raw + LUT-on-read) and exp_win_sum_ref (LUT-on-input + store-exp)
// are two different microarchitectures with identical latency, so a correct DUT
// matches the reference bit-for-bit on every cycle.  The checker is the only
// driver of errors/checks (no multi-driver, no cadence math).
`timescale 1ns/1ps
import exp_lut_pkg::*;

module tb_exp_win_sum;
    // DUT geometry (must match the synthesis defaults) and run length / seed.
    parameter int unsigned N     = 256;
    parameter int unsigned W_IN  = 8;
    parameter int unsigned DEPTH = 4;
    localparam int unsigned W_LUT = exp_lut_pkg::W_LUT;
    localparam int unsigned W_OUT = W_LUT + $clog2(DEPTH);
    parameter int          N_CYC = 4000;
    parameter int          SEED  = 7;

    // 100 MHz free-running TB clock and async active-low reset.
    logic clk = 0; always #5 clk = ~clk;
    logic rst_n;

    // Shared stimulus and the two outputs under comparison.
    logic                in_valid;
    logic [N*W_IN-1:0]   in_vec;
    logic                dut_ov,  ref_ov;
    logic [N*W_OUT-1:0]  dut_out, ref_out;

    // DUT and independent reference, driven by identical inputs.
    exp_win_sum     #(.N(N), .W_IN(W_IN), .DEPTH(DEPTH))
        u_dut (.clk, .rst_n, .in_valid, .in_vec, .out_valid(dut_ov), .out_vec(dut_out));
    exp_win_sum_ref #(.N(N), .W_IN(W_IN), .DEPTH(DEPTH))
        u_ref (.clk, .rst_n, .in_valid, .in_vec, .out_valid(ref_ov), .out_vec(ref_out));

    int errors, checks;   // mismatch count / compared-vector count

    // Per-cycle checker: out_valid must match; on a valid output every lane
    // must match (first differing lane is printed, up to 20 messages).
    // sole driver of errors/checks
    always @(posedge clk) if (rst_n) begin
        if (dut_ov !== ref_ov) begin
            errors <= errors + 1;
            $display("[%0t] out_valid mismatch dut=%b ref=%b", $time, dut_ov, ref_ov);
        end else if (dut_ov) begin
            checks <= checks + 1;
            if (dut_out !== ref_out) begin
                errors <= errors + 1;
                for (int j = 0; j < int'(N); j++)
                    if (dut_out[j*W_OUT +: W_OUT] !== ref_out[j*W_OUT +: W_OUT]) begin
                        if (errors < 20)
                            $display("[%0t] lane %0d mismatch dut=%0d ref=%0d", $time, j,
                                dut_out[j*W_OUT +: W_OUT], ref_out[j*W_OUT +: W_OUT]);
                        break;
                    end
            end
        end
    end

    // stimulus (sole driver of inputs): reset, then N_CYC cycles of LCG
    // pseudo-random int8 vectors with ~1/8 bubbles, then verdict.
    int unsigned rnd;
    initial begin
        in_valid = 0; in_vec = '0;
        rst_n = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        rnd = SEED;
        for (int c = 0; c < N_CYC; c++) begin
            rnd = rnd * 32'd1664525 + 32'd1013904223;
            in_valid = (rnd[31:29] != 3'b000);          // ~1/8 bubbles
            for (int j = 0; j < int'(N); j++) begin
                rnd = rnd * 32'd1664525 + 32'd1013904223;
                in_vec[j*W_IN +: W_IN] = rnd[W_IN-1:0];
            end
            @(posedge clk);
        end
        in_valid = 0;
        repeat (5) @(posedge clk);

        if (errors == 0 && checks > 0)
            $display("*** PASS *** %0d vector-checks (%0d lanes each), DUT == ref", checks, N);
        else
            $display("*** FAIL *** errors=%0d checks=%0d", errors, checks);
        $finish;
    end

    // watchdog: fail if the stimulus never reaches $finish
    initial begin
        #(20 * (N_CYC + 2000));
        $display("*** FAIL *** TIMEOUT");
        $finish;
    end
endmodule
