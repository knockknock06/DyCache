// tb_top256_sorter.sv — streaming Top-K DUT vs an independent golden reference.
//
// Golden model: push every non-NaN streamed sample (as its monotonic BF16 key)
// into a queue, sort the whole queue ascending, and the expected slot array is
// simply the last min(#samples, N) elements of that sorted queue.  We compare
// that against the DUT's slot array (read through the rd_addr/rd_data port) —
// so the reference is a full re-sort of the entire stream, fully independent
// of the DUT logic.
//
// BF16 ordering in the TB uses the same monotonic-key idea as the DUT header
// describes (negative -> ~a, non-negative -> MSB set), computed independently
// here.  NaN samples (exp==FF, mant!=0) are deliberately injected and must be
// dropped by the DUT (they are never pushed into the golden queue).
`timescale 1ns/1ps

module tb_top256_sorter;
    // DUT geometry, stream length and PRNG seed.
    parameter int unsigned N      = 256;
    parameter int unsigned W      = 16;     // bfloat16
    parameter int          N_CYC  = 6000;   // input samples to stream
    parameter int          SEED   = 1;

    localparam int unsigned CW = $clog2(N + 1);
    localparam int unsigned AW = (N > 1) ? $clog2(N) : 1;

    // 100 MHz free-running TB clock and async active-low reset.
    logic clk = 0; always #5 clk = ~clk;
    logic rst_n;

    // DUT interface signals.
    logic          valid_in;
    logic [W-1:0]  data_in;
    logic [CW-1:0] count;
    logic          full, empty, accepted;
    logic [W-1:0]  threshold;
    logic [AW-1:0] rd_addr;
    logic [W-1:0]  rd_data;

    // Device under test (implicit .* port connection).
    top256_sorter #(.N(N), .W(W)) u_dut (.*);

    // ---- golden model storage: every kept sample as its unsigned key ----
    int all_vals[$];
    int errors = 0;
    int checks = 0;

    // BF16 -> monotonic key (int, 0..65535): numeric order == integer order
    function automatic int key_of(input logic [W-1:0] d);
        logic [W-1:0] k;
        k = d[W-1] ? ~d : {1'b1, d[W-2:0]};
        key_of = int'(k);
    endfunction

    // BF16 NaN detection (exp == FF, mant != 0), independent of the DUT.
    function automatic bit is_nan(input logic [W-1:0] d);
        is_nan = (d[14:7] == 8'hFF) && (d[6:0] != '0);
    endfunction

    // Compare the DUT slot array against a fresh sort of the whole stream.
    task automatic check_now(input string tag);
        int exp[$];
        int k, base;
        logic [W-1:0] got;
        exp = all_vals;
        exp.sort();                        // ascending keys == ascending BF16
        k = (exp.size() < int'(N)) ? exp.size() : int'(N);
        #1;                                // settle NBA updates from the clock edge
        // DUT count must equal number kept
        checks++;
        if (int'(count) !== k) begin
            errors++;
            $display("[%0t] %s COUNT mismatch: dut=%0d exp=%0d", $time, tag, count, k);
        end
        base = exp.size() - k;             // expected top-k starts here (ascending)
        for (int i = 0; i < k; i++) begin
            rd_addr = AW'(i);
            #1;                            // settle combinational read-out
            got = rd_data;
            checks++;
            if (key_of(got) !== exp[base + i]) begin
                errors++;
                if (errors < 40)
                    $display("[%0t] %s slot[%0d] mismatch: dut=%04h(key %0d) exp key %0d",
                             $time, tag, i, got, key_of(got), exp[base + i]);
            end
        end
    endtask

    // stimulus: reset, stream N_CYC LCG samples with bubbles and injected
    // NaNs, run periodic full-array checks, then a final check and verdict.
    int unsigned rnd;
    initial begin
        valid_in = 0; data_in = '0; rd_addr = '0;
        rst_n = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        rnd = SEED;
        for (int c = 0; c < N_CYC; c++) begin
            // simple xorshift-ish LCG for repeatable pseudo-random input
            rnd = rnd * 32'd1664525 + 32'd1013904223;
            // ~1/8 of cycles present no sample (bubble) to exercise valid_in
            valid_in = (rnd[31:29] != 3'b000);
            data_in  = rnd[W-1:0];
            // every ~400th sample: force a NaN (either sign) — DUT must drop it
            if ((c % 400) == 123)
                data_in = {rnd[16], 8'hFF, 7'h55};
            @(posedge clk);
            if (valid_in && !is_nan(data_in))
                all_vals.push_back(key_of(data_in));

            // periodic full-array check
            if ((c % 777) == 0) begin
                valid_in = 0;
                check_now($sformatf("cyc%0d", c));
            end
        end

        valid_in = 0;
        @(posedge clk);
        check_now("final");

        if (errors == 0)
            $display("*** PASS *** %0d checks, streamed %0d kept samples, final count=%0d",
                     checks, all_vals.size(), count);
        else
            $display("*** FAIL *** %0d errors over %0d checks", errors, checks);
        $finish;
    end

    // NaN samples must never be accepted (combinational check, every cycle)
    always @(negedge clk)
        if (rst_n && valid_in && is_nan(data_in) && accepted) begin
            errors++;
            $display("[%0t] NaN sample %04h was ACCEPTED", $time, data_in);
        end

    // watchdog
    initial begin
        #(20 * (N_CYC + 5000));
        $display("*** FAIL *** TIMEOUT");
        $finish;
    end
endmodule
