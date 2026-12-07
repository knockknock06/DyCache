// tb_chip_ws_std_gemm.sv — GEMM functional/power TB for the standard WS chip
// (chip_ws_std: 128×128 WS2 mesh + three ping-pong wide buffers, no L2).
//
// Adapted from mem/unified/tb/tb_mem_top_ws_u_gemm.sv: L2 (ch_*) ports removed, DUT
// swapped to chip_ws_std, parameters D=128 TRI=8 DEPTH=4096 (4096 depth per bank =
// 4×1024; physical AB/WB 2 MB, OB 4 MB, ping-pong included).
// Array-driving semantics identical (classic TPU WS: weights shift vertically,
// activations L→R, psums T→B; the TRI-cycle inter-group stagger is produced by
// pre-arranging data inside the wide words, and the in-mesh triangle skew covers j%TRI).
//
//   W1  one full-array M×D×D GEMM (D=128 → 128×128×128).
//   W2  two M×(D/2)×D GEMMs run sequentially (a monolithic array cannot host two
//       tenants at once — demonstrates the disadvantage).
//   W3  a monolithic array has no minimum-granularity concept — skipped.
// Independent golden: C[m][j] = Σ_k A[m][k]·B[k][j]; c_out_obs observation port is
// checked by real-valued tolerance set-matching.
//
// Compile (RTL): ws_std_chip/filelist_rtl.f + +define+CFG_D/CFG_TRI/CFG_DEPTH.
//   Gate-level: +define+DUT_MOD=<netlist top>.
// Run: ./simv +WL=1 [+VCD=xxx.vcd]

`timescale 1ns/1ps
module tb_chip_ws_std_gemm;
    // ---------------- configuration (from +define) and derived geometry ----------------
    localparam int D     = `CFG_D;
    localparam int TRI   = `CFG_TRI;
    localparam int DEPTH = `CFG_DEPTH;
    localparam int N_GRP = D / TRI;
    localparam int WROWS = (N_GRP-1)*TRI + D;         // weight word count (stagger unrolled)
    localparam int ASKEW = (N_GRP-1)*TRI;             // trailing skew of the act words
    localparam int M     = 128;
    localparam int W_AB  = D*16, W_OB = D*32;
    localparam int AW    = $clog2(DEPTH);
    localparam int ZAD   = DEPTH - 1;                 // zero region (pre-written to 0)
    localparam int CH    = (M < DEPTH/2) ? M : DEPTH/2;   // acts per pass
    localparam int NPASS = (M + CH - 1) / CH;
    localparam real CLKP = 1.428;                     // clock period in ns (700 MHz)

    // ---------------- DUT ports ----------------
    logic clk = 0; always #(CLKP/2.0) clk = ~clk;
    logic rst_n = 0;
    logic                w_latch;
    logic                ab_slp, wb_slp, ob_slp;
    logic                ab_bank_sel, wb_bank_sel, ob_bank_sel;
    logic                ab_st_en, wb_st_en;
    logic [AW-1:0]       ab_st_addr, wb_st_addr;
    logic                ab_fill_en, ab_fill_we, wb_fill_en, wb_fill_we;
    logic [AW-1:0]       ab_fill_addr, wb_fill_addr;
    logic [W_AB-1:0]     ab_fill_wdata, wb_fill_wdata;
    logic                ob_st_en, ob_drain_en;
    logic [AW-1:0]       ob_st_addr, ob_drain_addr;
    logic [W_OB-1:0]     ob_drain_rdata;
    logic [D-1:0][31:0] c_out_obs;

    // DUT: RTL chip by default, or a gate-level netlist top via +define+DUT_MOD
`ifdef DUT_MOD
    `DUT_MOD u_dut (.*);
`else
    chip_ws_std #(.D(D), .TRI(TRI), .DEPTH(DEPTH)) u_dut (.*);
`endif

    // ---------------- cycle counter (for W2 window tagging) ----------------
    int unsigned cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    // ---------------- stimulus data (same hash-bf16 recipe as v4) ----------------
    // 32-bit integer hash finalizer
    function automatic logic [31:0] mix32(input logic [31:0] x);
        logic [31:0] v; v = x;
        v ^= v >> 16; v *= 32'h7feb352d; v ^= v >> 15; v *= 32'h846ca68b; v ^= v >> 16;
        return v;
    endfunction
    // deterministic per-(seed,row,col) hash
    function automatic logic [31:0] stim_hash(input int unsigned s, r, c);
        logic [31:0] seed;
        seed = 32'h9e3779b9;
        seed ^= s * 32'h85ebca6b; seed ^= r * 32'hc2b2ae35; seed ^= c * 32'h27d4eb2f;
        return mix32(seed);
    endfunction
    // hash -> small-magnitude BF16 stimulus value
    function automatic logic [15:0] stim_bf16(input int unsigned s, r, c);
        logic [31:0] h; int signed mag; shortreal val;
        h = stim_hash(s, r, c);
        mag = $signed({1'b0, h[30:16]}) - 16'sd16384;
        val = (h[8]) ? (mag / 2048.0) : (mag / 4096.0);
        return $shortrealtobits(val) >> 16;
    endfunction
    // BF16 bits -> real
    function automatic real bf16r(input logic [15:0] b);
        return $bitstoshortreal({b, 16'h0000});
    endfunction

    // operand matrices
    logic [15:0] mat_A [M][D];      // A[m][k]
    logic [15:0] mat_B [D][D];      // B[k][j] (k = row = reduction, j = output column)

    // ---------------- golden: independent closed-form C = A·B (K-deep reduction) ----------------
    task automatic golden_mm(input int K, input logic [15:0] Bm [D][D],
                             ref real gold_q[$]);
        real acc;
        for (int m = 0; m < M; m++)
            for (int j = 0; j < D; j++) begin
                acc = 0.0;
                for (int k = 0; k < K; k++)
                    acc += bf16r(mat_A[m][k]) * bf16r(Bm[k][j]);
                gold_q.push_back(acc);
            end
    endtask

    // ---------------- output monitor (c_out_obs, v4 convention) ----------------
    bit mon_on = 0;
    int mon_sel = 0;                // 0→out_q0 (W1/GEMM-A), 1→out_q1 (GEMM-B)
    real out_q0[$], out_q1[$];
    real cvv;
    always @(posedge clk) if (rst_n && mon_on)
        for (int j = 0; j < D; j++) begin
            cvv = $bitstoshortreal(c_out_obs[j]);
            if (cvv > 1e-4 || cvv < -1e-4) begin
                if (mon_sel == 0) out_q0.push_back(cvv);
                else              out_q1.push_back(cvv);
            end
        end

    // ---------------- checker: every golden value must appear in the stream within tolerance ----------------
    int match_fail = 0;
    task automatic check_set(input string tag, ref real gold_q[$], ref real strm[$]);
        int matched; bit hit; real g, ag, adiff;
        matched = 0;
        foreach (gold_q[i]) begin
            hit = 0; g = gold_q[i]; ag = (g < 0) ? -g : g;
            foreach (strm[k]) begin
                adiff = g - strm[k]; if (adiff < 0) adiff = -adiff;
                if (adiff <= 1e-2*ag + 3e-2) begin hit = 1; break; end
            end
            if (hit) matched++;
        end
        $display("[%s] golden=%0d matched=%0d stream=%0d", tag, gold_q.size(), matched, strm.size());
        if (matched != gold_q.size()) match_fail++;
    endtask

    // ---------------- drive tasks ----------------
    // deassert every enable/latch control
    task automatic idle_ctl();
        ab_st_en <= '0; wb_st_en <= '0; ob_st_en <= '0; ob_drain_en <= '0;
        ab_fill_en <= '0; ab_fill_we <= '0; wb_fill_en <= '0; wb_fill_we <= '0;
        w_latch <= '0;
    endtask

    // pre-write 0 to the zero region ZAD (both banks; prevents idle reads of ZAD sampling X)
    task automatic zero_zad();
        for (int bs = 0; bs < 2; bs++) begin
            @(posedge clk);
            ab_bank_sel <= bs[0]; wb_bank_sel <= bs[0];
            ab_fill_en <= 1; ab_fill_we <= 1; ab_fill_addr <= AW'(ZAD); ab_fill_wdata <= '0;
            wb_fill_en <= 1; wb_fill_we <= 1; wb_fill_addr <= AW'(ZAD); wb_fill_wdata <= '0;
        end
        @(posedge clk); ab_fill_en <= 0; ab_fill_we <= 0; wb_fill_en <= 0; wb_fill_we <= 0;
        ab_bank_sel <= 0; wb_bank_sel <= 0;
        repeat (2) @(posedge clk);
    endtask

    // fill the WB back bank with pre-skewed weight words (word t row j = B[D-1-(t-g·TRI)][j], 0 outside the group window)
    task automatic fill_wb_ws(input logic [15:0] Wm [D][D]);
        logic [W_AB-1:0] w;
        int g, tg;
        for (int t = 0; t < WROWS; t++) begin
            for (int j = 0; j < D; j++) begin
                g = j / TRI; tg = t - g*TRI;
                w[j*16 +: 16] = (tg >= 0 && tg < D) ? Wm[D-1-tg][j] : 16'h0;
            end
            @(posedge clk);
            wb_fill_en <= 1; wb_fill_we <= 1;
            wb_fill_addr <= AW'(t); wb_fill_wdata <= w;
        end
        @(posedge clk); wb_fill_en <= 0; wb_fill_we <= 0;
    endtask

    // fill the AB back bank with pre-skewed act words (word c row k = A[m0 + c-g·TRI][k], 0 outside the group window)
    task automatic fill_ab_ws(input int m0, input int nc,
                              input logic [15:0] Am [M][D]);
        logic [W_AB-1:0] w;
        int g, mm;
        for (int c = 0; c < nc + ASKEW; c++) begin
            for (int k = 0; k < D; k++) begin
                g = k / TRI; mm = c - g*TRI;
                w[k*16 +: 16] = (mm >= 0 && mm < nc) ? Am[m0+mm][k] : 16'h0;
            end
            @(posedge clk);
            ab_fill_en <= 1; ab_fill_we <= 1;
            ab_fill_addr <= AW'(c); ab_fill_wdata <= w;
        end
        @(posedge clk); ab_fill_en <= 0; ab_fill_we <= 0;
    endtask

    // compute window of one pass
    task automatic run_pass(input int p, input int nc);
        int T, a0, nab;
        a0  = (p == 0) ? (WROWS + 8) : 8;
        nab = nc + ASKEW;
        T   = a0 + nab + D + TRI + 100;
        for (int i = 0; i < T; i++) begin
            @(posedge clk);
            if (p == 0) begin
                wb_st_en   <= (i < WROWS);
                wb_st_addr <= (i < WROWS) ? AW'(i) : '0;
                w_latch    <= (i == D + 2);   // ppbuf_deep read latency is 3 cycles (extra SRAM-exit register); latch delayed by 1
            end
            ab_st_en   <= 1'b1;
            ab_st_addr <= (i >= a0 && i < a0 + nab) ? AW'(i - a0) : AW'(ZAD);
            ob_st_en   <= 1'b1;
            ob_st_addr <= AW'(i % DEPTH);
        end
        @(posedge clk); idle_ctl();
    endtask

    // between passes: flip the OB bank + drain (real read traffic, values not checked)
    task automatic drain_ob();
        @(posedge clk); ob_bank_sel <= ~ob_bank_sel;
        for (int a = 0; a < DEPTH; a++) begin
            @(posedge clk); ob_drain_en <= 1; ob_drain_addr <= AW'(a);
        end
        @(posedge clk); ob_drain_en <= 0;
    endtask

    // one full GEMM: fill weights → flip bank → per pass (fill acts → flip bank → stream → drain)
    task automatic run_gemm(input logic [15:0] Bm [D][D],
                            input logic [15:0] Am [M][D]);
        fill_wb_ws(Bm);
        @(posedge clk); wb_bank_sel <= ~wb_bank_sel;
        for (int p = 0; p < NPASS; p++) begin
            int nc; nc = (M - p*CH < CH) ? (M - p*CH) : CH;
            fill_ab_ws(p*CH, nc, Am);
            @(posedge clk); ab_bank_sel <= ~ab_bank_sel;
            @(posedge clk); mon_on = 1;
            run_pass(p, nc);
            mon_on = 0;
            drain_ob();
        end
    endtask

    // ---------------- main sequence ----------------
    int WL = 1;                                     // workload selected by +WL=
    logic [15:0] Wp0 [D][D], Wp1 [D][D];            // W2 half-depth weight matrices
    real gold0[$], gold1[$];                        // golden result queues
    int unsigned cA0, cB0;                          // W2 window start cycles

    initial begin
        string vcd;
        // plusargs: workload select and optional VCD dump
        void'($value$plusargs("WL=%d", WL));
        if ($value$plusargs("VCD=%s", vcd)) begin
            $dumpfile(vcd); $dumpvars(0, u_dut);
        end

        // data
        for (int m = 0; m < M; m++)
            for (int k = 0; k < D; k++) mat_A[m][k] = stim_bf16(32'h3003, m, k);
        for (int k = 0; k < D; k++)
            for (int j = 0; j < D; j++) mat_B[k][j] = stim_bf16(32'h4004, k, j);

        // reset + default configuration
        idle_ctl();
        w_latch = 0;
        ab_slp = 0; wb_slp = 0; ob_slp = 0;
        ab_bank_sel = 0; wb_bank_sel = 0; ob_bank_sel = 0;
        ab_st_addr = '0; wb_st_addr = '0; ob_st_addr = '0;
        ab_fill_addr = '0; wb_fill_addr = '0; ob_drain_addr = '0;
        ab_fill_wdata = '0; wb_fill_wdata = '0;
        repeat (6) @(posedge clk); @(negedge clk); rst_n = 1;
        repeat (4) @(posedge clk);
        zero_zad();

        case (WL)
        // ============ W1: full-array M×D×D ============
        1: begin
            golden_mm(D, mat_B, gold0);
            mon_sel = 0;
            run_gemm(mat_B, mat_A);
            check_set("W1", gold0, out_q0);
        end
        // ============ W2: two M×(D/2)×D GEMMs run sequentially ============
        2: begin
            for (int k = 0; k < D; k++)
                for (int j = 0; j < D; j++) begin
                    Wp0[k][j] = (k < D/2) ? mat_B[k][j]                : 16'h0;
                    Wp1[k][j] = (k < D/2) ? stim_bf16(32'h5005, k, j)  : 16'h0;
                end
            golden_mm(D/2, Wp0, gold0);
            golden_mm(D/2, Wp1, gold1);
            mon_sel = 0; cA0 = cyc;
            run_gemm(Wp0, mat_A);
            $display("[W2] GEMM-A window (fill->drain): cycles [%0d, %0d]", cA0, cyc);
            // pe_baseline latches weights once (frozen) → pulse array reset before
            // swapping weights (SRAM contents untouched)
            @(negedge clk); rst_n = 0;
            $display("[W2] array reset pulse between GEMMs (ws w_latch is one-shot)");
            repeat (4) @(posedge clk); @(negedge clk); rst_n = 1;
            repeat (4) @(posedge clk);
            mon_sel = 1; cB0 = cyc;
            run_gemm(Wp1, mat_A);
            $display("[W2] GEMM-B window (fill->drain): cycles [%0d, %0d]", cB0, cyc);
            check_set("W2.gemmA", gold0, out_q0);
            check_set("W2.gemmB", gold1, out_q1);
        end
        // ============ W3: a monolithic array has no minimum-granularity concept ============
        3: begin
            $display("W3 skipped (monolithic)");
        end
        endcase

        // final verdict
        repeat (10) @(posedge clk);
        if (match_fail == 0) $display("*** PASS *** tb_chip_ws_std_gemm WL=%0d D%0d TRI%0d DEPTH%0d", WL, D, TRI, DEPTH);
        else                 $display("*** FAIL *** WL=%0d %0d GEMM(s) mismatched", WL, match_fail);
        $finish;
    end

    // watchdog: abort if the simulation runs away
    initial begin #80_000_000; $display("TIMEOUT"); $finish; end
endmodule
