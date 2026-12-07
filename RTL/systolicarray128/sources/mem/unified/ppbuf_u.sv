// ppbuf_u.sv — unified ping-pong lane (x128 macro family, depth parameterized)
//
// One lane = 2 banks (A/B) in ping-pong; each bank = N_MACRO (DEPTH x 128) macros side by side.
// The stream port faces the array, the back port faces the channel (fill/drain). The two ports
// have independent en/we/addr.
// Read latency is 2 cycles (macro Q one cycle + output register one cycle). Toggling bank_sel
// swaps which bank (A/B) belongs to which port.
// Same semantics as the old pp_buf, but macros are unified to x128 and the depth is chosen by
// DEPTH (MEMORY_UNIFY_PLAN section 3).
// 2026-07-22 (design decision, option B): the bank-select mux and st_mask are moved ahead of the
//   output-register sampling stage. sel/mask are quasi-static and stable one cycle before sampling,
//   so they get their own cycle; register -> downstream carries pure data only, with no
//   post-register combinational gating (fixes the #13 chip "bank_sel -> FMA same cycle" -269 ps
//   violation family).
//   Read latency stays 2 cycles. A sel/mask toggle now takes effect at "the next sample" instead of
//   "immediately at the combinational exit"; since no stream read is in flight while banks or
//   masks are swapped, behavior is unchanged.

// ---- Select the d127 x128 macro flavor by DEPTH ----
module mx128 #(
    parameter int DEPTH = 1024,
    parameter int AW    = $clog2(DEPTH)
) (
    input  logic         clk, ceb, web, slp, sd,
    input  logic [AW-1:0] a,
    input  logic [127:0] d,
    output logic [127:0] q
);
    // Common hookup (BIST/AWT off, full-word write with BWEB=0)
    `define MXP .CLK(clk),.CEB(ceb),.WEB(web),.A(a),.D(d),.BWEB('0),.Q(q), \
                .SLP(slp),.SD(sd),.CEBM(1'b1),.WEBM(1'b1),.AM('0),.DM('0), \
                .BWEBM('1),.BIST(1'b0),.AWT(1'b0)
    // Pick the macro matching DEPTH; elaboration error for unsupported depths.
    generate
        if      (DEPTH==32)   TS1N28HPCPHVTB32X128M4SWBASO   u(`MXP);
        else if (DEPTH==64)   TS1N28HPCPHVTB64X128M4SWBASO   u(`MXP);
        else if (DEPTH==128)  TS1N28HPCPHVTB128X128M4SWBASO  u(`MXP);
        else if (DEPTH==256)  TS1N28HPCPHVTB256X128M4SWBASO  u(`MXP);
        else if (DEPTH==512)  TS1N28HPCPHVTB512X128M4SWBASO  u(`MXP);
        else if (DEPTH==1024) TS1N28HPCPHVTB1024X128M4SWBASO u(`MXP);
        else if (DEPTH==8192) TS1N28HPCPHVTB8192X128M4SWBASO u(`MXP);
        else $error("ppbuf_u: unsupported DEPTH %0d (need 32/64/128/256/512/1024/8192)", DEPTH);
    endgenerate
    `undef MXP
endmodule

// Dual-bank ping-pong lane built from N_MACRO x128 macros per bank.
module ppbuf_u #(
    parameter int PORT_W  = 128,             // port width (= integer multiple of the 128b macro width)
    parameter int DEPTH   = 1024,            // depth of a single macro
    parameter int N_MACRO = PORT_W / 128,    // number of side-by-side macros
    parameter int AW      = $clog2(DEPTH)
) (
    input  logic                clk, rst_n,
    input  logic                slp, bank_sel,   // SRAM sleep / which bank the stream port owns
    // stream port (to the array)
    input  logic                st_en, st_we,
    input  logic [AW-1:0]       st_addr,
    input  logic [PORT_W-1:0]   st_wdata,
    input  logic [PORT_W-1:0]   st_mask,     // read-out gating (quasi-static); registered together with sel at the sampling stage
    output logic [PORT_W-1:0]   st_rdata,
    // back port (to the channel)
    input  logic                bk_en, bk_we,
    input  logic [AW-1:0]       bk_addr,
    input  logic [PORT_W-1:0]   bk_wdata,
    output logic [PORT_W-1:0]   bk_rdata
);
    // per-bank macro control/data (active-low ceb/web as the macro expects)
    logic                cebA, webA, cebB, webB;
    logic [AW-1:0]       aA, aB;
    logic [PORT_W-1:0]   dA, dB, qA, qB, st_r, bk_r;

    // Route the stream and back ports onto bank A/B according to bank_sel.
    always_comb begin
        if (!bank_sel) begin
            cebA = ~st_en; webA = ~st_we; aA = st_addr; dA = st_wdata;
            cebB = ~bk_en; webB = ~bk_we; aB = bk_addr; dB = bk_wdata;
        end else begin
            cebA = ~bk_en; webA = ~bk_we; aA = bk_addr; dA = bk_wdata;
            cebB = ~st_en; webB = ~st_we; aB = st_addr; dB = st_wdata;
        end
    end

    // Instantiate N_MACRO macros for bank A and N_MACRO for bank B, 128 bits each.
    generate
        for (genvar m = 0; m < N_MACRO; m++) begin : gen_macro
            mx128 #(.DEPTH(DEPTH)) u_A (
                .clk(clk), .ceb(cebA), .web(webA), .a(aA),
                .d(dA[m*128 +: 128]), .q(qA[m*128 +: 128]), .slp(slp), .sd(1'b0));
            mx128 #(.DEPTH(DEPTH)) u_B (
                .clk(clk), .ceb(cebB), .web(webB), .a(aB),
                .d(dB[m*128 +: 128]), .q(qB[m*128 +: 128]), .slp(slp), .sd(1'b0));
        end
    endgenerate

    // Read-data registers: sample only when "that port performed a read last cycle"
    // (avoids leaking X from write cycles).
    // The bank mux + st_mask are applied before the sampling stage (option B): each port
    // registers its own muxed/masked result, so the exit has no combinational logic;
    // sel/mask -> register is its own cycle, register -> downstream is a pure data cone.
    logic st_rd_q, bk_rd_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin st_rd_q<=0; bk_rd_q<=0; st_r<='0; bk_r<='0; end
        else begin
            st_rd_q <= st_en & ~st_we;
            bk_rd_q <= bk_en & ~bk_we;
            if (st_rd_q) st_r <= st_mask & (bank_sel ? qB : qA);
            if (bk_rd_q) bk_r <= (bank_sel ? qA : qB);
        end
    end
    // registered read data straight to the outputs
    assign st_rdata = st_r;
    assign bk_rdata = bk_r;
endmodule
