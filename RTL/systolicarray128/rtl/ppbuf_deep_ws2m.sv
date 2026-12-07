// ppbuf_deep_ws2m.sv — depth-extended ping-pong lane (ws_std_chip only)
//
// Instantiates N_SUB copies of the repo original ppbuf_u (DEPTH=1024, dual-bank
// ping-pong, 2-cycle read latency) and stacks them in the depth direction into one
// logical lane of DEPTH (default 4096). **The original ppbuf_u is unmodified.**
//
// Why: the single-port x128 macro has no 4096-deep flavor (only …/1024/2048/8192),
//   and the spec requires "keep ping-pong double buffering, physical SRAM exactly
//   2/2/4 MB" → each bank needs 4096 depth. Implemented as a stack of 4× 1024×128
//   macros, each still a ppbuf_u (2 banks inside) → ping-pong semantics preserved
//   as-is, physical area lands exactly on spec.
//
// Address [AW-1:0]: high bits [AW-1:SUB_AW] select the sub-lane (1 of N_SUB),
//   low bits [SUB_AW-1:0] go into the macro.
// Read: each cycle only the addressed sub-lane is enabled; its st_rdata appears
//   2 cycles later, so a 2-cycle-delayed copy of the select bits picks among the
//   N_SUB rdata outputs (aligned with ppbuf_u's 2-cycle read latency). After the
//   mux, one more register stage at the SRAM data exit (timing fix, 2026-07-27:
//   cuts the high-fanout select + read-mux → FMA long path) → this wrapper's read
//   latency is 3 cycles total.
// Ports/semantics identical to ppbuf_u (PORT_W/DEPTH/st_*/bk_*/bank_sel/slp/st_mask).

module ppbuf_deep_ws2m #(
    parameter int PORT_W      = 128,            // port width (= integer multiple of the 128b macro width)
    parameter int DEPTH       = 4096,           // logical lane depth (external view of this wrapper)
    parameter int MACRO_DEPTH = 1024,           // sub-ppbuf_u depth (natively supported macro flavor)
    parameter int N_SUB       = DEPTH / MACRO_DEPTH,
    parameter int SUB_AW      = $clog2(MACRO_DEPTH),
    parameter int AW          = $clog2(DEPTH),
    parameter int SEL_W       = (N_SUB > 1) ? $clog2(N_SUB) : 1
) (
    input  logic                clk, rst_n,
    input  logic                slp, bank_sel,   // SRAM sleep / ping-pong bank ownership
    // stream port (to the array)
    input  logic                st_en, st_we,
    input  logic [AW-1:0]       st_addr,
    input  logic [PORT_W-1:0]   st_wdata,
    input  logic [PORT_W-1:0]   st_mask,
    output logic [PORT_W-1:0]   st_rdata,
    // back port (to the channel)
    input  logic                bk_en, bk_we,
    input  logic [AW-1:0]       bk_addr,
    input  logic [PORT_W-1:0]   bk_wdata,
    output logic [PORT_W-1:0]   bk_rdata
);
    // sub-lane select bits (address high bits)
    logic [SEL_W-1:0] st_sel, bk_sel;
    assign st_sel = st_addr[AW-1 -: SEL_W];
    assign bk_sel = bk_addr[AW-1 -: SEL_W];

    // per-sub-lane read data (one entry per stacked ppbuf_u)
    logic [PORT_W-1:0] sub_st_rd [N_SUB];
    logic [PORT_W-1:0] sub_bk_rd [N_SUB];

    // N_SUB stacked ppbuf_u instances; each sees only the low address bits
    generate
        for (genvar s = 0; s < N_SUB; s++) begin : gen_sub
            ppbuf_u #(.PORT_W(PORT_W), .DEPTH(MACRO_DEPTH)) u_sub (
                .clk(clk), .rst_n(rst_n), .slp(slp), .bank_sel(bank_sel),
                // enable only the addressed sub-lane; address takes the low bits
                .st_en   (st_en & (st_sel == SEL_W'(s))),
                .st_we   (st_we),
                .st_addr (st_addr[SUB_AW-1:0]),
                .st_wdata(st_wdata),
                .st_mask (st_mask),
                .st_rdata(sub_st_rd[s]),
                .bk_en   (bk_en & (bk_sel == SEL_W'(s))),
                .bk_we   (bk_we),
                .bk_addr (bk_addr[SUB_AW-1:0]),
                .bk_wdata(bk_wdata),
                .bk_rdata(sub_bk_rd[s])
            );
        end
    endgenerate

    // select bits delayed by 2 cycles (= ppbuf_u read latency) to align with sub-lane rdata
    logic [SEL_W-1:0] st_sel_d1, st_sel_d2, bk_sel_d1, bk_sel_d2;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st_sel_d1 <= '0; st_sel_d2 <= '0; bk_sel_d1 <= '0; bk_sel_d2 <= '0;
        end else begin
            st_sel_d1 <= st_sel; st_sel_d2 <= st_sel_d1;
            bk_sel_d1 <= bk_sel; bk_sel_d2 <= bk_sel_d1;
        end
    end

    // one register stage at the SRAM data exit (read latency 2 → 3 cycles)
    always_ff @(posedge clk) begin
        st_rdata <= sub_st_rd[st_sel_d2];
        bk_rdata <= sub_bk_rd[bk_sel_d2];
    end
endmodule
