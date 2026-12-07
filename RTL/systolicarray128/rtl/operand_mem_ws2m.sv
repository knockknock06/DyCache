// operand_mem_ws2m.sv — wide operand memory of ws_std_chip (AB=input / WB=weight / OB=psum)
//
// Structure copied from the repo's mem/unified/operand_mem_u.sv (wide buffer + mask,
// no crossbar / no write-back), with one difference: the internal ping-pong lanes use
// the depth-extended ppbuf_deep_ws2m (4×1024 depth stack = 4096/bank), so the physical
// SRAM lands exactly on 2/2/4 MB while keeping ping-pong double buffering.
// **The original operand_mem_u is unmodified.**
// This chip is single-block (N_BLK=1, blk_en tied to 1, mask tied to all-ones).

module operand_mem_ws2m #(
    parameter int D        = 128,            // array rows
    parameter int N_BLK    = 1,              // block count = mask width (this chip: 1)
    parameter int DEPTH_AB = 4096,           // AB/WB logical depth (4×1024) → 2 MB physical per buffer
    parameter int DEPTH_OB = 4096,           // OB logical depth → 4 MB physical
    parameter int W_AB     = D * 16,
    parameter int W_OB     = D * 32,
    parameter int BLK_ROWS = D / N_BLK,
    parameter int AW_AB    = $clog2(DEPTH_AB),
    parameter int AW_OB    = $clog2(DEPTH_OB)
) (
    input  logic                    clk, rst_n,
    input  logic [N_BLK-1:0]        blk_en,

    // ====== AB (input) ======
    input  logic                    ab_slp, ab_bank_sel,
    input  logic                    ab_st_en,
    input  logic [AW_AB-1:0]        ab_st_addr,
    input  logic                    ab_fill_en, ab_fill_we,
    input  logic [AW_AB-1:0]        ab_fill_addr,
    input  logic [W_AB-1:0]         ab_fill_wdata,

    // ====== WB (weight) ======
    input  logic                    wb_slp, wb_bank_sel,
    input  logic                    wb_st_en,
    input  logic [AW_AB-1:0]        wb_st_addr,
    input  logic                    wb_fill_en, wb_fill_we,
    input  logic [AW_AB-1:0]        wb_fill_addr,
    input  logic [W_AB-1:0]         wb_fill_wdata,

    // ====== OB (psum) ======
    input  logic                    ob_slp, ob_bank_sel,
    input  logic                    ob_st_en,
    input  logic [AW_OB-1:0]        ob_st_addr,
    input  logic                    ob_drain_en,
    input  logic [AW_OB-1:0]        ob_drain_addr,
    output logic [W_OB-1:0]         ob_drain_rdata,

    // ====== array side ======
    output logic [D-1:0][15:0]      a_out,
    output logic [D-1:0][15:0]      w_out,
    input  logic [D-1:0][31:0]      p_in
);

    // ---- AB/WB stream (feed) ports ----
    logic [W_AB-1:0] ab_rd, wb_rd;
    logic [W_AB-1:0] abwb_mask;
    // per-row read mask: expand each block enable to its 16-bit lanes
    generate
        for (genvar r = 0; r < D; r++) begin : gen_mask
            assign abwb_mask[r*16 +: 16] = {16{blk_en[r/BLK_ROWS]}};
        end
    endgenerate

    // AB lane: stream port reads toward the array, back port is filled from outside
    ppbuf_deep_ws2m #(.PORT_W(W_AB), .DEPTH(DEPTH_AB)) u_ab (
        .clk(clk), .rst_n(rst_n), .slp(ab_slp), .bank_sel(ab_bank_sel),
        .st_en(ab_st_en), .st_we(1'b0), .st_addr(ab_st_addr), .st_wdata('0),
        .st_mask(abwb_mask), .st_rdata(ab_rd),
        .bk_en(ab_fill_en), .bk_we(ab_fill_we), .bk_addr(ab_fill_addr),
        .bk_wdata(ab_fill_wdata), .bk_rdata());
    // WB lane: same structure as AB, feeds the top-edge weights
    ppbuf_deep_ws2m #(.PORT_W(W_AB), .DEPTH(DEPTH_AB)) u_wb (
        .clk(clk), .rst_n(rst_n), .slp(wb_slp), .bank_sel(wb_bank_sel),
        .st_en(wb_st_en), .st_we(1'b0), .st_addr(wb_st_addr), .st_wdata('0),
        .st_mask(abwb_mask), .st_rdata(wb_rd),
        .bk_en(wb_fill_en), .bk_we(wb_fill_we), .bk_addr(wb_fill_addr),
        .bk_wdata(wb_fill_wdata), .bk_rdata());
    // split the wide read words into per-row 16-bit lanes
    generate
        for (genvar r = 0; r < D; r++) begin : gen_out
            assign a_out[r] = ab_rd[r*16 +: 16];
            assign w_out[r] = wb_rd[r*16 +: 16];
        end
    endgenerate

    // ---- OB collect port (stream write = p_in; back drain read) ----
    logic [W_OB-1:0] ob_st_wdata;
    // pack the per-row 32-bit psums into one wide write word
    generate
        for (genvar r = 0; r < D; r++) assign ob_st_wdata[r*32 +: 32] = p_in[r];
    endgenerate
    // OB lane: stream port writes psums, back port drains them to the channel
    ppbuf_deep_ws2m #(.PORT_W(W_OB), .DEPTH(DEPTH_OB)) u_ob (
        .clk(clk), .rst_n(rst_n), .slp(ob_slp), .bank_sel(ob_bank_sel),
        .st_en(ob_st_en), .st_we(1'b1), .st_addr(ob_st_addr), .st_wdata(ob_st_wdata),
        .st_mask('1), .st_rdata(),
        .bk_en(ob_drain_en), .bk_we(1'b0), .bk_addr(ob_drain_addr),
        .bk_wdata('0), .bk_rdata(ob_drain_rdata));
endmodule
