// chip_ws_std.sv — standard weight-stationary chip (128×128 WS2 mesh + three ping-pong wide buffers)
//
// 2026-07-27: standard WS chip built on the WS mesh (WS2 grouped-triangle skew,
// treated as standard WS).
//   - Array: array_top_ws2 D=128 = 16384-PE plain mesh (weights enter from the top and
//     stay resident, activations flow left→right, psums accumulate top→bottom).
//   - Operand memory: operand_mem_ws2m (single block, N_BLK=1), three ping-pong
//     double-buffered wide buffers:
//       input (AB) 2 MB physical / weight (WB) 2 MB physical / psum-output (OB) 4 MB physical
//       (4096 depth per bank per buffer = 4×1024×128 depth stack; ping-pong dual bank included).
//   - **No L2 main memory** (chip = mesh + the three operand buffers only).
//   - AB/WB are pre-filled by the outside (controller/TB) through the fill ports with the
//     WS2 group-stagger layout; the stream ports feed the array.
//     The OB stream port collects c_out; the drain port reads back to the channel.
//   - a_out→a_in (left edge), w_out→w_top_in (top-edge weights), c_out (bottom-edge psums)→OB p_in.

module chip_ws_std #(
    // array size / skew-triangle size / buffer geometry
    parameter int D        = 128,
    parameter int TRI      = 8,
    parameter int DEPTH    = 4096,             // logical depth per bank (4×1024)
    parameter int W_AB     = D * 16,
    parameter int W_OB     = D * 32,
    parameter int AW_AB    = $clog2(DEPTH),
    parameter int AW_OB    = $clog2(DEPTH)
) (
    input  logic                     clk, rst_n,
    input  logic                     w_latch,          // weight latch control, straight in

    // operand_mem control (single unit)
    input  logic                     ab_slp, wb_slp, ob_slp,
    input  logic                     ab_bank_sel, wb_bank_sel, ob_bank_sel,
    input  logic                     ab_st_en, wb_st_en,
    input  logic [AW_AB-1:0]         ab_st_addr, wb_st_addr,
    input  logic                     ab_fill_en, ab_fill_we, wb_fill_en, wb_fill_we,
    input  logic [AW_AB-1:0]         ab_fill_addr, wb_fill_addr,
    input  logic [W_AB-1:0]          ab_fill_wdata, wb_fill_wdata,
    input  logic                     ob_st_en, ob_drain_en,
    input  logic [AW_OB-1:0]         ob_st_addr, ob_drain_addr,
    output logic [W_OB-1:0]          ob_drain_rdata,

    // observation
    output logic [D-1:0][31:0]       c_out_obs
);
    // lane buses between the operand memory and the array
    logic [D-1:0][15:0] a_lane, w_lane;
    logic [D-1:0][31:0] p_lane;

    // 128x128 WS2 mesh: weights from w_lane, activations from a_lane, psums to p_lane
    array_top_ws2 #(.D(D), .TRI(TRI)) u_array (
        .clk(clk), .rst_n(rst_n),
        .w_top_in(w_lane), .w_latch(w_latch), .a_in(a_lane), .c_out(p_lane)
    );
    // bottom-edge psums exposed for observation
    assign c_out_obs = p_lane;

    // three ping-pong wide buffers (AB/WB/OB), single block, mask tied high
    operand_mem_ws2m #(.D(D), .N_BLK(1), .DEPTH_AB(DEPTH), .DEPTH_OB(DEPTH)) u_mem (
        .clk(clk), .rst_n(rst_n), .blk_en(1'b1),
        .ab_slp(ab_slp), .ab_bank_sel(ab_bank_sel),
        .ab_st_en(ab_st_en), .ab_st_addr(ab_st_addr),
        .ab_fill_en(ab_fill_en), .ab_fill_we(ab_fill_we),
        .ab_fill_addr(ab_fill_addr), .ab_fill_wdata(ab_fill_wdata),
        .wb_slp(wb_slp), .wb_bank_sel(wb_bank_sel),
        .wb_st_en(wb_st_en), .wb_st_addr(wb_st_addr),
        .wb_fill_en(wb_fill_en), .wb_fill_we(wb_fill_we),
        .wb_fill_addr(wb_fill_addr), .wb_fill_wdata(wb_fill_wdata),
        .ob_slp(ob_slp), .ob_bank_sel(ob_bank_sel),
        .ob_st_en(ob_st_en), .ob_st_addr(ob_st_addr),
        .ob_drain_en(ob_drain_en), .ob_drain_addr(ob_drain_addr),
        .ob_drain_rdata(ob_drain_rdata),
        .a_out(a_lane), .w_out(w_lane), .p_in(p_lane));
endmodule
