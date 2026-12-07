// fpnew_bf16_fp32_fma.sv — combinational BF16 x BF16 + FP32 -> FP32 fused
// multiply-add wrapper around FPnew's fpnew_fma_multi (no internal pipeline).
module fpnew_bf16_fp32_fma #(
    // a/b are BF16 (W_A), the addend c and the result are FP32 (W_C/W_P)
    parameter int unsigned W_A = ttsa_fp_pkg::BF16_W,
    parameter int unsigned W_C = ttsa_fp_pkg::FP32_W,
    parameter int unsigned W_P = ttsa_fp_pkg::FP32_W,
    localparam int unsigned WIDTH = fpnew_pkg::max_fp_width(ttsa_fp_pkg::BF16_FP32_FMT_MASK)
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic [W_A-1:0] a_i,
    input  logic [W_A-1:0] b_i,
    input  logic [W_C-1:0] c_i,
    output logic [W_P-1:0] result_o
);

    // FPnew operand bundle and per-format boxing flags
    logic [2:0][WIDTH-1:0] operands;
    logic [fpnew_pkg::NUM_FP_FORMATS-1:0][2:0] is_boxed;

    // raw FPnew result plus sinks for the handshake/status outputs we do not use
    logic [WIDTH-1:0]   raw_result;
    fpnew_pkg::status_t unused_status;
    logic               unused_in_ready;
    logic               unused_extension_bit;
    logic               unused_busy;
    logic               unused_mask;
    logic               unused_aux;
    logic               unused_early_valid;
    logic               unused_tag;

    // Zero-extend the BF16 operands to the FPnew datapath width; c_i is already FP32.
    assign operands[0] = {{(WIDTH-W_A){1'b0}}, a_i};
    assign operands[1] = {{(WIDTH-W_A){1'b0}}, b_i};
    assign operands[2] = c_i;
    assign is_boxed    = '1;
    assign result_o    = raw_result[W_P-1:0];

    // Fixed BF16 x BF16 + FP32 -> FP32 FMADD datapath.
    fpnew_fma_multi #(
        .FpFmtConfig ( ttsa_fp_pkg::BF16_FP32_FMT_MASK ),
        .NumPipeRegs ( 0                               ),
        .PipeConfig  ( fpnew_pkg::BEFORE              ),
        .TagType     ( logic                           ),
        .AuxType     ( logic                           )
    ) u_fma (
        .clk_i             ( 1'b0                ),
        .rst_ni            ( 1'b1                ),
        .operands_i        ( operands            ),
        .is_boxed_i        ( is_boxed            ),
        .rnd_mode_i        ( fpnew_pkg::RNE      ),
        .op_i              ( fpnew_pkg::FMADD    ),
        .op_mod_i          ( 1'b0                ),
        .src_fmt_i         ( fpnew_pkg::FP16ALT  ),
        .src2_fmt_i        ( fpnew_pkg::FP32     ),
        .dst_fmt_i         ( fpnew_pkg::FP32     ),
        .tag_i             ( 1'b0                ),
        .mask_i            ( 1'b0                ),
        .aux_i             ( 1'b0                ),
        .in_valid_i        ( 1'b1                ),
        .in_ready_o        ( unused_in_ready     ),
        .flush_i           ( 1'b0                ),
        .result_o          ( raw_result          ),
        .status_o          ( unused_status       ),
        .extension_bit_o   ( unused_extension_bit ),
        .tag_o             ( unused_tag          ),
        .mask_o            ( unused_mask         ),
        .aux_o             ( unused_aux          ),
        .out_valid_o       (                    ),
        .out_ready_i       ( 1'b1                ),
        .busy_o            ( unused_busy         ),
        .reg_ena_i         ( 1'b0                ),
        .early_out_valid_o ( unused_early_valid  )
    );

endmodule
