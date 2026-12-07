// pe_baseline_bf16_fp32.sv — weight-stationary PE: weights shift in vertically
// and freeze on w_latch, activations pass left->right, psums accumulate
// top->bottom through one BF16xBF16+FP32 FMA per cycle.
module pe_baseline_bf16_fp32 #(
    parameter int unsigned W_A = ttsa_fp_pkg::BF16_W,   // activation/weight width (BF16)
    parameter int unsigned W_P = ttsa_fp_pkg::FP32_W    // psum width (FP32)
) (
    input  logic           clk,
    input  logic           rst_n,
    // vertical weight shift chain + horizontal latch pulse
    input  logic [W_A-1:0] w_shift_in,
    output logic [W_A-1:0] w_shift_out,
    input  logic           w_latch_in,
    output logic           w_latch_out,
    // horizontal activation chain and vertical psum chain
    input  logic [W_A-1:0] a_in,
    output logic [W_A-1:0] a_out,
    input  logic [W_P-1:0] psum_in,
    output logic [W_P-1:0] psum_out
);

    logic [W_A-1:0] w_reg;      // resident weight
    logic           frozen;     // set once w_latch arrives; stops the weight shift
    logic [W_P-1:0] mac_result;

    // Weight register: shifts while not frozen, holds forever after the latch pulse.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg  <= '0;
            frozen <= 1'b0;
        end else begin
            if (w_latch_in && !frozen)
                frozen <= 1'b1;
            if (!frozen)
                w_reg <= w_shift_in;
        end
    end

    // pass the current weight down to the PE below
    assign w_shift_out = w_reg;

    // Latch pulse propagates one PE to the right per cycle.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            w_latch_out <= 1'b0;
        else
            w_latch_out <= w_latch_in;
    end

    // Activation register: one-cycle delay toward the PE on the right.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            a_out <= '0;
        else
            a_out <= a_in;
    end

    // mac_result = a_in * w_reg + psum_in (combinational FMA)
    fpnew_bf16_fp32_fma #(
        .W_A ( W_A ),
        .W_C ( W_P ),
        .W_P ( W_P )
    ) u_fma (
        .clk      ( clk        ),
        .rst_n    ( rst_n      ),
        .a_i      ( a_in       ),
        .b_i      ( w_reg      ),
        .c_i      ( psum_in    ),
        .result_o ( mac_result )
    );

    // Psum register: one-cycle delay toward the PE below.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            psum_out <= '0;
        else
            psum_out <= mac_result;
    end

endmodule
