// sa_baseline2_bf16_fp32.sv — D×D weight-stationary SA, GROUPED skew shift
// registers (8-row/8-col triangles, one per 8-lane group).
//
// vs sa_baseline_bf16_fp32 (WS1): 3 full-height (D-stage) skew banks become
// D/TRI groups of TRI×TRI triangles. Cross-group delay (TRI, 2*TRI, 3*TRI, ...)
// is supplied by the caller's start-cycle staggering (one group per TRI cycles),
// not by hardware delay. Lane k mod TRI inside its group carries (k mod TRI)
// register stages, matching WS1's per-row latency once start-stagger is applied.
//
// Resource accounting (D=32, TRI=8, 4 groups, W_A=16, W_P=32):
//   per group:     0+1+2+...+(TRI-1) = TRI*(TRI-1)/2 = 28 reg
//   per boundary:  D/TRI * 28        = 112 reg
//   3 boundaries:  weight col-skew (W_A) + act row-skew (W_A) + psum out-skew (W_P)
//                  = 112*16 + 112*16 + 112*32 = 7168 bit, 336 reg total
//
// WS1 for the same D: 3 * D*(D-1)/2 = 1488 reg, 31744 bit. WS2 saves 1152 reg
// (≈77.4% bit reduction) while keeping per-row arrival cycle identical when
// caller staggers group g by g*TRI cycles.

module sa_baseline2_bf16_fp32 #(
    parameter int unsigned D = 32,
    parameter int unsigned TRI = 8,
    parameter int unsigned W_A = ttsa_fp_pkg::BF16_W,
    parameter int unsigned W_P = ttsa_fp_pkg::FP32_W
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic [D-1:0][W_A-1:0] w_top_in,   // caller staggers group g by g*TRI cycles
    input  logic                  w_latch,    // single latch pulse, propagates horizontally
    input  logic [D-1:0][W_A-1:0] a_in,       // caller staggers group g by g*TRI cycles
    output logic [D-1:0][W_P-1:0] c_out       // de-skewed within group only; caller handles
                                              // cross-group capture timing (g*TRI offset)
);

    genvar k, j;

    // skewed edge inputs and the inter-PE wiring grids (index = row/col boundary)
    logic [W_A-1:0] w_col_skewed [D];
    logic [W_A-1:0] a_row_skewed [D];
    logic [W_A-1:0] w_vert  [D+1][D];
    logic [W_A-1:0] a_horiz [D][D+1];
    logic [W_P-1:0] p_vert  [D+1][D];
    logic           l_horiz [D][D+1];

    // ====== Weight col-skew: 8-col triangle per group, lane = j mod TRI stages ======
    generate
        for (j = 0; j < D; j++) begin : gen_w_col_tri
            localparam int unsigned LANE = j % TRI;
            if (LANE == 0) begin : lane0
                // first lane of each group: no delay
                assign w_col_skewed[j] = w_top_in[j];
            end else begin : laneN
                // LANE-stage shift register delaying this column's weights
                logic [W_A-1:0] sr [LANE];
                integer i;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n)
                        for (i = 0; i < LANE; i++) sr[i] <= '0;
                    else begin
                        sr[0] <= w_top_in[j];
                        for (i = 1; i < LANE; i++) sr[i] <= sr[i-1];
                    end
                end
                assign w_col_skewed[j] = sr[LANE-1];
            end
        end
    endgenerate

    // ====== Act row-skew: 8-row triangle per group, lane = k mod TRI stages ======
    generate
        for (k = 0; k < D; k++) begin : gen_a_row_tri
            localparam int unsigned LANE = k % TRI;
            if (LANE == 0) begin : lane0
                // first lane of each group: no delay
                assign a_row_skewed[k] = a_in[k];
            end else begin : laneN
                // LANE-stage shift register delaying this row's activations
                logic [W_A-1:0] sr [LANE];
                integer i;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n)
                        for (i = 0; i < LANE; i++) sr[i] <= '0;
                    else begin
                        sr[0] <= a_in[k];
                        for (i = 1; i < LANE; i++) sr[i] <= sr[i-1];
                    end
                end
                assign a_row_skewed[k] = sr[LANE-1];
            end
        end
    endgenerate

    // ====== Mesh PEs (unchanged) ======
    generate
        // top edge: skewed weights enter, psum chain starts at zero
        for (j = 0; j < D; j++) begin : gen_top
            assign w_vert[0][j] = w_col_skewed[j];
            assign p_vert[0][j] = '0;
        end
        // left edge: skewed activations and the latch pulse enter every row
        for (k = 0; k < D; k++) begin : gen_left
            assign a_horiz[k][0] = a_row_skewed[k];
            assign l_horiz[k][0] = w_latch;
        end
        // D x D PE grid wired to its four neighbours
        for (k = 0; k < D; k++) begin : gen_row
            for (j = 0; j < D; j++) begin : gen_col
                pe_baseline_bf16_fp32 #(
                    .W_A ( W_A ),
                    .W_P ( W_P )
                ) u_pe (
                    .clk         ( clk             ),
                    .rst_n       ( rst_n           ),
                    .w_shift_in  ( w_vert[k][j]    ),
                    .w_shift_out ( w_vert[k+1][j]  ),
                    .w_latch_in  ( l_horiz[k][j]   ),
                    .w_latch_out ( l_horiz[k][j+1] ),
                    .a_in        ( a_horiz[k][j]   ),
                    .a_out       ( a_horiz[k][j+1] ),
                    .psum_in     ( p_vert[k][j]    ),
                    .psum_out    ( p_vert[k+1][j]  )
                );
            end
        end
    endgenerate

    // ====== Psum out-skew: reverse 8-col triangle per group, lane = (TRI-1) - (j mod TRI) stages ======
    generate
        for (j = 0; j < D; j++) begin : gen_out_tri
            localparam int unsigned LANE = (TRI - 1) - (j % TRI);
            if (LANE == 0) begin : lane0
                // last lane of each group: no delay
                assign c_out[j] = p_vert[D][j];
            end else begin : laneN
                // LANE-stage shift register re-aligning this column's psums
                logic [W_P-1:0] sr [LANE];
                integer i;
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n)
                        for (i = 0; i < LANE; i++) sr[i] <= '0;
                    else begin
                        sr[0] <= p_vert[D][j];
                        for (i = 1; i < LANE; i++) sr[i] <= sr[i-1];
                    end
                end
                assign c_out[j] = sr[LANE-1];
            end
        end
    endgenerate

endmodule
