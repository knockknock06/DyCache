// vpu128.sv — 128-lane FP32-in / FP32-out vector processing unit (VPU) for
// LLM inference, in the style of the TPU vector unit: the matrix unit
// accumulates BF16 products in FP32, and this 128-lane SIMD stage consumes
// those FP32 accumulators, applies the requested vector op, and returns FP32
// (with an explicit CVT_BF16 op for the downcast that feeds the next matrix
// pass — its result is the BF16 value carried in FP32 format, i.e. the top
// 16 output bits ARE the BF16 word).
//
// HIERARCHICAL STRUCTURE (for ILM synthesis):
//   This top is a thin shell around 128 instances of `vpu_lane` (the per-lane
//   9-stage PE) plus the small cross-lane reduction/broadcast network needed
//   by the three vector-wide fused ops (SOFTMAX / RMSNORM / LAYERNORM).  The
//   lane holds all per-lane datapath; the reductions here are:
//     s2  softmax vector max  + norm max finite exponent   (over x1_o)
//     s4  norm sum / sum-of-squares group-8 partials       (over A3_o)
//     s5  norm sum / sum-of-squares totals; softmax exp-sum (over w4_o)
//     s6  softmax log2 leading term; norm variance
//     s7  norm rsqrt(variance)
//   Each reduction result is registered with the same valid pipeline the lane
//   uses and broadcast back to every lane, so stage alignment is bit-identical
//   to the original flat design.  Synthesize `vpu_lane` once (standalone ->
//   ILM), then this top instantiates it 128x; Genus no longer flattens ~13M
//   generic instances into a single un-partitionable module.
//
// Ops (in_op, per vector, freely interleavable cycle by cycle):
//
//   FP32-exact (RNE, FTZ, no denormals):
//     BYPASS    y = x                      identity readout
//     CVT_BF16  y = fp32(bf16_rne(x))     downcast for the matrix unit
//     RELU      y = max(x, 0)              exact (no rounding at all)
//     ADD       y = x + x2                 full 24-bit align, one rounding
//     MUL       y = x * x2                 full 24x24 product, one rounding
//
//   FP32 transcendental primitives (faithful, ~1-2 ulp; TB-measured):
//     EXP       y = e^x                    2^(x*log2e): Q8.30 range reduction,
//                                          256-entry 2^f table x quadratic
//     RECIP     y = 1/x                    512-entry interpolated seed
//                                          (~2^-20) + 1 Newton-Raphson
//     RSQRT     y = 1/sqrt(x)              512-entry two-octave interpolated
//                                          seed + 1 Newton-Raphson
//
//   Fused macro-ops (LUT-grade values, documented precision, FP32 container):
//     GELU/SILU y = gelu/silu(x)           256-entry sign-split LUTs (~0.02)
//     SOFTMAX   y = softmax(a*x)           base-2 LUT exp, division-free
//                                          log-sum-exp, in_kscale folds 1/sqrt(d)
//     RMSNORM   y = x/rms(x)               single-pass exact integer core
//     LAYERNORM y = (x-mean)/stddev        single-pass exact integer core
//
// Pipeline: 9 stages, 1 vector/cycle, uniform 9-cycle latency for every op.
// (The final norm scale is split across s8/s9 — s8 does the per-lane
// rsqrt(var) multiply, s9 the abs + FP32 encode — so the cross-lane rm7
// broadcast fanout no longer shares a cycle with the 56-bit encode.)
//
// `in_kscale` (Q1.16, = round(2^16*log2(e)*a)) is quasi-static: change it
// only with no softmax vector in flight.  `in_vec2` is only read by ADD/MUL.

import vpu_lut_pkg::*;

module vpu128 #(
    parameter int unsigned N    = 128,  // vector length (power of two)
    parameter int unsigned W_IN = 32    // FP32 lanes in and out (do not override)
) (
    input  logic                 clk,
    input  logic                 rst_n,

    input  logic                 in_valid,
    input  logic [3:0]           in_op,      // op select, per vector
    input  logic [N*W_IN-1:0]    in_vec,     // packed FP32: lane j = [j*32 +: 32]
    input  logic [N*W_IN-1:0]    in_vec2,    // second operand (ADD/MUL only)
    input  logic [16:0]          in_kscale,  // softmax: Q1.16 scale*log2(e)

    output logic                 out_valid,  // in_valid delayed 9 cycles
    output logic [N*W_IN-1:0]    out_vec     // packed FP32 results
);
    // Only op code the top decodes (selects the s6 variance formula).
    localparam logic [3:0] OP_LAYERNORM = 4'd12;

    // ---------------------------------------------------------------------
    // Cross-lane FP32 key helpers (softmax max tree).
    // ---------------------------------------------------------------------
    // monotonic unsigned key (numeric FP32 order), NaN forced to the minimum
    function automatic logic [W_IN-1:0] key_f(input logic [W_IN-1:0] a);
        if ((a[30:23] == 8'hFF) && (a[22:0] != '0)) key_f = '0;         // NaN
        else key_f = a[31] ? ~a : {1'b1, a[30:0]};
    endfunction
    // inverse of key_f: recover the FP32 word of the tree winner
    function automatic logic [W_IN-1:0] unkey_f(input logic [W_IN-1:0] k);
        unkey_f = k[31] ? {1'b0, k[30:0]} : ~k;
    endfunction

    // ---------------------------------------------------------------------
    // Per-lane interface wires.
    // ---------------------------------------------------------------------
    logic [W_IN-1:0]     x1_o   [N];   // lane s1 reg  (max / max-exp trees)
    logic signed [16:0]  A3_o   [N];   // lane s3 reg  (norm sums)
    logic [13:0]         w4_o   [N];   // lane s4 reg  (softmax exp-sum)
    logic [W_IN-1:0]     out_o  [N];   // lane s8 result

    // ---------------------------------------------------------------------
    // Broadcast scalars (registers, mirroring the flat design's scalar pipe).
    // ---------------------------------------------------------------------
    logic [W_IN-1:0]     max2_q;               // softmax vector max
    logic [7:0]          emax2_q;              // norm max finite exponent
    logic signed [20:0]  sp4_q  [N/8];         // norm sum partials (group of 8)
    logic [33:0]         sqp4_q [N/8];         // norm sum-of-squares partials
    logic [23:0]         sum5_q;               // softmax sum (Q8.16)
    logic signed [23:0]  S5_q;                 // norm sum
    logic [37:0]         Sq5_q;                // norm sum-of-squares
    logic [44:0]         V6_q;                 // norm variance numerator
    logic [16:0]         rm7_q;                // rsqrt(var) mantissa
    logic [5:0]          t7_q;                 // rsqrt(var) exponent term
    logic                vz7_q;                // variance == 0

    // Op / valid pipelines mirrored in the top (same gating as the lanes).
    logic [3:0]          op1_q, op2_q, op3_q, op4_q, op5_q;
    logic                v1_q, v2_q, v3_q, v4_q, v5_q, v6_q, v7_q, v8_q, v9_q;

    // Combinational reduction outputs broadcast to the lanes this cycle.
    logic signed [23:0]  S_c;                  // s5 norm sum (fed to lane D_c)
    logic [10:0]         lq_c;                 // s6 softmax log2 leading term
    logic                sum_nz_c;             // s6 softmax sum != 0

    // ---------------------------------------------------------------------
    // 128 lane PEs.
    // ---------------------------------------------------------------------
    genvar gi;
    generate
        for (gi = 0; gi < int'(N); gi++) begin : g_lane
            // No parameter override: vpu_lane's W_IN defaults to 32, matching
            // this top (W_IN is fixed at 32).  Keeping the instance
            // non-parameterized lets phase-2 synthesis link the 128 instances
            // to the pre-mapped (non-parameterized) vpu_lane netlist.
            vpu_lane u_lane (
                .clk      (clk),
                .rst_n    (rst_n),
                .in_valid (in_valid),
                .in_op    (in_op),
                .in_x     (in_vec [gi*W_IN +: W_IN]),
                .in_x2    (in_vec2[gi*W_IN +: W_IN]),
                .in_kscale(in_kscale),
                .max2_i   (max2_q),
                .emax2_i  (emax2_q),
                .S_i      (S_c),
                .lq_i     (lq_c),
                .sum_nz_i (sum_nz_c),
                .rm7_i    (rm7_q),
                .t7_i     (t7_q),
                .vz7_i    (vz7_q),
                .x1_o     (x1_o[gi]),
                .A3_o     (A3_o[gi]),
                .w4_o     (w4_o[gi]),
                .out_o    (out_o[gi])
            );
        end
    endgenerate

    // ---------------------------------------------------------------------
    // s2 comb: softmax max (32-bit key tree) and norm max-exponent tree.
    // ---------------------------------------------------------------------
    logic [W_IN-1:0] max_c;
    always_comb begin
        logic [W_IN-1:0] t [N];
        for (int i = 0; i < int'(N); i++)
            t[i] = key_f(x1_o[i]);
        for (int m = int'(N) / 2; m >= 1; m = m / 2)
            for (int i = 0; i < m; i++)
                t[i] = (t[2*i] > t[2*i+1]) ? t[2*i] : t[2*i+1];
        max_c = unkey_f(t[0]);
    end

    // Max finite exponent over the lane x1 exports (Inf/NaN exponent -> 0).
    logic [7:0] emax_c;
    always_comb begin
        logic [7:0] t [N];
        for (int i = 0; i < int'(N); i++)
            t[i] = (x1_o[i][30:23] == 8'hFF) ? 8'd0 : x1_o[i][30:23];
        for (int m = int'(N) / 2; m >= 1; m = m / 2)
            for (int i = 0; i < m; i++)
                t[i] = (t[2*i] > t[2*i+1]) ? t[2*i] : t[2*i+1];
        emax_c = t[0];
    end

    // ---------------------------------------------------------------------
    // s4 comb: norm partial trees (group of 8) over lane A3 exports.
    // ---------------------------------------------------------------------
    logic signed [20:0] sp_c  [N/8];
    logic [33:0]        sqp_c [N/8];
    always_comb begin
        for (int g = 0; g < int'(N)/8; g++) begin
            logic signed [20:0] sacc;
            logic [33:0]        sqacc;
            sacc  = '0;
            sqacc = '0;
            for (int j = 0; j < 8; j++) begin
                sacc  = sacc + 21'(A3_o[g*8+j]);
                sqacc = sqacc + 34'(A3_o[g*8+j] * A3_o[g*8+j]);
            end
            sp_c[g]  = sacc;
            sqp_c[g] = sqacc;
        end
    end

    // ---------------------------------------------------------------------
    // s5 comb: softmax exp LUT + sum; norm partial-tree totals.
    // ---------------------------------------------------------------------
    logic [23:0]        sum_c;
    logic [37:0]        Sq_c;
    always_comb begin
        logic [16:0] e17;
        sum_c = '0;
        for (int i = 0; i < int'(N); i++) begin
            e17 = 17'(32'(exp2_lut_f(w4_o[i][7:0])) >> w4_o[i][13:8]);
            sum_c = sum_c + 24'(e17);
        end
        S_c  = '0;
        Sq_c = '0;
        for (int g = 0; g < int'(N)/8; g++) begin
            S_c  = S_c + 24'(sp4_q[g]);
            Sq_c = Sq_c + 38'(sqp4_q[g]);
        end
    end

    // ---------------------------------------------------------------------
    // s6 comb: softmax log2 leading term; norm variance numerator.
    // ---------------------------------------------------------------------
    always_comb begin
        int          lead;
        sum_nz_c = (sum5_q != 24'd0);
        lead = 16;
        for (int b = 23; b >= 16; b--)
            if (sum5_q[b]) begin lead = b; break; end
        lq_c = {3'(lead - 16), log2_lut_f(8'(sum5_q >> (lead - 8)))};
    end

    // Variance numerator: 128*sum(x^2) - sum(x)^2 (LayerNorm) or 128*sum(x^2) (RMSNorm).
    logic [44:0] V_c;
    always_comb begin
        logic [44:0] sq128, ssq;
        sq128 = 45'(Sq5_q) << 7;
        ssq   = 45'(S5_q * S5_q);
        V_c   = (op5_q == OP_LAYERNORM) ? (sq128 - ssq) : sq128;
    end

    // ---------------------------------------------------------------------
    // s7 comb: norm leading-one + rsqrt LUT.
    // ---------------------------------------------------------------------
    logic [16:0] rm_c;
    logic [5:0]  t_c;
    always_comb begin
        int p, tt, shr;
        logic [8:0] idx;
        p = 0;
        for (int i = 44; i >= 0; i--)
            if (V6_q[i]) begin p = i; break; end
        tt  = p / 2;
        shr = 2 * tt - 7;
        idx = (shr >= 0) ? 9'((V6_q >> shr) - 45'd128)
                         : 9'((V6_q << (-shr)) - 45'd128);
        rm_c = rsqrt_lut_f(idx);
        t_c  = 6'(tt);
    end

    // ---------------------------------------------------------------------
    // Sequential: cross-lane scalar pipe (same valid gating as the flat top).
    // ---------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int g = 0; g < int'(N)/8; g++) begin
                sp4_q[g] <= '0; sqp4_q[g] <= '0;
            end
            max2_q <= '0; emax2_q <= '0;
            sum5_q <= '0; S5_q <= '0; Sq5_q <= '0; V6_q <= '0;
            rm7_q <= '0; t7_q <= '0; vz7_q <= '0;
            {op1_q, op2_q, op3_q, op4_q, op5_q} <= '0;
            {v1_q, v2_q, v3_q, v4_q, v5_q, v6_q, v7_q, v8_q, v9_q} <= '0;
        end else begin
            v1_q <= in_valid;
            v2_q <= v1_q;   v3_q <= v2_q;   v4_q <= v3_q;
            v5_q <= v4_q;   v6_q <= v5_q;   v7_q <= v6_q;   v8_q <= v7_q;
            v9_q <= v8_q;
            if (in_valid) op1_q <= in_op;
            if (v1_q) begin
                max2_q  <= max_c;
                emax2_q <= emax_c;
                op2_q   <= op1_q;
            end
            if (v2_q) op3_q <= op2_q;
            if (v3_q) begin
                for (int g = 0; g < int'(N)/8; g++) begin
                    sp4_q[g]  <= sp_c[g];
                    sqp4_q[g] <= sqp_c[g];
                end
                op4_q <= op3_q;
            end
            if (v4_q) begin
                sum5_q <= sum_c;
                S5_q   <= S_c;
                Sq5_q  <= Sq_c;
                op5_q  <= op4_q;
            end
            if (v5_q) V6_q <= V_c;
            if (v6_q) begin
                rm7_q <= rm_c;
                t7_q  <= t_c;
                vz7_q <= (V6_q == '0);
            end
        end
    end

    // Output assembly: lanes register their s8 result under v7_q; concatenate.
    always_comb begin
        for (int i = 0; i < int'(N); i++)
            out_vec[i*W_IN +: W_IN] = out_o[i];
    end
    // in_valid delayed by the 9-stage pipeline.
    assign out_valid = v9_q;
endmodule
