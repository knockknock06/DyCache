// vpu_lane.sv — one lane (PE) of the vpu128 128-lane LLM vector unit.
//
// This is the per-lane 9-stage datapath, extracted from the original flat
// vpu128 so that hierarchical (ILM) synthesis can build ONE lane and
// replicate it 128x, instead of flattening ~13M generic instances into a
// single un-partitionable module.  (The norm final scale is split s8/s9: s8
// does the rsqrt(var) multiply, s9 the abs + FP32 encode, keeping the
// cross-lane rm7 broadcast fanout off the encode's critical path.)
//
// Everything here is per-lane and independent.  The three cross-lane fused
// ops (SOFTMAX / RMSNORM / LAYERNORM) need vector-wide reductions; those
// reduction/broadcast trees live in the vpu128 top.  The lane exports its
// contributions to those trees (x1_o for the softmax-max / norm-max-exp
// trees, A3_o for the norm sum / sum-of-squares, w4_o for the softmax
// exp-sum) and imports the resulting broadcast scalars at the matching
// pipeline stage (max2_i,emax2_i at s3; S_i at s5; lq_i/sum_nz_i at s6;
// rm7_i/t7_i/vz7_i at s8).  Because the top registers those scalars with the
// same valid pipeline the lane uses, stage alignment is identical to the
// original flat design (the added s9 only re-times the norm encode).
//
// See vpu128.sv for the op menu, numerics and pipeline documentation.

import vpu_lut_pkg::*;

module vpu_lane #(
    parameter int unsigned W_IN = 32    // FP32 lanes in and out (do not override)
) (
    // clock, asynchronous active-low reset, then the per-vector input:
    // valid, op select, this lane's two operands and the softmax scale
    input  logic                 clk,
    input  logic                 rst_n,

    input  logic                 in_valid,
    input  logic [3:0]           in_op,
    input  logic [W_IN-1:0]      in_x,       // this lane's in_vec  slice
    input  logic [W_IN-1:0]      in_x2,      // this lane's in_vec2 slice
    input  logic [16:0]          in_kscale,

    // broadcast scalars from the vpu128 top reductions
    input  logic [W_IN-1:0]      max2_i,     // s3: softmax vector max
    input  logic [7:0]           emax2_i,    // s3: norm max finite exponent
    input  logic signed [23:0]   S_i,        // s5: norm sum S_c (combinational)
    input  logic [10:0]          lq_i,       // s6: softmax log2 leading term
    input  logic                 sum_nz_i,   // s6: softmax sum != 0
    input  logic [16:0]          rm7_i,      // s8: rsqrt(var) mantissa
    input  logic [5:0]           t7_i,       // s8: rsqrt(var) exponent term
    input  logic                 vz7_i,      // s8: variance == 0

    // per-lane contributions to the top reduction trees
    output logic [W_IN-1:0]      x1_o,       // s1 reg (softmax-max / norm-max-exp)
    output logic signed [16:0]   A3_o,       // s3 reg (norm sum / sum-of-squares)
    output logic [13:0]          w4_o,       // s4 reg (softmax exp-sum)

    output logic [W_IN-1:0]      out_o       // s8 result
);
    // op encodings
    localparam logic [3:0] OP_BYPASS    = 4'd0;
    localparam logic [3:0] OP_CVT_BF16  = 4'd1;
    localparam logic [3:0] OP_RELU      = 4'd2;
    localparam logic [3:0] OP_GELU      = 4'd3;
    localparam logic [3:0] OP_SILU      = 4'd4;
    localparam logic [3:0] OP_EXP       = 4'd5;
    localparam logic [3:0] OP_RECIP     = 4'd6;
    localparam logic [3:0] OP_RSQRT     = 4'd7;
    localparam logic [3:0] OP_ADD       = 4'd8;
    localparam logic [3:0] OP_MUL       = 4'd9;
    localparam logic [3:0] OP_SOFTMAX   = 4'd10;
    localparam logic [3:0] OP_RMSNORM   = 4'd11;
    localparam logic [3:0] OP_LAYERNORM = 4'd12;

    // datapath widths and sentinel constants
    localparam int unsigned WB = 16;            // BF16 width (fused-op cores)
    localparam logic [13:0] WSAT  = 14'h3FFF;   // softmax dropped-lane marker
    localparam logic [21:0] USAT  = 22'h3FFFFF; // softmax u saturation (Q10.12)
    localparam logic [31:0] QNAN32 = 32'h7FC00000;
    localparam logic [31:0] PINF32 = 32'h7F800000;
    localparam logic [31:0] NINF32 = 32'hFF800000;
    localparam logic [31:0] ONE32  = 32'h3F800000;

    // ---------------------------------------------------------------------
    // FP32 helpers (per-lane; identical to the flat vpu128).
    // ---------------------------------------------------------------------
    // decode -> {is_nan, is_inf, sign, exp[7:0], mant[23:0] with hidden 1}
    function automatic logic [34:0] dec_f(input logic [W_IN-1:0] b);
        logic nan_, inf_, s_;
        logic [7:0]  e_;
        logic [23:0] m_;
        s_   = b[31];
        e_   = b[30:23];
        nan_ = (e_ == 8'hFF) && (b[22:0] != '0);
        inf_ = (e_ == 8'hFF) && (b[22:0] == '0);
        m_   = (e_ == 8'h00) ? 24'd0 : {1'b1, b[22:0]};
        dec_f = {nan_, inf_, s_, e_, m_};
    endfunction

    // shared fixed-point -> FP32 encoder: value = mag * 2^base, RNE, FTZ.
    function automatic logic [31:0] enc_fp32_f(input logic        s,
                                               input logic [55:0] mag,
                                               input int          base,
                                               input logic        sticky_in);
        logic [22:0] f;
        logic [23:0] fplus;
        logic        rnd, sticky;
        int q, e;
        if (mag == '0) return {s, 31'd0};
        q = 0;
        for (int i = 55; i >= 0; i--)
            if (mag[i]) begin q = i; break; end
        e = base + q + 127;
        f = (q >= 23) ? 23'(mag >> (q - 23)) : 23'(mag << (23 - q));
        rnd    = (q >= 24) && mag[q-24];
        sticky = sticky_in || ((q >= 25) && ((mag & ~(56'('1) << (q - 24))) != '0));
        if (rnd && (sticky || f[0])) begin
            fplus = 24'(f) + 24'd1;
            if (fplus[23]) begin f = 23'd0; e = e + 1; end
            else f = fplus[22:0];
        end
        if (e >= 255) return {s, 8'hFF, 23'd0};
        if (e <= 0)   return {s, 31'd0};
        return {s, 8'(e), f};
    endfunction

    // FP32 -> BF16 RNE cast (FTZ, signed zero kept), as a BF16 word
    function automatic logic [15:0] cast_f(input logic [W_IN-1:0] x);
        logic [15:0] up;
        logic        rnd;
        if ((x[30:23] == 8'hFF) && (x[22:0] != '0)) return 16'h7FC0;
        if (x[30:23] == 8'hFF) return {x[31], 8'hFF, 7'd0};
        if (x[30:23] == 8'h00) return {x[31], 15'd0};
        up  = x[31:16];
        rnd = (x[15:0] > 16'h8000) || ((x[15:0] == 16'h8000) && up[0]);
        return up + 16'(rnd);   // mantissa carry ripples into the exponent
    endfunction

    // {drop, u}: u = value(mx) - value(xi) >= 0 as Q10.12, saturated (softmax)
    function automatic logic [22:0] usub_f(input logic [W_IN-1:0] mx,
                                           input logic [W_IN-1:0] xi);
        logic mn, mi, ms, an, ai, as_;
        logic [7:0]  me, ae, eh, el;
        logic [23:0] mm, am, mh, ml;
        logic        add;
        logic [27:0] dh, dl;
        logic [28:0] d;
        logic [50:0] tmp;
        int de, sh;
        {mn, mi, ms, me, mm} = dec_f(mx);
        {an, ai, as_, ae, am} = dec_f(xi);
        if (an || (ai && as_))  return {1'b1, 22'd0};             // NaN / -Inf lane
        if (mi && !ms)          return (ai && !as_)
                                    ? {1'b0, 22'd0}               // max=+Inf: only
                                    : {1'b1, 22'd0};              //  +Inf survives
        if (mn || (mi && ms))   return {1'b1, 22'd0};             // max NaN / -Inf
        add = (ms != as_);
        if (add ? ((me > ae) || (me == ae && mm >= am)) : !ms) begin
            eh = me; mh = mm; el = ae; ml = am;
        end else begin
            eh = ae; mh = am; el = me; ml = mm;
        end
        if (mh == '0) return {1'b0, 22'd0};
        de = int'(eh) - int'(el);
        dl = (ml == '0 || de > 27) ? '0 : ((28'(ml) << 4) >> de);
        dh = 28'(mh) << 4;
        d  = add ? (29'(dh) + 29'(dl)) : (29'(dh) - 29'(dl));
        if (d == '0) return {1'b0, 22'd0};
        sh = int'(eh) - 142;                  // u_q = d << (eh - 127 - 27 + 12)
        if (sh >= 0) begin
            if (sh > 21) return {1'b0, USAT};
            tmp = 51'(d) << sh;
            return (tmp > 51'(USAT)) ? {1'b0, USAT} : {1'b0, tmp[21:0]};
        end else begin
            return (-sh > 28) ? {1'b0, 22'd0} : {1'b0, 22'(51'(d) >> (-sh))};
        end
    endfunction

    // GELU / SiLU via the sign-split LUTs; relu-shaped tails for |x| >= 8.
    function automatic logic [15:0] act_f(input logic [W_IN-1:0] x,
                                          input logic           is_silu);
        logic n_, i_, s_;
        logic [7:0]  e_;
        logic [23:0] m_;
        logic [7:0]  idx;
        {n_, i_, s_, e_, m_} = dec_f(x);
        if (n_) return 16'h7FC0;
        if (i_) return s_ ? 16'h0000 : {1'b0, 8'hFF, 7'd0};
        if (m_ == '0) return 16'h0000;
        if (e_ >= 8'd130) return s_ ? 16'h0000 : cast_f(x);   // |x| >= 8
        idx = (e_ < 8'd122) ? 8'd0 : 8'(m_ >> (9'd145 - 9'(e_)));
        if (is_silu) return s_ ? silu_neg_lut_f(idx) : silu_pos_lut_f(idx);
        else         return s_ ? gelu_neg_lut_f(idx) : gelu_pos_lut_f(idx);
    endfunction

    // norm-path alignment: lane value as signed Q2.14 in units of 2^(emax-127)
    function automatic logic signed [16:0] align_f(input logic [W_IN-1:0] x,
                                                   input logic [7:0] emax);
        logic n_, i_, s_;
        logic [7:0]  e_;
        logic [23:0] m_;
        logic [14:0] mag;
        int sh;
        {n_, i_, s_, e_, m_} = dec_f(x);
        if (n_ || i_ || m_ == '0) return 17'sd0;      // non-finite treated as 0
        sh = 9 + int'(emax) - int'(e_);
        if (sh > 24) return 17'sd0;
        mag = 15'(m_ >> sh);
        return s_ ? -$signed({2'b0, mag}) : $signed({2'b0, mag});
    endfunction

    // ---------------------------------------------------------------------
    // Per-lane pipeline state.
    // ---------------------------------------------------------------------
    // s1/s2 operand registers (x = in_x, b = in_x2)
    logic [W_IN-1:0]     x1_q, x2_q;
    logic [W_IN-1:0]     b1_q, b2_q;

    // forwarded FP32 result + "special already resolved" flag per stage
    logic [31:0]         res3_q, res4_q, res5_q, res6_q, res7_q;
    logic                sf3_q, sf4_q, sf5_q, sf6_q;

    // softmax path: u = max - x, w = u*kscale, BF16 output
    logic [22:0]         u3_q;                 // {drop, Q10.12}
    logic [13:0]         w4_q, w5_q;           // w (Q6.8)
    logic [WB-1:0]       y6_q, y7_q;           // BF16 result

    // norm path: aligned lane value A, centred value D
    logic signed [16:0]  A3_q, A4_q;
    logic signed [24:0]  D5_q, D6_q, D7_q;

    // s8 stage (norm multiply result + forwarded op results), consumed at s9.
    // The old single-cycle s8 (multiply + FP32 encode) is split here so the
    // 25x17 product and the 56-bit leading-one/round encode sit in separate
    // pipeline stages; this removes the cross-lane rm7 broadcast fanout from
    // the encode's critical path.
    logic signed [41:0]  P8_q;                 // D7 * rm7 product (norm)
    logic [31:0]         res8_q;               // forwarded non-norm result
    logic [WB-1:0]       y8_q;                 // forwarded softmax BF16
    logic [5:0]          t8_q;                 // forwarded rsqrt(var) exp term
    logic                vz8_q;                // forwarded variance == 0

    // ADD / MUL stage-1 intermediates
    logic [37:0]         add3_q;               // {rs, eh8, sticky, sum28}
    logic [58:0]         mul3_q;               // {rs, es10, p48}

    // EXP intermediates (s3..s6)
    logic [38:0]         exp3_q;               // {sign, xq38}
    logic [41:0]         exp4_q;               // {k11, f30, pad} (signed k)
    logic [57:0]         exp5_q;               // {ov, un, k9, T27, t20}
    logic [65:0]         exp6_q;               // {ov, un, k9, T27, u28}

    // RECIP intermediates (s3..s5)
    logic [53:0]         rec3_q;               // {sign, e8, R22, m24 low 23}
    logic [57:0]         rec4_q;               // {sign, e8, R22, E27}
    logic [36:0]         rec5_q;               // {sign, e8, R1_28}

    // RSQRT intermediates (s3..s6)
    logic [56:0]         rsq3_q;               // {qe9, R23, v25}
    logic [82:0]         rsq4_q;               // {qe9, R23, v25, t26}
    logic [60:0]         rsq5_q;               // {qe9, R23, H29}
    logic [36:0]         rsq6_q;               // {qe9, R1_28}

    // op code and valid pipelines
    logic [3:0]          op1_q, op2_q, op3_q, op4_q, op5_q, op6_q, op7_q, op8_q;
    logic                v1_q, v2_q, v3_q, v4_q, v5_q, v6_q, v7_q, v8_q;

    // exports to the top-level reduction trees
    assign x1_o = x1_q;
    assign A3_o = A3_q;
    assign w4_o = w4_q;

    // ---------------------------------------------------------------------
    // s3 comb: softmax subtract, norm align, simple results, primitive
    // stage-1 datapaths and special resolution.
    // ---------------------------------------------------------------------
    logic [22:0]        u_c;
    logic signed [16:0] A_c;
    logic [31:0]        res_c;
    logic               sf_c;
    logic [37:0]        add_c;
    logic [58:0]        mul_c;
    logic [38:0]        expp_c;
    logic [53:0]        rec_c;
    logic [56:0]        rsq_c;

    always_comb begin
        logic an, ai, asg, bn, bi, bsg;
        logic [7:0]  ae, be, eh;
        logic [23:0] am, bm, mh, ml;
        logic        sh_, sl, rs;
        logic [26:0] xh, xl;
        logic [27:0] sum;
        logic        sticky;
        logic [47:0] p48;
        logic [9:0]  es;
        logic [37:0] xq;
        logic [8:0]  i9;
        logic [21:0] R22;
        logic [26:0] bd;
        logic [29:0] bd2;
        logic [22:0] R23;
        logic [24:0] v25;
        logic signed [8:0] qe;
        logic signed [9:0] ep;
        int d, sh;

        // softmax: u = max - x (Q10.12); norm: align x to the vector max exponent
        u_c = usub_f(max2_i, x2_q);
        A_c = align_f(x2_q, emax2_i);

        // decode both operands
        {an, ai, asg, ae, am} = dec_f(x2_q);
        {bn, bi, bsg, be, bm} = dec_f(b2_q);

        // defaults: no result, no special, empty primitive payloads
        res_c = '0;
        sf_c  = 1'b0;
        add_c = '0;
        mul_c = '0;
        expp_c = '0;
        rec_c = '0;
        rsq_c = '0;

        // per-op special-value resolution and stage-1 datapath
        unique case (op2_q)
            OP_BYPASS:   res_c = (ae == 8'h00) ? {asg, 31'd0} : x2_q;
            OP_CVT_BF16: res_c = {cast_f(x2_q), 16'd0};
            OP_RELU: begin
                if (an)                  res_c = QNAN32;
                else if (ai)             res_c = asg ? 32'd0 : PINF32;
                else if (asg || am == '0) res_c = 32'd0;
                else                     res_c = x2_q;
            end
            OP_GELU: res_c = {act_f(x2_q, 1'b0), 16'd0};
            OP_SILU: res_c = {act_f(x2_q, 1'b1), 16'd0};
            OP_ADD: begin
                if (an || bn)             begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai && bi && (asg != bsg))
                                          begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai)              begin res_c = asg ? NINF32 : PINF32; sf_c = 1'b1; end
                else if (bi)              begin res_c = bsg ? NINF32 : PINF32; sf_c = 1'b1; end
                else if (am == '0 && bm == '0)
                                          begin res_c = {asg && bsg, 31'd0}; sf_c = 1'b1; end
                else if (am == '0)        begin res_c = (be == 8'h00) ? {bsg, 31'd0} : b2_q; sf_c = 1'b1; end
                else if (bm == '0)        begin res_c = x2_q; sf_c = 1'b1; end
                else begin
                    if ((ae > be) || (ae == be && am >= bm)) begin
                        eh = ae; mh = am; sh_ = asg; ml = bm; sl = bsg; d = int'(ae) - int'(be);
                    end else begin
                        eh = be; mh = bm; sh_ = bsg; ml = am; sl = asg; d = int'(be) - int'(ae);
                    end
                    xh = 27'(mh) << 3;
                    if (d > 26) begin
                        xl = 27'd0; sticky = 1'b1;
                    end else begin
                        xl = (27'(ml) << 3) >> d;
                        sticky = (((27'(ml) << 3) & ~(27'('1) << d)) != '0);
                    end
                    if (sh_ == sl) sum = 28'(xh) + 28'(xl);
                    else           sum = 28'(xh) - 28'(xl) - 28'(sticky);
                    rs = sh_;
                    if (sum == '0 && !sticky) begin
                        res_c = 32'd0; sf_c = 1'b1;   // exact cancel
                    end else
                        add_c = {rs, eh, sticky, sum};
                end
            end
            OP_MUL: begin
                rs = asg ^ bsg;
                if (an || bn)             begin res_c = QNAN32; sf_c = 1'b1; end
                else if ((ai && bm == '0 && !bi) || (bi && am == '0 && !ai))
                                          begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai || bi)        begin res_c = rs ? NINF32 : PINF32; sf_c = 1'b1; end
                else if (am == '0 || bm == '0)
                                          begin res_c = {rs, 31'd0}; sf_c = 1'b1; end
                else begin
                    p48 = am * bm;
                    es  = 10'(ae) + 10'(be);
                    mul_c = {rs, es, p48};
                end
            end
            OP_EXP: begin
                if (an)                   begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai)              begin res_c = asg ? 32'd0 : PINF32; sf_c = 1'b1; end
                else if (am == '0)        begin res_c = ONE32; sf_c = 1'b1; end
                else if (ae >= 8'd134)    begin res_c = asg ? 32'd0 : PINF32; sf_c = 1'b1; end
                else begin
                    sh = int'(ae) - 120;              // x as Q8.30
                    if (sh >= 0)      xq = 38'(am) << sh;
                    else if (sh < -29) xq = '0;
                    else              xq = 38'(am >> (-sh));
                    expp_c = {asg, xq};
                end
            end
            OP_RECIP: begin
                if (an)                   begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai)              begin res_c = {asg, 31'd0}; sf_c = 1'b1; end
                else if (am == '0)        begin res_c = asg ? NINF32 : PINF32; sf_c = 1'b1; end
                else begin
                    i9  = am[22:14];
                    bd  = recip_b_lut_f(i9) * am[13:0];
                    R22 = recip_a_lut_f(i9) - 22'(bd >> 14);
                    rec_c = {asg, ae, R22, am[22:0]};
                end
            end
            OP_RSQRT: begin
                if (an || (asg && am != '0) || (asg && ai))
                                          begin res_c = QNAN32; sf_c = 1'b1; end
                else if (ai)              begin res_c = 32'd0; sf_c = 1'b1; end
                else if (am == '0)        begin res_c = asg ? NINF32 : PINF32; sf_c = 1'b1; end
                else begin
                    ep  = 10'(signed'({2'b0, ae})) - 10'sd127;
                    qe  = 9'(ep >>> 1);
                    v25 = ep[0] ? {am, 1'b0} : {1'b0, am};
                    i9  = v25[24:16];
                    bd2 = 30'(rsqb_lut_f(i9)) * v25[15:0];
                    R23 = rsqa_lut_f(i9) - 23'(bd2 >> 16);
                    rsq_c = {qe, R23, v25};
                end
            end
            default: ;   // SOFTMAX / norms use their own datapaths
        endcase
    end

    // ---------------------------------------------------------------------
    // s4 comb: softmax w = u*kscale; ADD/MUL finish; EXP big multiply;
    // RECIP x*r; RSQRT r^2.  (norm partial trees are in the top.)
    // ---------------------------------------------------------------------
    logic [13:0]        w_c;
    logic [31:0]        res4_c;
    logic [41:0]        exp4_c;
    logic [57:0]        rec4_c;
    logic [82:0]        rsq4_c;

    always_comb begin
        logic [38:0]        pk;
        logic               rs, sticky;
        logic [7:0]         eh;
        logic [27:0]        sum;
        logic [9:0]         es;
        logic [47:0]        p48;
        logic               xsgn;
        logic [37:0]        xq;
        logic [73:0]        zm;
        logic signed [40:0] zs;
        logic signed [10:0] k11;
        logic [29:0]        f30;
        logic [45:0]        p1;
        logic [45:0]        ee;
        logic [26:0]        e27;
        logic [45:0]        t46;
        logic [25:0]        t26;

        // softmax: w = u * kscale (Q6.8), saturated for dropped/overflowing lanes
        pk = (39'(u3_q[21:0]) * 39'(in_kscale)) >> 20;
        w_c = (u3_q[22] || pk > 39'd16383) ? WSAT : pk[13:0];

        // ADD finish
        {rs, eh, sticky, sum} = add3_q;
        res4_c = enc_fp32_f(rs, 56'(sum), int'(eh) - 153, sticky);
        // MUL finish (overrides when op is MUL)
        {rs, es, p48} = mul3_q;
        if (op3_q == OP_MUL)
            res4_c = enc_fp32_f(rs, 56'(p48), int'(es) - 300, 1'b0);

        // EXP: z = x * log2e (Q9.30), k = floor, f = frac
        {xsgn, xq} = exp3_q;
        zm  = xq * LOG2E_Q34;
        zs  = xsgn ? -$signed({1'b0, zm[73:34]}) : $signed({1'b0, zm[73:34]});
        k11 = zs >>> 30;
        f30 = zs[29:0];
        exp4_c = {k11, f30, 1'b0};

        // RECIP: e_nr = 2 - m*r
        p1  = rec3_q[44:23] * {1'b1, rec3_q[22:0]};
        ee  = 46'((47'd1 << 45) - 47'(p1));
        e27 = 27'(ee >> 19);
        rec4_c = {rec3_q[53], rec3_q[52:45], rec3_q[44:23], e27};

        // RSQRT: t = r^2
        t46 = rsq3_q[47:25] * rsq3_q[47:25];
        t26 = 26'(t46 >> 20);
        rsq4_c = {rsq3_q, t26};
    end

    // ---------------------------------------------------------------------
    // s5 comb: norm per-lane D (uses broadcast sum S_i); EXP table + low
    // multiply; RECIP NR multiply; RSQRT v*t.  (norm tree finish is in top.)
    // ---------------------------------------------------------------------
    logic signed [24:0] D_c;
    logic [57:0]        exp5_c;
    logic [36:0]        rec5_c;
    logic [60:0]        rsq5_c;

    always_comb begin
        logic signed [10:0] k11;
        logic [29:0]        f30;
        logic               ov, un;
        logic [26:0]        T27;
        logic [47:0]        tp;
        logic [19:0]        t20;
        logic [48:0]        p2;
        logic [27:0]        R1;
        logic [22:0]        R23;
        logic [24:0]        v25;
        logic [25:0]        t26;
        logic [50:0]        u51;
        logic [49:0]        H;
        logic [28:0]        H29;

        // norm: D = 128*A - S (LayerNorm centring) or 128*A (RMSNorm)
        D_c = (op4_q == OP_LAYERNORM)
            ? (25'(A4_q) <<< 7) - 25'(S_i)
            : (25'(A4_q) <<< 7);

        // EXP: T = 2^f1 table, t = f2*ln2
        {k11, f30} = exp4_q[41:1];
        ov  = (k11 >= 11'sd128);
        un  = (k11 <= -11'sd127);
        T27 = exp2hi_lut_f(f30[29:22]);
        tp  = f30[21:0] * LN2C_Q26;
        t20 = 20'(tp >> 29);
        exp5_c = {ov, un, k11[8:0], T27, t20};

        // RECIP: r1 = r * e
        p2 = rec4_q[48:27] * rec4_q[26:0];
        R1 = 28'(p2 >> 20);
        rec5_c = {rec4_q[57], rec4_q[56:49], R1};

        // RSQRT: u = v*t, H = 3 - u
        {R23, v25, t26} = {rsq4_q[73:51], rsq4_q[50:26], rsq4_q[25:0]};
        u51 = v25 * t26;
        H   = 50'((51'd3 << 47) - 51'(u51));
        H29 = 29'(H >> 20);
        rsq5_c = {rsq4_q[82:74], R23, H29};
    end

    // ---------------------------------------------------------------------
    // s6 comb: softmax BF16 encode (uses broadcast lq_i/sum_nz_i);
    // EXP polynomial; RECIP finish; RSQRT NR multiply.  (norm V is in top.)
    // ---------------------------------------------------------------------
    logic [WB-1:0] y_c;
    logic [65:0]   exp6_c;
    logic [31:0]   res6_c;
    logic [36:0]   rsq6_c;

    always_comb begin
        logic [14:0] wp;
        logic [7:0]  fp;
        logic [6:0]  ip;
        logic ov, un;
        logic [8:0]  k9;
        logic [26:0] T27;
        logic [19:0] t20;
        logic [39:0] tsq;
        logic [27:0] u28;
        logic        sgn;
        logic [7:0]  e8;
        logic [27:0] R1;
        logic [51:0] pq;

        // softmax: y = 2^-(w + lq) as BF16 via the mantissa LUT; 0 if sum == 0 or lane dropped
        y_c = '0;
        if (sum_nz_i) begin
            if (w5_q != WSAT) begin
                wp = 15'(w5_q) + 15'(lq_i);
                ip = wp[14:8];
                fp = wp[7:0];
                if (fp == 8'd0)
                    y_c = {1'b0, 8'(9'd127 - 9'(ip)), 7'd0};
                else
                    y_c = {1'b0, 8'(9'd126 - 9'(ip)), mant_lut_f(fp)};
            end
        end

        // EXP: u = 1 + t + t^2/2 (Q0.27)
        {ov, un, k9, T27, t20} = exp5_q;
        tsq = t20 * t20;
        u28 = 28'((28'd1 << 27) + 28'(t20) + 28'(tsq >> 28));
        exp6_c = {ov, un, k9, T27, u28};

        // RECIP finish
        {sgn, e8, R1} = rec5_q;
        res6_c = enc_fp32_f(sgn, 56'(R1), 101 - int'(e8), 1'b0);

        // RSQRT: r1 = r*(3 - v*r^2)/2
        pq  = rsq5_q[51:29] * rsq5_q[28:0];
        R1  = 28'(pq >> 24);
        rsq6_c = {rsq5_q[60:52], R1};
    end

    // ---------------------------------------------------------------------
    // s7 comb: EXP finish; RSQRT finish.  (norm rsqrt LUT is in top.)
    // ---------------------------------------------------------------------
    logic [31:0] res7_c;
    always_comb begin
        logic ov, un;
        logic [8:0]  k9;
        logic [26:0] T27;
        logic [27:0] u28;
        logic [54:0] M;
        logic signed [8:0] qe;
        logic [27:0] R1;
        res7_c = res6_q;
        if (op6_q == OP_EXP && !sf6_q) begin
            {ov, un, k9, T27, u28} = exp6_q;
            M = T27 * u28;
            if (ov)      res7_c = PINF32;
            else if (un) res7_c = 32'd0;
            else res7_c = enc_fp32_f(1'b0, 56'(M), int'(signed'(k9)) - 53, 1'b0);
        end
        if (op6_q == OP_RSQRT && !sf6_q) begin
            {qe, R1} = rsq6_q;
            res7_c = enc_fp32_f(1'b0, 56'(R1), -26 - int'(qe), 1'b0);
        end
    end

    // ---------------------------------------------------------------------
    // s8 comb: norm per-lane multiply only (uses broadcast rm7_i).  The
    // product is registered into P8_q; the abs + FP32 encode happen at s9.
    // t7_i/vz7_i are captured alongside (into t8_q/vz8_q) for the s9 encode.
    // ---------------------------------------------------------------------
    logic signed [41:0] P8_c;
    always_comb begin
        P8_c = D7_q * $signed({1'b0, rm7_i});
    end

    // ---------------------------------------------------------------------
    // s9 comb: norm abs + FP32 encode; output mux (softmax / non-norm pass).
    // ---------------------------------------------------------------------
    logic [W_IN-1:0] out_c;
    always_comb begin
        logic        ns;
        logic [40:0] pa;
        unique case (op8_q)
            OP_SOFTMAX: out_c = {y8_q, 16'd0};
            OP_RMSNORM, OP_LAYERNORM: begin
                if (vz8_q) out_c = 32'd0;
                else begin
                    ns = P8_q[41];
                    pa = ns ? 41'(-P8_q) : 41'(P8_q);
                    out_c = enc_fp32_f(ns, 56'(pa), -16 - int'(t8_q), 1'b0);
                end
            end
            default: out_c = res8_q;
        endcase
    end

    // ---------------------------------------------------------------------
    // Sequential: per-lane pipeline registers, gated by their valid.
    // ---------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x1_q <= '0; x2_q <= '0; b1_q <= '0; b2_q <= '0;
            res3_q <= '0; res4_q <= '0; res5_q <= '0; res6_q <= '0; res7_q <= '0;
            sf3_q <= '0; sf4_q <= '0; sf5_q <= '0; sf6_q <= '0;
            u3_q <= '0; w4_q <= '0; w5_q <= '0;
            A3_q <= '0; A4_q <= '0;
            D5_q <= '0; D6_q <= '0; D7_q <= '0;
            add3_q <= '0; mul3_q <= '0;
            exp3_q <= '0; exp4_q <= '0; exp5_q <= '0; exp6_q <= '0;
            rec3_q <= '0; rec4_q <= '0; rec5_q <= '0;
            rsq3_q <= '0; rsq4_q <= '0; rsq5_q <= '0; rsq6_q <= '0;
            y6_q <= '0; y7_q <= '0;
            P8_q <= '0; res8_q <= '0; y8_q <= '0; t8_q <= '0; vz8_q <= '0;
            {op1_q, op2_q, op3_q, op4_q, op5_q, op6_q, op7_q, op8_q} <= '0;
            {v1_q, v2_q, v3_q, v4_q, v5_q, v6_q, v7_q, v8_q} <= '0;
            out_o <= '0;
        end else begin
            // valid shift chain
            v1_q <= in_valid;
            v2_q <= v1_q;   v3_q <= v2_q;   v4_q <= v3_q;
            v5_q <= v4_q;   v6_q <= v5_q;   v7_q <= v6_q;   v8_q <= v7_q;
            // s1: capture operands and op
            if (in_valid) begin
                x1_q  <= in_x;
                b1_q  <= in_x2;
                op1_q <= in_op;
            end
            // s2: operand delay (waits for the top's max / emax broadcast)
            if (v1_q) begin
                x2_q  <= x1_q;
                b2_q  <= b1_q;
                op2_q <= op1_q;
            end
            // s3: register all stage-1 datapath results
            if (v2_q) begin
                u3_q   <= u_c;
                A3_q   <= A_c;
                res3_q <= res_c;
                sf3_q  <= sf_c;
                add3_q <= add_c;
                mul3_q <= mul_c;
                exp3_q <= expp_c;
                rec3_q <= rec_c;
                rsq3_q <= rsq_c;
                op3_q  <= op2_q;
            end
            // s4: ADD/MUL finish, softmax w, primitive stage 2
            if (v3_q) begin
                w4_q   <= w_c;
                A4_q   <= A3_q;
                res4_q <= ((op3_q == OP_ADD || op3_q == OP_MUL) && !sf3_q)
                        ? res4_c : res3_q;
                sf4_q  <= sf3_q;
                exp4_q <= exp4_c;
                rec4_q <= rec4_c;
                rsq4_q <= rsq4_c;
                op4_q  <= op3_q;
            end
            // s5: norm D, primitive stage 3
            if (v4_q) begin
                w5_q   <= w4_q;
                D5_q   <= D_c;
                res5_q <= res4_q;
                sf5_q  <= sf4_q;
                exp5_q <= exp5_c;
                rec5_q <= rec5_c;
                rsq5_q <= rsq5_c;
                op5_q  <= op4_q;
            end
            // s6: RECIP finish, softmax BF16, primitive stage 4
            if (v5_q) begin
                D6_q   <= D5_q;
                res6_q <= (op5_q == OP_RECIP && !sf5_q) ? res6_c : res5_q;
                sf6_q  <= sf5_q;
                exp6_q <= exp6_c;
                rsq6_q <= rsq6_c;
                y6_q   <= y_c;
                op6_q  <= op5_q;
            end
            // s7: EXP / RSQRT finish
            if (v6_q) begin
                D7_q   <= D6_q;
                res7_q <= res7_c;
                y7_q   <= y6_q;
                op7_q  <= op6_q;
            end
            // P8_q and out_o are free-running (no valid enable) so retiming can
            // rebalance the s8/s9 boundary through the multiply<->encode cloud
            // without an enable-domain barrier.  Correctness is unaffected: the
            // top only samples out_vec when out_valid (v9), and at that cycle
            // D7_q/rm7_i (hence P8_q) and op8_q carry the right vector; bubble
            // cycles load values that are never observed.
            P8_q <= P8_c;
            // s8: forwarded results + broadcast norm exponent / zero flags
            if (v7_q) begin
                vz8_q  <= vz7_i;
                t8_q   <= t7_i;
                res8_q <= res7_q;
                y8_q   <= y7_q;
                op8_q  <= op7_q;
            end
            // s9: final result register
            out_o <= out_c;
        end
    end
endmodule
