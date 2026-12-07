// tb_vpu128.sv — VPU DUT vs independent double-precision references.
//
// v2: FP32-in / FP32-out.  The five FP32 primitives are checked in ULPs
// against FP64 references (ADD/MUL <= 1 ulp — they are exact-then-RNE;
// RECIP/RSQRT <= 2 ulp; EXP <= 4 ulp), with the worst measured ULP error
// reported per op.  The fused macro-ops keep their absolute tolerances
// (softmax 0.02, GELU/SiLU 0.03, norms alignment-quantization bound).
// Specials (NaN / +-Inf / +-0 / subnormal FTZ / overflow / underflow) are
// checked by expected-kind per lane.  A mixed phase switches the op every
// vector back-to-back; softmax kscale runs at scale 1, 1/sqrt(64), 1/sqrt(16).

`timescale 1ns/1ps

module tb_vpu128;
    // DUT geometry, math constants, and Q1.16 kscale values for scale 1, 1/sqrt(64), 1/sqrt(16)
    localparam int  N       = 128;
    localparam int  W       = 32;
    localparam real LN2     = 0.693147180559945;
    localparam int  K_ONE   = 94548;
    localparam int  K_D64   = 11819;
    localparam int  K_D16   = 23637;
    localparam real MINNRM  = 1.1754943508222875e-38;  // 2^-126
    localparam real MAXNRM  = 3.4028234663852886e+38;

    // op encodings (must match vpu_lane)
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

    // 1 ns clock and DUT I/O
    logic clk = 1'b0, rst_n;
    always #0.5 clk = ~clk;

    logic               in_valid;
    logic [3:0]         in_op;
    logic [N*W-1:0]     in_vec, in_vec2;
    logic [16:0]        in_kscale;
    logic               out_valid;
    logic [N*W-1:0]     out_vec;

    // device under test
    vpu128 #(.N(N), .W_IN(W)) dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_op(in_op),
        .in_vec(in_vec), .in_vec2(in_vec2), .in_kscale(in_kscale),
        .out_valid(out_valid), .out_vec(out_vec)
    );

    // expected result for one vector (per-lane value / kind / tolerance), queued in issue order
    typedef struct {
        real y  [N];
        byte kind [N];      // 0 numeric, 1 NaN, 2 +Inf, 3 -Inf
        real ta [N];        // per-lane absolute tolerance
        real tr;            // relative tolerance
        int  op;
        bit  chk_sum;
    } exp_t;
    exp_t exp_q[$];

    // statistics: vectors, lane checks, softmax max error, worst ULP error per op
    int  n_out    = 0;
    int  n_checks = 0;
    real sm_err   = 0.0;
    real ulp_max [13];
    int  n_op [13];

    // ------------------------------------------------------------------
    // FP32 helpers (reference side).
    // ------------------------------------------------------------------
    // FP32 classification and FP32 -> real (subnormals read as 0)
    function automatic bit is_nan_f(input logic [W-1:0] b);
        return (b[30:23] == 8'hFF) && (b[22:0] != '0);
    endfunction
    function automatic bit is_pinf_f(input logic [W-1:0] b);
        return (b == 32'h7F800000);
    endfunction
    function automatic bit is_ninf_f(input logic [W-1:0] b);
        return (b == 32'hFF800000);
    endfunction
    function automatic bit is_fin_f(input logic [W-1:0] b);
        return (b[30:23] != 8'hFF);
    endfunction
    function automatic real f2r_f(input logic [W-1:0] b);
        if (b[30:23] == 8'd0 || b[30:23] == 8'hFF) return 0.0;
        return (b[31] ? -1.0 : 1.0) * (1.0 + real'(b[22:0]) / 8388608.0)
               * 2.0 ** (int'(b[30:23]) - 127);
    endfunction

    // one FP32 ulp of |y| (normal range), with floor-boundary slack
    function automatic real ulp_f(input real y);
        real ay;
        int  e;
        ay = (y < 0.0) ? -y : y;
        if (ay < MINNRM) return MINNRM * (2.0 ** -23);
        e = $rtoi($floor($ln(ay) / LN2 + 1.0e-9));
        return (2.0 ** e) * (2.0 ** -23);
    endfunction

    // Abramowitz-Stegun erf approximation and the GELU / SiLU references
    function automatic real erf_f(input real z);
        real t, az, y;
        az = (z < 0.0) ? -z : z;
        t  = 1.0 / (1.0 + 0.3275911 * az);
        y  = 1.0 - ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t
                     - 0.284496736)*t + 0.254829592)*t * $exp(-az*az);
        return (z < 0.0) ? -y : y;
    endfunction
    function automatic real gelu_f(input real x);
        return 0.5 * x * (1.0 + erf_f(x / $sqrt(2.0)));
    endfunction
    function automatic real silu_f(input real x);
        return x / (1.0 + $exp(-x));
    endfunction

    // ------------------------------------------------------------------
    // Reference models.
    // ------------------------------------------------------------------
    // numeric result with FTZ / overflow folding into kinds
    function automatic void set_num(ref exp_t r, input int i, input real y,
                                    input real ulps);
        if (y > MAXNRM)            r.kind[i] = 2;
        else if (y < -MAXNRM)      r.kind[i] = 3;
        else if (y != 0.0 && y < MINNRM && y > -MINNRM) begin
            r.y[i] = 0.0; r.ta[i] = MINNRM;             // FTZ
        end else begin
            r.y[i] = y;  r.ta[i] = ulps * ulp_f(y);
        end
    endfunction

    // golden model: expected lanes for one vector of the given op
    function automatic exp_t ref_f(input logic [3:0] op,
                                   input logic [N*W-1:0] va,
                                   input logic [N*W-1:0] vb,
                                   input int kscale);
        exp_t r;
        logic [W-1:0] a, b;
        real x, xb, y, alpha;
        r.op      = int'(op);
        r.tr      = 0.0;
        r.chk_sum = 1'b0;
        for (int i = 0; i < N; i++) begin
            r.kind[i] = 0; r.y[i] = 0.0; r.ta[i] = 1.0e-40;
        end
        case (op)
            OP_BYPASS, OP_RELU: begin
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    if (is_nan_f(a))            r.kind[i] = 1;
                    else if (is_pinf_f(a))      r.kind[i] = 2;
                    else if (is_ninf_f(a))
                        if (op == OP_RELU)      r.y[i] = 0.0;
                        else                    r.kind[i] = 3;
                    else begin
                        x = f2r_f(a);
                        r.y[i] = (op == OP_RELU && x < 0.0) ? 0.0 : x;
                        r.ta[i] = 1.0e-40;      // exact
                    end
                end
            end
            OP_CVT_BF16: begin
                r.tr = 0.004;                   // one BF16 rounding
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    if (is_nan_f(a))       r.kind[i] = 1;
                    else if (is_pinf_f(a)) r.kind[i] = 2;
                    else if (is_ninf_f(a)) r.kind[i] = 3;
                    else begin
                        r.y[i] = f2r_f(a);
                        r.ta[i] = 1.2e-38;
                    end
                end
            end
            OP_GELU, OP_SILU: begin
                r.tr = 0.02;
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    r.ta[i] = 0.03;
                    if (is_nan_f(a))       r.kind[i] = 1;
                    else if (is_pinf_f(a)) r.kind[i] = 2;
                    else if (is_ninf_f(a)) r.y[i] = 0.0;
                    else begin
                        x = f2r_f(a);
                        r.y[i] = (op == OP_GELU) ? gelu_f(x) : silu_f(x);
                    end
                end
            end
            OP_EXP: begin
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    if (is_nan_f(a))       r.kind[i] = 1;
                    else if (is_pinf_f(a)) r.kind[i] = 2;
                    else if (is_ninf_f(a)) begin r.y[i] = 0.0; r.ta[i] = 1e-40; end
                    else begin
                        x = f2r_f(a);
                        set_num(r, i, $exp(x), 4.0);
                    end
                end
            end
            OP_RECIP: begin
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    if (is_nan_f(a))       r.kind[i] = 1;
                    else if (is_pinf_f(a)) begin r.y[i] = 0.0; r.ta[i] = 1e-40; end
                    else if (is_ninf_f(a)) begin r.y[i] = 0.0; r.ta[i] = 1e-40; end
                    else begin
                        x = f2r_f(a);
                        if (x == 0.0) r.kind[i] = a[31] ? 3 : 2;   // 1/(+-0)
                        else set_num(r, i, 1.0 / x, 2.0);
                    end
                end
            end
            OP_RSQRT: begin
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    if (is_nan_f(a))       r.kind[i] = 1;
                    else if (is_pinf_f(a)) begin r.y[i] = 0.0; r.ta[i] = 1e-40; end
                    else if (is_ninf_f(a)) r.kind[i] = 1;          // sqrt(<0)
                    else begin
                        x = f2r_f(a);
                        if (x == 0.0)      r.kind[i] = a[31] ? 3 : 2;
                        else if (x < 0.0)  r.kind[i] = 1;
                        else set_num(r, i, 1.0 / $sqrt(x), 2.0);
                    end
                end
            end
            OP_SOFTMAX: begin
                real v [N]; bit drop [N]; bit pinf [N];
                real m, s, e; int npinf; bit any;
                r.chk_sum = 1'b1;
                alpha = real'(kscale) * LN2 / 65536.0;
                npinf = 0; any = 1'b0; m = 0.0;
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W];
                    r.ta[i] = 0.02;
                    pinf[i] = is_pinf_f(a);
                    drop[i] = is_nan_f(a) || is_ninf_f(a);
                    v[i]    = f2r_f(a) * alpha;
                    if (pinf[i]) npinf++;
                end
                if (npinf > 0) begin
                    for (int i = 0; i < N; i++)
                        r.y[i] = pinf[i] ? 1.0 / npinf : 0.0;
                end else begin
                    for (int i = 0; i < N; i++)
                        if (!drop[i] && (!any || v[i] > m)) begin
                            m = v[i]; any = 1'b1;
                        end
                    if (any) begin
                        s = 0.0;
                        for (int i = 0; i < N; i++) begin
                            e = drop[i] ? 0.0 : $exp(v[i] - m);
                            r.y[i] = e; s += e;
                        end
                        for (int i = 0; i < N; i++) r.y[i] = r.y[i] / s;
                    end
                end
            end
            OP_RMSNORM, OP_LAYERNORM: begin
                real v [N]; real mu, m2, sg, umax, qb;
                r.tr = 0.02;
                mu = 0.0; m2 = 0.0; umax = 0.0;
                for (int i = 0; i < N; i++) begin
                    a    = va[i*W +: W];
                    v[i] = is_fin_f(a) ? f2r_f(a) : 0.0;
                    mu  += v[i];
                    if (v[i] > umax)  umax = v[i];
                    if (-v[i] > umax) umax = -v[i];
                end
                mu = mu / N;
                for (int i = 0; i < N; i++)
                    m2 += (op == OP_LAYERNORM) ? (v[i]-mu)*(v[i]-mu) : v[i]*v[i];
                m2 = m2 / N;
                sg = $sqrt(m2);
                if (sg > 0.0) begin
                    qb = (2.0**-12) * umax / sg;
                    for (int i = 0; i < N; i++) begin
                        r.y[i]  = ((op == OP_LAYERNORM) ? v[i]-mu : v[i]) / sg;
                        r.ta[i] = 0.03 + qb * (1.0 + ((r.y[i] < 0.0) ? -r.y[i] : r.y[i]));
                    end
                end
            end
            OP_ADD: begin
                for (int i = 0; i < N; i++) begin
                    a = va[i*W +: W]; b = vb[i*W +: W];
                    if (is_nan_f(a) || is_nan_f(b)) r.kind[i] = 1;
                    else if (!is_fin_f(a) && !is_fin_f(b))
                        r.kind[i] = (a[31] != b[31]) ? 1 : (a[31] ? 3 : 2);
                    else if (!is_fin_f(a)) r.kind[i] = a[31] ? 3 : 2;
                    else if (!is_fin_f(b)) r.kind[i] = b[31] ? 3 : 2;
                    else set_num(r, i, f2r_f(a) + f2r_f(b), 1.0);
                end
            end
            OP_MUL: begin
                for (int i = 0; i < N; i++) begin
                    bit az, bz;
                    a  = va[i*W +: W]; b = vb[i*W +: W];
                    az = is_fin_f(a) && (f2r_f(a) == 0.0);
                    bz = is_fin_f(b) && (f2r_f(b) == 0.0);
                    if (is_nan_f(a) || is_nan_f(b))              r.kind[i] = 1;
                    else if ((!is_fin_f(a) && bz) || (!is_fin_f(b) && az))
                        r.kind[i] = 1;
                    else if (!is_fin_f(a) || !is_fin_f(b))
                        r.kind[i] = (a[31] ^ b[31]) ? 3 : 2;
                    else set_num(r, i, f2r_f(a) * f2r_f(b), 1.0);
                end
            end
            default: ;
        endcase
        return r;
    endfunction

    // ------------------------------------------------------------------
    // Stimulus helpers.
    // ------------------------------------------------------------------
    // queue the expected result, then drive one vector at the next negedge
    task automatic send_vec(input logic [3:0] op,
                            input logic [N*W-1:0] va,
                            input logic [N*W-1:0] vb);
        exp_q.push_back(ref_f(op, va, vb, int'(in_kscale)));
        @(negedge clk);
        in_valid = 1'b1;
        in_op    = op;
        in_vec   = va;
        in_vec2  = vb;
    endtask

    // deassert in_valid for n cycles
    task automatic idle(input int n);
        @(negedge clk);
        in_valid = 1'b0;
        repeat (n - 1) @(negedge clk);
    endtask

    // random FP32 with biased exponent in [emin, emax]
    function automatic logic [W-1:0] rand_fp32_f(input int emin, input int emax);
        return {1'($urandom()), 8'($urandom_range(emax, emin)), 23'($urandom())};
    endfunction

    // random vector in an op-appropriate range, sprinkled with zeros / subnormals / Inf / NaN
    function automatic logic [N*W-1:0] rand_vec_f(input logic [3:0] op);
        logic [N*W-1:0] v;
        logic [W-1:0]   b;
        int regime;
        regime = $urandom_range(0, 9);
        for (int i = 0; i < N; i++) begin
            case (op)
                OP_GELU, OP_SILU:         b = rand_fp32_f(115, 131);
                OP_EXP:                   b = rand_fp32_f(100, 132);
                OP_RECIP:                 b = rand_fp32_f(2, 253);
                OP_RSQRT: begin
                    b = rand_fp32_f(1, 254);
                    b[31] = 1'b0;                       // mostly positive
                    if ($urandom_range(0, 15) == 0) b[31] = 1'b1;
                end
                OP_RMSNORM, OP_LAYERNORM: b = (regime < 5) ? rand_fp32_f(124, 130)
                                                           : rand_fp32_f(126, 128);
                OP_ADD, OP_MUL:           b = rand_fp32_f(100, 150);
                OP_SOFTMAX: begin
                    case (regime)
                        0,1,2,3: b = rand_fp32_f(120, 133);
                        4,5,6:   b = rand_fp32_f(125, 129);
                        7:       b = rand_fp32_f(96, 158);
                        default: b = {1'($urandom()), 8'd127, 23'($urandom())};
                    endcase
                end
                default:                  b = rand_fp32_f(90, 160);
            endcase
            if ($urandom_range(0, 63) == 0) b = {1'($urandom()), 31'd0};
            if ($urandom_range(0, 63) == 0) b = {1'($urandom()), 8'd0, 23'($urandom())};
            if (op != OP_RMSNORM && op != OP_LAYERNORM || $urandom_range(0, 7) == 0)
                if ($urandom_range(0, 63) == 0)
                    b = {1'($urandom()), 8'hFF, 23'($urandom_range(0, 3) == 0 ?
                                                    23'($urandom_range(1, 100)) : 23'd0)};
            v[i*W +: W] = b;
        end
        return v;
    endfunction

    // norm vectors: retry until the alignment-quantization tolerance is tight enough to be meaningful
    function automatic logic [N*W-1:0] rand_norm_vec_f(input logic [3:0] op);
        logic [N*W-1:0] v;
        exp_t probe;
        for (int tries = 0; tries < 20; tries++) begin
            v = rand_vec_f(op);
            probe = ref_f(op, v, '0, K_ONE);
            if (probe.ta[0] < 0.5) return v;
        end
        return v;
    endfunction

    // send `count` random vectors of one op, with occasional bubbles
    task automatic run_randoms(input logic [3:0] op, input int count);
        logic [N*W-1:0] va, vb;
        for (int k = 0; k < count; k++) begin
            va = (op == OP_RMSNORM || op == OP_LAYERNORM) ? rand_norm_vec_f(op)
                                                          : rand_vec_f(op);
            vb = rand_vec_f(op);
            send_vec(op, va, vb);
            if ($urandom_range(0, 4) == 0) idle($urandom_range(1, 3));
        end
    endtask

    // ------------------------------------------------------------------
    // Checker.
    // ------------------------------------------------------------------
    always @(posedge clk) begin
        exp_t           xp;
        logic [W-1:0]   b;
        real            got, err, s, es, tol;
        if (rst_n && out_valid) begin
            if (exp_q.size() == 0) begin
                $display("*** FAIL *** unexpected out_valid (nothing queued)");
                $finish;
            end
            xp = exp_q.pop_front();
            n_out++;
            n_op[xp.op]++;
            s = 0.0; es = 0.0;
            // per-lane compare: expected kind (NaN / +-Inf) or numeric within tolerance
            for (int i = 0; i < N; i++) begin
                b = out_vec[i*W +: W];
                case (xp.kind[i])
                    1: begin
                        if (!(b[30:23] == 8'hFF && b[22:0] != '0)) begin
                            $display("*** FAIL *** vec %0d (op %0d) lane %0d: expected NaN, got %h",
                                     n_out, xp.op, i, b);
                            $finish;
                        end
                    end
                    2, 3: begin
                        if (b != (xp.kind[i] == 2 ? 32'h7F800000 : 32'hFF800000)) begin
                            $display("*** FAIL *** vec %0d (op %0d) lane %0d: expected %sInf, got %h",
                                     n_out, xp.op, i, (xp.kind[i] == 2) ? "+" : "-", b);
                            $finish;
                        end
                    end
                    default: begin
                        if (b[30:23] == 8'hFF) begin
                            $display("*** FAIL *** vec %0d (op %0d) lane %0d: unexpected Inf/NaN (%h), expected %g",
                                     n_out, xp.op, i, b, xp.y[i]);
                            $finish;
                        end
                        if (xp.op == int'(OP_SOFTMAX) && b[31]) begin
                            $display("*** FAIL *** vec %0d (softmax) lane %0d: negative output (%h)",
                                     n_out, i, b);
                            $finish;
                        end
                        got = f2r_f(b);
                        err = got - xp.y[i];
                        if (err < 0.0) err = -err;
                        tol = xp.ta[i] + xp.tr * ((xp.y[i] < 0.0) ? -xp.y[i] : xp.y[i]);
                        if (xp.op == int'(OP_SOFTMAX) && err > sm_err) sm_err = err;
                        if (xp.op inside {int'(OP_EXP), int'(OP_RECIP), int'(OP_RSQRT),
                                          int'(OP_ADD), int'(OP_MUL)}
                            && xp.y[i] != 0.0) begin
                            if (err / ulp_f(xp.y[i]) > ulp_max[xp.op])
                                ulp_max[xp.op] = err / ulp_f(xp.y[i]);
                        end
                        if (err > tol) begin
                            $display("*** FAIL *** vec %0d (op %0d) lane %0d: got %.9g expected %.9g (err %g > tol %g)",
                                     n_out, xp.op, i, got, xp.y[i], err, tol);
                            $finish;
                        end
                        n_checks++;
                        s  += got;
                        es += xp.y[i];
                    end
                endcase
            end
            // softmax outputs must sum to ~1
            if (xp.chk_sum && es > 0.5 && (s < 0.95 || s > 1.05)) begin
                $display("*** FAIL *** vec %0d (softmax): output sum %g (expected ~1)", n_out, s);
                $finish;
            end
        end
    end

    // ------------------------------------------------------------------
    // Main sequence.
    // ------------------------------------------------------------------
    initial begin
        logic [N*W-1:0] v, v2;

        // reset and idle defaults
        rst_n     = 1'b0;
        in_valid  = 1'b0;
        in_op     = OP_BYPASS;
        in_vec    = '0;
        in_vec2   = '0;
        in_kscale = 17'(K_ONE);
        repeat (4) @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(negedge clk);

        // ---- directed: softmax classics ----
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'h3F800000;
        send_vec(OP_SOFTMAX, v, '0);
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'hC1A00000;
        v[5*W +: W] = 32'h41A00000;
        send_vec(OP_SOFTMAX, v, '0);
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'h40000000;
        v[3*W +: W] = 32'hFF800000; v[77*W +: W] = 32'hFF800000;
        send_vec(OP_SOFTMAX, v, '0);
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'h3F800000;
        v[10*W +: W] = 32'h7F800000; v[100*W +: W] = 32'h7F800000;
        send_vec(OP_SOFTMAX, v, '0);
        idle(2);

        // ---- directed: primitives ----
        for (int i = 0; i < N; i++)
            v[i*W +: W] = (i % 8 == 0) ? 32'h00000000      // exp(0)=1
                        : (i % 8 == 1) ? 32'h3F800000      // exp(1)=e
                        : (i % 8 == 2) ? 32'h3F317218      // exp(ln2)~2
                        : (i % 8 == 3) ? 32'hC2C80000      // exp(-100)=0
                        : (i % 8 == 4) ? 32'h42C80000      // exp(100)=Inf
                        : (i % 8 == 5) ? 32'h7FC00000      // NaN
                        : (i % 8 == 6) ? 32'h7F800000      // +Inf
                                       : 32'hFF800000;     // -Inf
        send_vec(OP_EXP, v, '0);
        for (int i = 0; i < N; i++)
            v[i*W +: W] = (i % 8 == 0) ? 32'h3F800000      // 1/1=1
                        : (i % 8 == 1) ? 32'h40000000      // 1/2=0.5
                        : (i % 8 == 2) ? 32'h40400000      // 1/3
                        : (i % 8 == 3) ? 32'h00000000      // 1/+0=+Inf
                        : (i % 8 == 4) ? 32'h80000000      // 1/-0=-Inf
                        : (i % 8 == 5) ? 32'h7F800000      // 1/Inf=+0
                        : (i % 8 == 6) ? 32'h7F3FFFFF      // huge -> tiny
                                       : 32'hC0A00000;     // 1/-5
        send_vec(OP_RECIP, v, '0);
        for (int i = 0; i < N; i++)
            v[i*W +: W] = (i % 8 == 0) ? 32'h3F800000      // rsqrt(1)=1
                        : (i % 8 == 1) ? 32'h40800000      // rsqrt(4)=0.5
                        : (i % 8 == 2) ? 32'h40000000      // rsqrt(2)
                        : (i % 8 == 3) ? 32'h00000000      // rsqrt(+0)=+Inf
                        : (i % 8 == 4) ? 32'h80000000      // rsqrt(-0)=-Inf
                        : (i % 8 == 5) ? 32'hBF800000      // rsqrt(-1)=NaN
                        : (i % 8 == 6) ? 32'h7F800000      // rsqrt(Inf)=+0
                                       : 32'h41100000;     // rsqrt(9)=1/3
        send_vec(OP_RSQRT, v, '0);
        for (int i = 0; i < N; i++) begin
            v [i*W +: W] = 32'h3F800000;
            v2[i*W +: W] = 32'h40000000;
        end
        v [0*W +: W] = 32'h42C80000; v2[0*W +: W] = 32'hC2C80000;  // 100-100
        v [1*W +: W] = 32'h7F800000; v2[1*W +: W] = 32'h3F800000;  // Inf+1
        v [2*W +: W] = 32'h7F800000; v2[2*W +: W] = 32'hFF800000;  // Inf-Inf
        v [3*W +: W] = 32'h7FC00000;                               // NaN
        v [4*W +: W] = 32'h5A000000; v2[4*W +: W] = 32'h35800000;  // big+tiny
        v [5*W +: W] = 32'h3F800001; v2[5*W +: W] = 32'hBF800000;  // cancel->ulp
        send_vec(OP_ADD, v, v2);
        v [2*W +: W] = 32'h7F800000; v2[2*W +: W] = 32'h00000000;  // Inf*0
        v [5*W +: W] = 32'h00000000; v2[5*W +: W] = 32'h40A00000;  // 0*5
        send_vec(OP_MUL, v, v2);
        idle(3);

        // ---- directed: pointwise + norms ----
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'h3F7FFFFF;
        v[1*W +: W] = 32'h7FC00000; v[2*W +: W] = 32'h7F800000;
        v[3*W +: W] = 32'hFF800000; v[4*W +: W] = 32'h80000000;
        v[5*W +: W] = 32'h00400000; v[6*W +: W] = 32'hBF800000;
        send_vec(OP_BYPASS,   v, '0);
        send_vec(OP_CVT_BF16, v, '0);
        send_vec(OP_RELU,     v, '0);
        send_vec(OP_GELU,     v, '0);
        send_vec(OP_SILU,     v, '0);
        for (int i = 0; i < N; i++) v[i*W +: W] = 32'h40400000;
        send_vec(OP_RMSNORM,   v, '0);
        send_vec(OP_LAYERNORM, v, '0);
        for (int i = 0; i < N; i++)
            v[i*W +: W] = (i % 2) ? 32'h3F800000 : 32'hBF800000;
        send_vec(OP_LAYERNORM, v, '0);
        idle(3);

        // ---- per-op randoms (kscale = 1.0) ----
        run_randoms(OP_BYPASS,    150);
        run_randoms(OP_CVT_BF16,  150);
        run_randoms(OP_RELU,      150);
        run_randoms(OP_GELU,      200);
        run_randoms(OP_SILU,      200);
        run_randoms(OP_EXP,       400);
        run_randoms(OP_RECIP,     400);
        run_randoms(OP_RSQRT,     400);
        run_randoms(OP_ADD,       300);
        run_randoms(OP_MUL,       300);
        run_randoms(OP_SOFTMAX,   500);
        run_randoms(OP_RMSNORM,   250);
        run_randoms(OP_LAYERNORM, 250);

        // ---- mixed phase: a random op EVERY vector ----
        for (int k = 0; k < 600; k++) begin
            logic [3:0] op;
            op = 4'($urandom_range(0, 12));
            send_vec(op, (op == OP_RMSNORM || op == OP_LAYERNORM)
                           ? rand_norm_vec_f(op) : rand_vec_f(op),
                     rand_vec_f(op));
            if ($urandom_range(0, 9) == 0) idle($urandom_range(1, 2));
        end

        // ---- softmax kscale phases ----
        idle(10);
        in_kscale = 17'(K_D64);
        run_randoms(OP_SOFTMAX, 250);
        idle(10);
        in_kscale = 17'(K_D16);
        run_randoms(OP_SOFTMAX, 250);

        // drain the pipeline, then report
        @(negedge clk);
        in_valid = 1'b0;
        repeat (12) @(negedge clk);

        if (exp_q.size() != 0) begin
            $display("*** FAIL *** %0d expected outputs never appeared", exp_q.size());
            $finish;
        end
        $display("op counts: byp=%0d cvt=%0d relu=%0d gelu=%0d silu=%0d exp=%0d recip=%0d rsqrt=%0d add=%0d mul=%0d sm=%0d rms=%0d ln=%0d",
                 n_op[0], n_op[1], n_op[2], n_op[3], n_op[4], n_op[5], n_op[6],
                 n_op[7], n_op[8], n_op[9], n_op[10], n_op[11], n_op[12]);
        $display("max ulp err: exp=%.2f recip=%.2f rsqrt=%.2f add=%.2f mul=%.2f",
                 ulp_max[5], ulp_max[6], ulp_max[7], ulp_max[8], ulp_max[9]);
        $display("*** PASS *** %0d vectors, %0d lane-checks, softmax max |err| = %g",
                 n_out, n_checks, sm_err);
        $finish;
    end

    // watchdog
    initial begin
        #200000;
        $display("TIMEOUT");
        $finish;
    end

endmodule
