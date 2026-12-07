// top256_sorter.sv — streaming Top-K (K=256) selection via a sorted register array
//
// One BF16 sample per cycle streams in on `data_in` (qualified by `valid_in`).
// The block keeps the K = N = 256 LARGEST values seen so far in N registers
// ("slots"), held sorted ASCENDING by numeric BF16 value:
//     slot[0]   = smallest kept value  (== the running acceptance threshold)
//     slot[N-1] = largest kept value
// Only slots [0 .. count-1] are valid; the block works for an unbounded input
// stream and always holds the current Top-256.
//
// -------------------------------------------------------------------------
// BF16 comparison (this is the numeric ordering used everywhere):
//   data_in is bfloat16: {sign, exp[7:0], mant[6:0]}.  BF16 values are compared
//   NUMERICALLY (IEEE ordering: -Inf < negatives < -0 < +0 < positives < +Inf)
//   using the classic monotonic-key transform
//       key(a) = a[15] ? ~a : {1'b1, a[14:0]}
//   i.e. flip all bits of a negative number, set the MSB of a non-negative one.
//   An UNSIGNED compare of two keys is then exactly a numeric BF16 compare, so
//   the per-slot hardware is still one plain 16-bit unsigned comparator.
//   Notes:
//     - -0 orders just below +0 (they differ only when tie-broken; a Top-K
//       multiset treats them as adjacent equal-valued codes — harmless).
//     - NaN inputs (exp == 8'hFF, mant != 0) are NOT numbers: they are DROPPED
//       at the input (never inserted, `accepted` = 0 for them).
//     - +/-Inf are legal samples and order above/below everything finite.
//
// Slot registers hold the KEY form, not the raw BF16: the key transform is done
// ONCE on the input and inverted ONCE on each value output (threshold, rd_data)
//     unkey(k) = k[15] ? {1'b0, k[14:0]} : ~k        (exact inverse of key())
// This saves a 15-bit conditional-invert in front of every one of the N slot
// comparators (~N*15 XORs) — the compare network sees plain unsigned integers.
//
// -------------------------------------------------------------------------
// Per-cycle behaviour (in key space; identical to the classic sorted-array
// insert, since key() is order-preserving):
//
//   Array NOT full (count < N)  → every (non-NaN) sample is kept:
//       x is inserted at its sorted position; all slots that are >= x shift one
//       slot to the RIGHT to make room (the smaller stays put, the larger moves
//       right).  count += 1.
//
//   Array FULL (count == N):
//       x >  slot[0]: x displaces the current minimum — slot[0] is evicted —
//           and x bubbles RIGHT to its sorted position while the slots below it
//           shift one slot LEFT.  count stays N.
//       x <= slot[0]: x is not in the Top-256 → dropped, array unchanged.
//
// The sequential bubbling ("compare with the right neighbour, again and again,
// until it is in order") is completed in ONE cycle: because the array is
// already sorted, the insert-and-shift is a purely LOCAL compare-exchange at
// every slot, all 256 done in parallel.  Cost per slot = one W-bit unsigned
// comparator + a 3:1 mux.  Result: 1 sample/cycle throughput, single-cycle
// latency, and a short critical path independent of N (the classic systolic
// sorter / shift-register priority queue).

module top256_sorter #(
    parameter int unsigned N      = 256,   // number of slots / K
    parameter int unsigned W      = 16,    // sample width (bfloat16 — do not override)
    // ---- derived widths (do not override) ----
    parameter int unsigned CW     = $clog2(N + 1),          // count 0..N inclusive
    parameter int unsigned AW     = (N > 1) ? $clog2(N) : 1 // read-out address
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Streaming input: one BF16 sample per cycle when valid_in is high.
    input  logic                     valid_in,
    input  logic [W-1:0]             data_in,

    // Status
    output logic [CW-1:0]            count,     // # of valid slots, 0..N
    output logic                     full,      // count == N
    output logic                     empty,     // count == 0
    output logic                     accepted,  // this cycle's sample was kept
    output logic [W-1:0]             threshold, // slot[0] == current min kept
                                                // (BF16; meaningful when count>0)

    // Combinational read-out of any slot (drain interface), BF16 encoding.
    // slot[0] is the smallest kept, slot[count-1] the largest.
    input  logic [AW-1:0]            rd_addr,
    output logic [W-1:0]             rd_data
);
    // ---------------------------------------------------------------------
    // State: the sorted slot array (in KEY form) + valid count.
    // ---------------------------------------------------------------------
    logic [W-1:0] slot_q [N];        // current sorted keys
    logic [W-1:0] slot_d [N];        // next-state keys
    logic [CW-1:0] cnt_q, cnt_d;     // number of valid slots

    // BF16 <-> monotonic unsigned key (see header).
    function automatic logic [W-1:0] key_fn(input logic [W-1:0] a);
        key_fn = a[W-1] ? ~a : {1'b1, a[W-2:0]};
    endfunction
    function automatic logic [W-1:0] unkey_fn(input logic [W-1:0] k);
        unkey_fn = k[W-1] ? {1'b0, k[W-2:0]} : ~k;
    endfunction
    // BF16 NaN: exponent all ones with a non-zero mantissa.
    function automatic logic is_nan_fn(input logic [W-1:0] a);
        is_nan_fn = (a[W-2 -: 8] == 8'hFF) && (a[W-10:0] != '0);
    endfunction

    // ---------------------------------------------------------------------
    // Next-state: one parallel compare-exchange per slot.
    // ---------------------------------------------------------------------
    logic [N-1:0] ge_eff;   // per slot: (slot is valid ? slot >= x : +INF >= x)
    logic         is_full;
    logic [W-1:0] x;        // incoming sample, key form
    logic         v;        // valid_in with NaN samples masked off

    // Compute x/v/is_full, the per-slot ge_eff flags, then the insert/shift
    // network for the full and not-full cases (hold otherwise).
    always_comb begin
        x       = key_fn(data_in);
        v       = valid_in & ~is_nan_fn(data_in);
        is_full = (cnt_q == CW'(N));

        // Effective ">= x": empty slots (index >= count) act as +INF, so they
        // are always ">= x".  This makes the empty region the high end of the
        // sorted array and lets the same rule fill the first empty slot.
        for (int i = 0; i < int'(N); i++)
            ge_eff[i] = (CW'(i) >= cnt_q) ? 1'b1 : (slot_q[i] >= x);

        // Default: hold.
        cnt_d = cnt_q;
        for (int i = 0; i < int'(N); i++)
            slot_d[i] = slot_q[i];

        if (v) begin
            if (is_full) begin
                // FULL: evict slot[0] (the min) and insert x by shifting the
                // sub-x prefix LEFT.  If x <= slot[0] every slot stays => drop.
                cnt_d = cnt_q;  // remains N
                for (int i = 0; i < int'(N); i++) begin
                    if (ge_eff[i])
                        slot_d[i] = slot_q[i];                    // >= x : stays
                    else if (i == int'(N)-1 || ge_eff[i+1])
                        slot_d[i] = x;                            // insert point
                    else
                        slot_d[i] = slot_q[i+1];                  // shift left
                end
            end else begin
                // NOT FULL: keep everything.  Insert x by shifting the >=x
                // suffix RIGHT; count grows by one.
                cnt_d = cnt_q + 1'b1;
                for (int i = 0; i < int'(N); i++) begin
                    if (!ge_eff[i])
                        slot_d[i] = slot_q[i];                    // < x : stays
                    else if (i == 0 || !ge_eff[i-1])
                        slot_d[i] = x;                            // insert point
                    else
                        slot_d[i] = slot_q[i-1];                  // shift right
                end
            end
        end
    end

    // ---------------------------------------------------------------------
    // Sequential state.
    // ---------------------------------------------------------------------
    // Register the slot array and count; reset to empty.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt_q <= '0;
            for (int i = 0; i < int'(N); i++)
                slot_q[i] <= '0;
        end else begin
            cnt_q <= cnt_d;
            for (int i = 0; i < int'(N); i++)
                slot_q[i] <= slot_d[i];
        end
    end

    // ---------------------------------------------------------------------
    // Outputs (slots hold keys — convert back to BF16 on the value ports).
    // ---------------------------------------------------------------------
    assign count     = cnt_q;
    assign full      = (cnt_q == CW'(N));
    assign empty     = (cnt_q == '0);
    assign threshold = unkey_fn(slot_q[0]);
    // A sample is kept if it is a number and the array is not full, or (when
    // full) it beats the current minimum.
    assign accepted  = v & (~full | (x > slot_q[0]));
    assign rd_data   = unkey_fn(slot_q[rd_addr]);

endmodule
