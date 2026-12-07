// d127_sram_bb.sv — SRAM macro black boxes for the unified memory (TSMC N28 d127 single-port family, all x128 I/O)
//
// Synthesis-only empty shells (ports = vendor Verilog model ts1n28hpcphvtb{depth}x128m4swbaso_180a).
// For simulation use mem/unified/tb/d127_sram_behavioral.sv instead (compile exactly one of the two).
// Depth flavors: 32/64/128/256/512/1024 (L1, x128) + 8192 (L2, x128). Address width = clog2(depth).
// All views from MEMORY_UNIFY_PLAN.md section 3 have been generated.

// Macro that declares one empty black-box module with the vendor port list.
`celldefine
`define D127_BB(NAME, WORDS, AW)                                         \
module NAME (                                                            \
    SLP, SD, CLK, CEB, WEB, A, D, BWEB,                                  \
    CEBM, WEBM, AM, DM, BWEBM, BIST, AWT, Q);                            \
    input          SLP, SD;                                             \
    input          CLK, CEB, WEB;                                       \
    input  [AW-1:0]  A;                                                 \
    input  [127:0] D;                                                   \
    input  [127:0] BWEB;                                                \
    input          CEBM, WEBM;                                          \
    input  [AW-1:0]  AM;                                                \
    input  [127:0] DM;                                                  \
    input  [127:0] BWEBM;                                               \
    input          BIST, AWT;                                           \
    output [127:0] Q;                                                   \
endmodule

// One black box per supported depth flavor (name, words, address width).
`D127_BB(TS1N28HPCPHVTB32X128M4SWBASO,   32,    5)
`D127_BB(TS1N28HPCPHVTB64X128M4SWBASO,   64,    6)
`D127_BB(TS1N28HPCPHVTB128X128M4SWBASO,  128,   7)
`D127_BB(TS1N28HPCPHVTB256X128M4SWBASO,  256,   8)
`D127_BB(TS1N28HPCPHVTB512X128M4SWBASO,  512,   9)
`D127_BB(TS1N28HPCPHVTB1024X128M4SWBASO, 1024, 10)
`D127_BB(TS1N28HPCPHVTB8192X128M4SWBASO, 8192, 13)

`undef D127_BB
`endcelldefine
