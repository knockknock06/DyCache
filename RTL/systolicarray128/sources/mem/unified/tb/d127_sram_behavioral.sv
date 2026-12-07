// d127_sram_behavioral.sv — **simulation stand-in** for the unified-memory SRAM macros (functional model, not the vendor encrypted netlist)
//
// Same module names and ports as mem/unified/d127_sram_bb.sv; compile exactly one of the two:
//   synthesis -> d127_sram_bb.sv (empty shell); simulation -> this file (with behavior).
// Single port: functional pins CEB/WEB/A/D/BWEB/Q; the M pins (CEBM/...) are BIST/margin and are
// ignored, assuming AWT=0 in functional simulation.
// Timing: synchronous write (WEB=0, BWEB active-low per-bit write enable); read Q is registered one
// cycle (ppbuf_u adds one more register = 2-cycle read latency).

`timescale 1ns/1ps

// Macro that declares one behavioral SRAM module: a DEPTH x 128 array with
// bit-masked synchronous write and one-cycle registered read.
`define D127_BEH(NAME, DEPTH, AW)                                        \
module NAME (                                                            \
    SLP, SD, CLK, CEB, WEB, A, D, BWEB,                                  \
    CEBM, WEBM, AM, DM, BWEBM, BIST, AWT, Q);                            \
    input              SLP, SD, CLK, CEB, WEB;                           \
    input  [AW-1:0]    A;                                                \
    input  [127:0]     D, BWEB;                                          \
    input              CEBM, WEBM;                                       \
    input  [AW-1:0]    AM;                                               \
    input  [127:0]     DM, BWEBM;                                        \
    input              BIST, AWT;                                        \
    output reg [127:0] Q;                                                \
    reg [127:0] mem [0:DEPTH-1];                                         \
    always @(posedge CLK) begin                                         \
        if (!CEB && !SD) begin                                          \
            if (!WEB) mem[A] <= (D & ~BWEB) | (mem[A] & BWEB);          \
            else      Q      <= mem[A];                                 \
        end                                                            \
    end                                                                \
endmodule

// One behavioral model per supported depth flavor (name, depth, address width).
`D127_BEH(TS1N28HPCPHVTB32X128M4SWBASO,   32,    5)
`D127_BEH(TS1N28HPCPHVTB64X128M4SWBASO,   64,    6)
`D127_BEH(TS1N28HPCPHVTB128X128M4SWBASO,  128,   7)
`D127_BEH(TS1N28HPCPHVTB256X128M4SWBASO,  256,   8)
`D127_BEH(TS1N28HPCPHVTB512X128M4SWBASO,  512,   9)
`D127_BEH(TS1N28HPCPHVTB1024X128M4SWBASO, 1024, 10)
`D127_BEH(TS1N28HPCPHVTB8192X128M4SWBASO, 8192, 13)

`undef D127_BEH
