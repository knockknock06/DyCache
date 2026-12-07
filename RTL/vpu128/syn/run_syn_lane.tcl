# run_syn_lane.tcl — Phase 1 of hierarchical (ILM) synthesis for vpu128.
# Synthesizes ONE lane PE (vpu_lane) standalone to TSMC N28, then writes its
# mapped netlist + an ILM so the top run (run_syn_top.tcl) can instantiate it
# 128x without re-synthesizing it.  This is what makes the design partition
# across cores: the flat vpu128 folded ~13.3M generic instances into a single
# un-partitionable genopt job (1 of 16 cores busy); one lane is ~104k instances.
#
# Clock-gating inference is ON (same as the flat recipe): every pipeline
# stage's data registers are gated by that stage's valid bit.

# Design, file and directory names.
set top_module    "vpu_lane"
set filelist      "filelist_lane.f"
set sdc_file      "chip_lane.sdc"
set mmmc_file     "tsmcn28_mmmc.tcl"
set outputs_dir   "outputs_lane"
set reports_dir   "reports_lane"
set design        $top_module

# Output directories (the ILM goes under outputs_lane/ilm).
file mkdir $outputs_dir
file mkdir $reports_dir
file mkdir $outputs_dir/ilm

# Global Genus settings: SV front end, mW power unit, keep hierarchy.
set_db hdl_error_on_blackbox true
set_db hdl_resolve_instance_with_libcell true
set_db hdl_language sv
set_db lp_power_unit mW
set_db root: .auto_ungroup none

# Clock-gating: infer + insert ICGs from the RTL valid enables.
set_db lp_clock_gating_infer_enable true
set_db lp_insert_clock_gating       true
foreach c [get_db base_cells -if {.name =~ "CKLHQD*"}] { set_db $c .dont_use false }

# Multi-core synthesis.
set_db max_cpus_per_server 16
set_multi_cpu_usage -local_cpu 16

# Constraints, MMMC corners and analysis views.
create_constraint_mode -name my_constraint_mode -sdc_files [list $sdc_file]
read_mmmc $mmmc_file
set_analysis_view -setup {SS.setup_view} -hold {FF.hold_view TT.extra_view}

# Read and elaborate the lane RTL.
read_hdl -f $filelist
elaborate $design
init_design -top $top_module
set_interactive_constraint_modes [list my_constraint_mode]

# Retiming ON: the norm tail is a multiply -> abs -> FP32-encode cloud split
# across the s8/s9 registers (P8_q, out_o).  Freezing the full 42-bit product
# at P8_q makes Genus resolve it with a slow ripple CPA (~1.37 ns); retiming
# instead repositions the s8/s9 boundary through the multiplier (carry-save),
# balancing the two stages so neither approaches the period.  P8_q/out_o are
# free-running in the RTL so retiming is not blocked by clock-gating enables.
set_db [current_design] .retime true
set_db / .retime_effort_level high
# Keep the reduction-EXPORT registers (x1_o<-x1_q s1, A3_o<-A3_q s3, w4_o<-w4_q
# s4) pinned at the lane boundary.  Their output ports have output_delay 0 in the
# lane SDC, so retiming would otherwise push per-lane logic (e.g. the softmax
# w=u*kscale multiply feeding w4_q) PAST the port; at the top that logic then
# stacks on the 128-lane reduction trees (max / exp-sum / sum-of-squares) and
# blows the period.  dont_retime freezes these boundary flops (retiming still
# balances the norm multiply -> out_o cone, which is what we need it for).
foreach base {x1_q A3_q w4_q} {
    set ff [get_db insts -if ".name =~ *${base}_reg*"]
    if {[llength $ff] > 0} {
        set_db $ff .dont_retime true
        puts "STEP: dont_retime set on ${base} ([llength $ff] flops)"
    } else {
        puts "STEP: WARNING: no flops matched ${base}_reg"
    }
}
# Synthesis: generic -> map -> opt, all at high effort.
set_db syn_generic_effort high ; syn_generic
set_db syn_map_effort     high ; syn_map
set_db syn_opt_effort     high ; syn_opt
# Explicit retiming pass as well (attribute-driven retiming already runs inside
# syn_generic/syn_opt; this is belt-and-suspenders and is catch-guarded so a
# version syntax mismatch cannot abort the run).
if {[catch {retime -min_delay} err]} { puts "STEP: explicit retime skipped ($err)" }
if {[catch {syn_opt -incremental} err]} { puts "STEP: incr opt note ($err)" }

# === Reports ===
report_timing                         > $reports_dir/${design}_timing.rpt
report_timing -nworst 5 -max_paths 10 > $reports_dir/${design}_timing_top5.rpt
report_area                           > $reports_dir/${design}_area.rpt
report_area -summary                  > $reports_dir/${design}_area_summary.rpt
report_power                          > $reports_dir/${design}_power.rpt
report_qor                            > $reports_dir/${design}_qor.rpt

# === Outputs ===
write_hdl                             > $outputs_dir/${design}.mapped.v
write_sdc -view SS.setup_view         > $outputs_dir/${design}.mapped.sdc

# ICG count — parse the emitted netlist.
set n_icg 0
set fh [open $outputs_dir/${design}.mapped.v r]
while {[gets $fh line] >= 0} { if {[regexp {\mCKL[A-Z0-9]+\M} $line]} { incr n_icg } }
close $fh
puts "REPORT_ICG_COUNT: n=$n_icg"

# Cell area of one lane (drives the x128 total in the README breakdown).
puts "REPORT_LANE_AREA: [get_db [current_design] .area] um2"

# === ILM generation (block side) ===
# Archive the full mapped design first (generate_ilm is destructive), then
# emit the interface-logic model that run_syn_top.tcl reads back.
catch { write_db $outputs_dir/${design}.genus.db }
puts "STEP: ILM preview begin"
catch { generate_ilm -preview }
puts "STEP: ILM preview end"
generate_ilm -basename $outputs_dir/ilm/${design}
puts "STEP: ILM generated -basename $outputs_dir/ilm/${design}"

puts "=== Done: ${design} lane synthesis (period from chip.sdc) ==="
quit
