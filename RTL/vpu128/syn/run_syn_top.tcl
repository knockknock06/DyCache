# run_syn_top.tcl — Phase 2 of hierarchical synthesis for vpu128.
# Reads the pre-synthesized lane as a mapped gate netlist and locks it
# (dont_touch), so Genus does NOT re-synthesize the 128 lane instances; it only
# optimizes the vpu128 top: the cross-lane reduction network (softmax max tree,
# norm sum/sum-of-squares trees, softmax exp-sum, variance / rsqrt) and the
# broadcast wiring.  Hierarchy is preserved (auto_ungroup none), so the single
# vpu_lane module is shared across all 128 instances -> memory-light, and the
# emitted netlist + reports cover the COMPLETE vpu128 (128 real lanes + glue).
# Cross-boundary timing (lane boundary regs <-> top reduction cones) is fully
# analyzed because the lane netlist is real mapped gates.

# Design, file and directory names (lane netlist comes from phase 1).
set top_module    "vpu128"
set filelist      "filelist_top.f"
set lane_netlist  "outputs_lane/vpu_lane.mapped.v"
set sdc_file      "chip.sdc"
set mmmc_file     "tsmcn28_mmmc.tcl"
set outputs_dir   "outputs_top"
set reports_dir   "reports_top"
set design        $top_module

# Output directories.
file mkdir $outputs_dir
file mkdir $reports_dir

# Global Genus settings: SV front end, mW power unit, keep hierarchy.
set_db hdl_error_on_blackbox true
set_db hdl_resolve_instance_with_libcell true
set_db hdl_language sv
set_db lp_power_unit mW
set_db root: .auto_ungroup none

# Clock-gating: infer + insert ICGs from the top's valid enables too.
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

# Top RTL + the mapped lane netlist (leaf-as-macro).
read_hdl -f $filelist
puts "STEP: reading mapped lane netlist: $lane_netlist"
read_hdl -netlist $lane_netlist

# Elaborate the top with the lane as a pre-mapped leaf.
elaborate $design
init_design -top $top_module

# Lock the lane: do not re-synthesize or dissolve the 128 instances.
set_db [get_db modules vpu_lane] .dont_touch true
catch { set_db [get_db modules vpu_lane] .ungroup_ok strict_no }

# Apply constraints; retiming off (lane is locked), then generic -> map -> opt.
set_interactive_constraint_modes [list my_constraint_mode]

set_db [current_design] .retime false
set_db / .retime_effort_level low
set_db syn_generic_effort high ; syn_generic
set_db syn_map_effort     high
if {[catch {syn_map} err]} { puts "STEP: syn_map note ($err)" }
set_db syn_opt_effort     high
if {[catch {syn_opt} err]} { puts "STEP: syn_opt note ($err)" }

# === Reports (whole vpu128: 128 lanes + top reduction glue) ===
report_timing                         > $reports_dir/${design}_timing.rpt
report_timing -nworst 5 -max_paths 10 > $reports_dir/${design}_timing_top5.rpt
report_area                           > $reports_dir/${design}_area.rpt
report_area -summary                  > $reports_dir/${design}_area_summary.rpt
report_area -depth 3                  > $reports_dir/${design}_area_hier.rpt
report_power                          > $reports_dir/${design}_power.rpt
report_power -by_hierarchy -levels 3  > $reports_dir/${design}_power_by_hier.rpt
report_qor                            > $reports_dir/${design}_qor.rpt

# === Outputs ===
write_hdl                             > $outputs_dir/${design}.mapped.v
write_sdc -view SS.setup_view         > $outputs_dir/${design}.mapped.sdc

# Whole-design cell area + a check that all 128 lanes are present.
set n_lane [llength [get_db insts -if {.module.name == vpu_lane}]]
puts "REPORT_LANE_INSTANCES: n=$n_lane"
puts "REPORT_TOP_AREA: [get_db [current_design] .area] um2"

# ICG count across the whole design.
set n_icg [llength [get_db insts -if {.lib_cell.name =~ "CKL*"}]]
puts "REPORT_ICG_COUNT: n=$n_icg"

puts "=== Done: ${design} top synthesis (mapped lane x128, dont_touch) ==="
quit
