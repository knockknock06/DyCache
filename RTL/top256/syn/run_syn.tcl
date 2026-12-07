# run_syn.tcl — Genus synthesis for top256_sorter (TSMC N28).
# Flat single-module recipe, forked from SA-rtl/tessera/PE/int8_int32/syn/run_syn.tcl.
# Clock-gating inference is ON: the slot registers only update when valid_in is
# high (and each slot only when it actually changes), so Genus maps that enable
# to PDK integrated clock gates — a large dynamic-power win on 256 int8 flops.

# --- Flow inputs/outputs: top, RTL filelist, SDC, MMMC, result dirs ---
set top_module    "top256_sorter"
set filelist      "../filelist.f"
set sdc_file      "chip.sdc"
set mmmc_file     "tsmcn28_mmmc.tcl"
set outputs_dir   "outputs"
set reports_dir   "reports"
set design        $top_module

# Create result directories.
file mkdir $outputs_dir
file mkdir $reports_dir

# Global Genus settings: no blackboxes, SV input, mW power unit, keep hierarchy.
set_db hdl_error_on_blackbox true
set_db hdl_resolve_instance_with_libcell true
set_db hdl_language sv
set_db lp_power_unit mW
set_db root: .auto_ungroup none

# Clock-gating: infer + insert ICGs from RTL enables (the valid_in / per-slot
# hold enables).  Unlock TSMC HVT ICG (CKLHQD*) so it is a valid mapping target.
set_db lp_clock_gating_infer_enable true
set_db lp_insert_clock_gating       true
foreach c [get_db base_cells -if {.name =~ "CKLHQD*"}] { set_db $c .dont_use false }

# 16-way parallel elaboration/mapping (matches the reference flow default).
set_db max_cpus_per_server 16
set_multi_cpu_usage -local_cpu 16

# Constraint mode + MMMC corners; SS for setup, FF/TT for hold.
create_constraint_mode -name my_constraint_mode -sdc_files [list $sdc_file]
read_mmmc $mmmc_file
set_analysis_view -setup {SS.setup_view} -hold {FF.hold_view TT.extra_view}

# Read, elaborate and initialise the design.
read_hdl -f $filelist
elaborate $design
init_design -top $top_module
set_interactive_constraint_modes [list my_constraint_mode]

# No retiming; high-effort generic -> map -> opt synthesis.
set_db [current_design] .retime false
set_db / .retime_effort_level low
set_db syn_generic_effort high ; syn_generic
set_db syn_map_effort     high ; syn_map
set_db syn_opt_effort     high ; syn_opt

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

# ICG count — parse the emitted netlist (robust with hierarchy preserved, where
# get_db insts does not recurse into the inferred clock-gating submodules).
set n_icg 0
set fh [open $outputs_dir/${design}.mapped.v r]
while {[gets $fh line] >= 0} { if {[regexp {\mCKL[A-Z0-9]+\M} $line]} { incr n_icg } }
close $fh
puts "REPORT_ICG_COUNT: n=$n_icg"

# Finish.
puts "=== Done: ${design} synthesis (period from chip.sdc) ==="
quit
