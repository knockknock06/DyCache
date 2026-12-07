# run_syn_step_ilm.tcl — ILM hierarchical synthesis step (design decision 2026-07-24; forked from run_syn_step.tcl).
# Differences from the main tcl (everything else is the same recipe line for line):
#   1. ILM_READS   – consumer side (top level): "mod=dir;mod=dir"; after read_hdl and before
#                    elaborate, call read_ilm_from_files (-logical; dir must contain mod.v / mod.sdc).
#   2. BUDGET_*    – scheme-2 timing budgets (non-zero block-level I/O delays so a lower level
#                    leaves budget for the level above): BUDGET_IN_DEF / BUDGET_OUT_DEF
#                    (default 0 = original behavior); BUDGET_IN_RULES / BUDGET_OUT_RULES =
#                    "port_pat:ns ..." per-port overrides.
#   3. ILM_GEN=1   – producer side (block level): after write_hdl, write_db + generate_ilm -preview
#                    (reduction ratio goes to syn.log) + generate_ilm -basename outputs/ilm/<top>
#                    (destructive, hence done last).
#
# Each step:
#   - Same T-cube-style recipe: clk_uncertainty=20 ps, tns_opto true, flatten,
#     retime false, effort high/high/high
#   - Reads RTL of THIS level + previously-mapped LEAF NETLISTS (gate-level)
#   - Genus treats the leaf netlists as already-mapped → it does not re-synth them
#   - Writes mapped.v at this level → becomes the leaf for the next step
#
# Env vars (caller sets):
#   TOP_MODULE          – top module name for this step
#   FILELIST            – RTL filelist for this step
#   LEAF_NETLISTS       – space-separated previous-step mapped.v files (may be empty)
#   CLK_PERIOD_NS       – target period for this step
#   CLK_UNCERTAINTY_NS  – default 0.02 (20 ps, T-cube style)
#   MMMC_FILE           – tsmcn28_mmmc.tcl
#   REPORTS_DIR         – output reports dir
#   OUTPUTS_DIR         – output mapped/sdc dir
#   STEP_NAME           – tag for logs/reports (e.g. PE, sub, strip, pod, chip)

# Step configuration from the caller's environment variables.
set top_module        $::env(TOP_MODULE)
set filelist          $::env(FILELIST)
set leaf_netlists     [expr {[info exists ::env(LEAF_NETLISTS)] ? $::env(LEAF_NETLISTS) : ""}]
# T-cube-style leaf-as-macro (read wrapper providing parametrized stub +
# read mapped netlist of *_impl module + dont_touch the mapped module so
# Genus does not re-synth the leaf in this step). Space-separated lists.
set macro_wrappers    [expr {[info exists ::env(MACRO_WRAPPERS)] ? $::env(MACRO_WRAPPERS) : ""}]
set macro_netlists    [expr {[info exists ::env(MACRO_NETLISTS)] ? $::env(MACRO_NETLISTS) : ""}]
set macro_modules     [expr {[info exists ::env(MACRO_MODULES)]  ? $::env(MACRO_MODULES)  : ""}]
# Clock target, MMMC file, output dirs and step tag.
set clk_period_ns     $::env(CLK_PERIOD_NS)
set clk_uncertainty_ns [expr {[info exists ::env(CLK_UNCERTAINTY_NS)] ? $::env(CLK_UNCERTAINTY_NS) : 0.02}]
set mmmc_file         $::env(MMMC_FILE)
set reports_dir       $::env(REPORTS_DIR)
set outputs_dir       $::env(OUTPUTS_DIR)
set step_name         [expr {[info exists ::env(STEP_NAME)] ? $::env(STEP_NAME) : $top_module}]
set constraint_mode_name my_constraint_mode

# Create output directories.
file mkdir $reports_dir
file mkdir $outputs_dir

# HDL read settings: no silent blackboxes, SystemVerilog input.
set_db hdl_error_on_blackbox true
set_db hdl_language sv
# SYN_SINGLE_CPU=1 → single core (fallback for PBS distributed generic-assemble failures;
# lesson from 32A_pla_array SYNTH-3 on 2026-07-15; the orchestrator sets it when retrying a failed syn step)
if {[info exists ::env(SYN_SINGLE_CPU)] && $::env(SYN_SINGLE_CPU) eq "1"} {
    set_db max_cpus_per_server 1
    set_multi_cpu_usage -local_cpu 1
    puts "STEP: SYN_SINGLE_CPU=1 (PBS fallback, single-core synthesis)"
} else {
    # SYN_MAX_CPUS=<n> → override the default 16 cores (the v3 Track B128 third slot used 32)
    set syn_ncpu 16
    if {[info exists ::env(SYN_MAX_CPUS)]} {
        set syn_ncpu $::env(SYN_MAX_CPUS)
        puts "STEP: SYN_MAX_CPUS=$syn_ncpu"
    }
    set_db max_cpus_per_server $syn_ncpu
    set_multi_cpu_usage -local_cpu $syn_ncpu
}
# Report power in mW.
set_db lp_power_unit mW

# T-cube-style: TNS-aware opt + flatten + ungroup-aggressive
set_db root: .auto_ungroup both
set_db tns_opto true
set_db optimize_constant_0_flops true
set_db optimize_constant_1_flops true
set_db delete_unloaded_seqs true

# Clock gating master switch ON so user-instantiated clk_gate (tessera strip
# clock-gate) maps to PDK ICG. Genus picks CKLNQD*/CKLHQD* automatically.
set_db lp_clock_gating_infer_enable true
set_db lp_insert_clock_gating       true

# Open dont_use override on TSMC CKLHQD* (HVT ICG) so it's a valid mapping target.
foreach c [get_db base_cells -if {.name =~ "CKLHQD*"}] {
    set_db $c .dont_use false
}
foreach v {SS FF TT} {
    if {[catch { get_db lib_cells -if {.name =~ "CKLHQD*"} } cells]} { continue }
    foreach c $cells { catch { set_db $c .dont_use false } }
}

# MMMC + analysis view (single dummy SDC defines clock interactively below).
create_constraint_mode -name $constraint_mode_name -sdc_files [list]
read_mmmc $mmmc_file
set_analysis_view -setup {SS.setup_view} -hold {FF.hold_view TT.extra_view}

# Read RTL + any previously-mapped leaf netlists (gate-level macros).
read_hdl -f $filelist
if {[string length [string trim $leaf_netlists]] > 0} {
    foreach nl [split $leaf_netlists " "] {
        if {[string length [string trim $nl]] == 0} { continue }
        puts "STEP: reading leaf netlist: $nl"
        read_hdl -netlist $nl
    }
}
# T-cube leaf-as-macro: read parametrized wrapper(s) + mapped impl netlist(s).
foreach w [split $macro_wrappers " "] {
    if {[string length [string trim $w]] == 0} { continue }
    puts "STEP: reading macro wrapper: $w"
    read_hdl $w
}
foreach nl [split $macro_netlists " "] {
    if {[string length [string trim $nl]] == 0} { continue }
    puts "STEP: reading macro netlist: $nl"
    read_hdl -netlist $nl
}

# === ILM consumer side (top level): the manual requires this after read_hdl / before elaborate ===
set ilm_reads [expr {[info exists ::env(ILM_READS)] ? $::env(ILM_READS) : ""}]
foreach spec [split $ilm_reads ";"] {
    set spec [string trim $spec]
    if {$spec eq ""} { continue }
    lassign [split $spec "="] ilm_mod ilm_dir
    puts "STEP: read_ilm_from_files $ilm_mod from $ilm_dir"
    set ilm_args [list -module_name $ilm_mod -verilog_file $ilm_dir/$ilm_mod.v \
                       -input_directory $ilm_dir -logical]
    if {[file exists $ilm_dir/$ilm_mod.sdc]} {
        lappend ilm_args -sdc_file $ilm_dir/$ilm_mod.sdc
    }
    read_ilm_from_files {*}$ilm_args
}

# Elaborate (optionally with -parameters "P1 v1 P2 v2 ..." for parameter overrides).
# Genus mangles the elaborated module name as <top>_<P1><V1>_<P2><V2>... when
# -parameters is used; capture that name and use it for init_design + write_hdl
# downstream. Sentinel file lets run.sh's perl-rename know what name to rewrite.
set elab_params [expr {[info exists ::env(ELAB_PARAMS)] ? $::env(ELAB_PARAMS) : ""}]
if {[string length [string trim $elab_params]] > 0} {
    set param_list [list]
    set tokens [regexp -all -inline {\S+} $elab_params]
    foreach {pname pval} $tokens {
        lappend param_list [list $pname $pval]
    }
    puts "STEP: elaborate $top_module -parameters $param_list"
    elaborate $top_module -parameters $param_list
    set elaborated_top [get_db [current_design] .name]
    puts "STEP: elaborated module name = $elaborated_top"
    set fp [open $outputs_dir/elaborated_top.txt w]
    puts -nonewline $fp $elaborated_top
    close $fp
} else {
    elaborate $top_module
    set elaborated_top $top_module
}
init_design -top $elaborated_top
# Lock leaf macro modules: dont_touch + ungroup_ok strict_no per T-cube recipe.
foreach m [split $macro_modules " "] {
    if {[string length [string trim $m]] == 0} { continue }
    puts "STEP: locking macro module: $m"
    catch { set_db [get_db modules $m] .dont_touch true }
    catch { set_db [get_db modules $m] .ungroup_ok strict_no }
}
# Enter the constraint mode so the clock/IO constraints below apply to it.
set_interactive_constraint_modes [list $constraint_mode_name]

# Single clock with the step's target period and uncertainty.
create_clock [get_ports clk] -name clk -period $clk_period_ns \
    -waveform [list 0 [expr {$clk_period_ns / 2.0}]]
set_clock_uncertainty $clk_uncertainty_ns [get_clocks clk]
# === Scheme-2 I/O timing budgets (default 0 = original behavior; specific patterns are applied afterwards and override the default) ===
# Default I/O delays (0 unless BUDGET_*_DEF is set), applied to all ports.
set bud_in_def  [expr {[info exists ::env(BUDGET_IN_DEF)]  && $::env(BUDGET_IN_DEF)  ne "" ? $::env(BUDGET_IN_DEF)  : 0}]
set bud_out_def [expr {[info exists ::env(BUDGET_OUT_DEF)] && $::env(BUDGET_OUT_DEF) ne "" ? $::env(BUDGET_OUT_DEF) : 0}]
set_input_delay  $bud_in_def  -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay $bud_out_def -clock clk [all_outputs]
puts "STEP: budget defaults in=$bud_in_def out=$bud_out_def"
# Per-port overrides: "port_pat:ns" entries; a pattern that matches no port is skipped.
set bud_in_rules  [expr {[info exists ::env(BUDGET_IN_RULES)]  ? $::env(BUDGET_IN_RULES)  : ""}]
set bud_out_rules [expr {[info exists ::env(BUDGET_OUT_RULES)] ? $::env(BUDGET_OUT_RULES) : ""}]
foreach r $bud_in_rules {
    lassign [split $r ":"] pat val
    if {[catch { set_input_delay $val -clock clk [get_ports $pat] } e]} {
        puts "STEP: budget-in rule $r SKIPPED ($e)"
    } else { puts "STEP: budget-in  $pat = $val" }
}
foreach r $bud_out_rules {
    lassign [split $r ":"] pat val
    if {[catch { set_output_delay $val -clock clk [get_ports $pat] } e]} {
        puts "STEP: budget-out rule $r SKIPPED ($e)"
    } else { puts "STEP: budget-out $pat = $val" }
}

# Design decision 2026-07-22: the multicycle exemptions for quasi-static signals (the config-register
# glob + blk_en port rules added 07-19) were all removed in favor of structural pipelining, so the
# whole design closes single-cycle with no exemptions:
#   - bank_sel / blk_en(mask): ppbuf_u sampling stage moved earlier (scheme B); the cone ends at st_r/bk_r;
#   - use_sram / boundary_en: array_top_tessera0 second stage replicated per row (broadcast tree gets its own cycle);
#   - al/ar/pt/pb_src: pod_planaria_u second stage replicated per row;
#   - link/mir/ring enables: the ring_bus first pipe stage already terminates the cone; act/psum_dir: sub pin cones close at leaf level.
# ===== Design decision 2026-07-26: multicycle exemption for quasi-static signals (shared by chip/pod; the 07-19 recipe restored and extended) =====
# Direction/enable/select signals do not toggle during operation (only in the reconfiguration window), so
# single-cycle closure on them is meaningless — they were exactly the cause of the pod64 syn_opt churn on
# act_dir_edge_qqq→FMA and the tes chip use_sram_qq→FMA paths. setup 4 / hold 3. No-op if nothing matches.
# Added 2026-07-27: the pod's actual quasi-static config signals (the old ring/inter_pod names do not match
# the pod_planaria_u ports) — link_h/link_v_{act,psum}_en + al/ar/pt/pb_src (incl. _q/_qq); all are
# routing-source / link enables that do not toggle during operation.
# Register-instance name patterns of quasi-static config signals.
set qs_cfg_patterns [list *act_dir*_reg* *psum_dir*_reg* *use_sram*_reg* *boundary_en*_reg* \
                          *b1_merge*_reg* *ring_act_en*_reg* *ring_psum_en*_reg* \
                          *inter_pod_act_en*_reg* *inter_pod_psum_en*_reg* *blk_en*_reg* \
                          *link_h_act_en*_reg* *link_h_psum_en*_reg* \
                          *link_v_act_en*_reg* *link_v_psum_en*_reg* \
                          *al_src*_reg* *ar_src*_reg* *pt_src*_reg* *pb_src*_reg*]
# Collect matching register instances and relax their launch paths.
set qs_cfg_insts [list]
foreach qs_pat $qs_cfg_patterns {
    foreach qs_inst [get_db insts $qs_pat] { lappend qs_cfg_insts $qs_inst }
}
if {[llength $qs_cfg_insts] > 0} {
    puts "STEP: quasi-static multicycle (setup 4 / hold 3) on [llength $qs_cfg_insts] regs"
    set_multicycle_path 4 -setup -from $qs_cfg_insts
    set_multicycle_path 3 -hold  -from $qs_cfg_insts
} else {
    puts "STEP: no quasi-static config regs matched; multicycle exemption is a no-op"
}
# ===== end of exemption block =====

# No retiming: keep the RTL register structure.
set_db [current_design] .retime false
set_db / .retime_effort_level low

# Generic synthesis at high effort.
set_db syn_generic_effort high ; syn_generic
# syn_map / syn_opt wrapped in catch — for leaf-as-macro steps where the top has only
# macro instances + wires (no own mappable logic), Genus raises SYNTH-27. Safe to skip:
# write_hdl still emits a valid netlist consisting of the macro instances + wiring.
set_db syn_map_effort     high
if {[catch {syn_map} err]} { puts "STEP: syn_map skipped ($err)" }
set_db syn_opt_effort     high
if {[catch {syn_opt} err]} { puts "STEP: syn_opt skipped ($err)" }

# Force ungroup-all-flatten at this level (per user spec: "use flatten at every step").
catch { ungroup -all -flatten }

# Timing, area, power and QoR reports for this step.
# === Reports ===
report_timing                            > $reports_dir/${top_module}_timing.rpt
report_timing -nworst 5 -max_paths 10    > $reports_dir/${top_module}_timing_top5.rpt
report_area                              > $reports_dir/${top_module}_area.rpt
report_area -summary                     > $reports_dir/${top_module}_area_summary.rpt
report_area -depth 3                     > $reports_dir/${top_module}_area_hier.rpt
report_area -depth 100                   > $reports_dir/${top_module}_area_full_hier.rpt
report_power                             > $reports_dir/${top_module}_power.rpt
report_power -by_hierarchy -levels 6     > $reports_dir/${top_module}_power_by_hier.rpt
report_qor                               > $reports_dir/${top_module}_qor.rpt

# === Cell breakdown (where overhead lives by lib_cell + func type) ===
catch { report_power -by_libcell        > $reports_dir/${top_module}_power_by_libcell.rpt }
catch { report_power -by_func_type      > $reports_dir/${top_module}_power_by_functype.rpt }
catch { report_area  -hierarchical_cells > $reports_dir/${top_module}_area_by_cells.rpt   }

# SRAM macro count (matches existing flow)
set sram_area 0.0
set n_sram 0
foreach c [get_db insts -if {.lib_cell.is_macro == true}] {
    set a [get_db $c .area]
    if {$a ne ""} {
        set sram_area [expr {$sram_area + $a}]
        incr n_sram
    }
}
puts "REPORT_SRAM_ONLY: n=$n_sram total_area_um2=$sram_area"

# ICG count (catches CKLHQD* or CKLNQD* both)
set n_icg [llength [get_db insts -if {.lib_cell.name =~ "CKL*"}]]
puts "REPORT_ICG_COUNT: n=$n_icg"

# Write outputs. mapped.v module name == $elaborated_top (mangled if
# elaborate -parameters was used); run.sh's perl-rename consults the
# elaborated_top.txt sentinel to rewrite it to ${top_module}_impl.
write_hdl                                > $outputs_dir/${top_module}.mapped.v
write_sdc -view SS.setup_view            > $outputs_dir/${top_module}.mapped.sdc

# === ILM producer side (block level): write_db first as an archive (generate_ilm destructively prunes the design) ===
if {[info exists ::env(ILM_GEN)] && $::env(ILM_GEN) eq "1"} {
    file mkdir $outputs_dir/ilm
    catch { write_db $outputs_dir/${top_module}.genus.db }
    puts "STEP: ILM preview begin"
    catch { generate_ilm -preview }
    puts "STEP: ILM preview end"
    generate_ilm -basename $outputs_dir/ilm/${top_module}
    puts "STEP: ILM generated -basename $outputs_dir/ilm/${top_module}"
}

# Final banner and exit.
puts "=== Done: ${step_name} step (${top_module}, clk=${clk_period_ns}ns, unc=${clk_uncertainty_ns}ns) ==="
quit
