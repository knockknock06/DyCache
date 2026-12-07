# TSMC N28 MMMC for tessera P0 synth — C5 macro lib included.
#
# Forked from Phase 2c tsmcn28_mmmc.tcl. Difference: SRAM macro lib path
# swapped from D1 (regsp 16384×64) to C5 (uhdsp 2048×128).

# PDK root comes from the environment (no hard-coded site paths).
if {![info exists ::env(N28_PDK_ROOT)]} { error "Set N28_PDK_ROOT to the licensed N28 PDK directory" }
set ws128_pdk [file normalize $::env(N28_PDK_ROOT)]

# Defaults for variables the calling synthesis script may pre-set.
if {![info exists constraint_mode_name]} {
    set constraint_mode_name my_constraint_mode
}

if {![info exists tsmcn28_ref_root]} {
    set tsmcn28_ref_root "$ws128_pdk/cadence_ref"
}

if {![info exists tsmcn28_stdcell_root]} {
    set tsmcn28_stdcell_root "$ws128_pdk/installed/standard_cell/TSMCHOME"
}

if {![info exists tsmcn28_route_style]} {
    set tsmcn28_route_style "HVH"
}

# Unified-memory SRAM macros (full d127 io128 family; 32…1024×128 = L1, 8192×128 = shared L2) — replaced the old macros on 2026-07-18
set d127 "$ws128_pdk/installed/memory/compilers/tsn28hpcpd127spsram_20120200_180a"
set sram_32   "$d127/ts1n28hpcphvtb32x128m4swbaso_180a"
set sram_64   "$d127/ts1n28hpcphvtb64x128m4swbaso_180a"
set sram_128  "$d127/ts1n28hpcphvtb128x128m4swbaso_180a"
set sram_256  "$d127/ts1n28hpcphvtb256x128m4swbaso_180a"
set sram_512  "$d127/ts1n28hpcphvtb512x128m4swbaso_180a"
set sram_1024 "$d127/ts1n28hpcphvtb1024x128m4swbaso_180a"
set sram_8192 "$d127/ts1n28hpcphvtb8192x128m4swbaso_180a"

# Technology LEF for the selected routing style.
set tsmcn28_tech_lef [file join $tsmcn28_ref_root apr_tlef $tsmcn28_route_style tsmcn28_10lm5X2Y2RRDL.tlef]

# Slow-slow (setup) corner: std-cell NLDM libs (RVT/HVT/LVT) + all SRAM macro libs.
set tsmcn28_ss_libs [list \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140_180a tcbn28hpcplusbwp30p140ssg0p72v125c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140hvt_180a tcbn28hpcplusbwp30p140hvtssg0p72v125c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140lvt_180a tcbn28hpcplusbwp30p140lvtssg0p72v125c.lib] \
    [file join $sram_32   NLDM ts1n28hpcphvtb32x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_64   NLDM ts1n28hpcphvtb64x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_128  NLDM ts1n28hpcphvtb128x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_256  NLDM ts1n28hpcphvtb256x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_512  NLDM ts1n28hpcphvtb512x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_1024 NLDM ts1n28hpcphvtb1024x128m4swbaso_180a_ssg0p9v125c.lib] \
    [file join $sram_8192 NLDM ts1n28hpcphvtb8192x128m4swbaso_180a_ssg0p9v125c.lib] \
]

# Fast-fast (hold) corner libs.
set tsmcn28_ff_libs [list \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140_180a tcbn28hpcplusbwp30p140ffg0p88vm40c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140hvt_180a tcbn28hpcplusbwp30p140hvtffg0p88vm40c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140lvt_180a tcbn28hpcplusbwp30p140lvtffg0p88vm40c.lib] \
    [file join $sram_32   NLDM ts1n28hpcphvtb32x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_64   NLDM ts1n28hpcphvtb64x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_128  NLDM ts1n28hpcphvtb128x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_256  NLDM ts1n28hpcphvtb256x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_512  NLDM ts1n28hpcphvtb512x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_1024 NLDM ts1n28hpcphvtb1024x128m4swbaso_180a_ffg0p99vm40c.lib] \
    [file join $sram_8192 NLDM ts1n28hpcphvtb8192x128m4swbaso_180a_ffg0p99vm40c.lib] \
]

# Typical corner libs (extra hold view).
set tsmcn28_tt_libs [list \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140_180a tcbn28hpcplusbwp30p140tt0p8v25c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140hvt_180a tcbn28hpcplusbwp30p140hvttt0p8v25c.lib] \
    [file join $tsmcn28_stdcell_root digital Front_End timing_power_noise NLDM tcbn28hpcplusbwp30p140lvt_180a tcbn28hpcplusbwp30p140lvttt0p8v25c.lib] \
    [file join $sram_32   NLDM ts1n28hpcphvtb32x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_64   NLDM ts1n28hpcphvtb64x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_128  NLDM ts1n28hpcphvtb128x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_256  NLDM ts1n28hpcphvtb256x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_512  NLDM ts1n28hpcphvtb512x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_1024 NLDM ts1n28hpcphvtb1024x128m4swbaso_180a_tt0p9v25c.lib] \
    [file join $sram_8192 NLDM ts1n28hpcphvtb8192x128m4swbaso_180a_tt0p9v25c.lib] \
]

# QRC parasitic tech files per corner.
set tsmcn28_setup_qrc [file join $tsmcn28_ref_root qrc cln28hpcplus_1p10m_5x2y2r rcworst qrcTechFile]
set tsmcn28_hold_qrc  [file join $tsmcn28_ref_root qrc cln28hpcplus_1p10m_5x2y2r rcbest qrcTechFile]
set tsmcn28_tt_qrc    [file join $tsmcn28_ref_root qrc cln28hpcplus_1p10m_5x2y2r typical qrcTechFile]

# Physical LEFs: tech LEF + std cells + SRAM macros.
set tsmcn28_lefs [list \
    $tsmcn28_tech_lef \
    [file join $tsmcn28_stdcell_root digital Back_End lef tcbn28hpcplusbwp30p140_110a lef tcbn28hpcplusbwp30p140.lef] \
    [file join $tsmcn28_stdcell_root digital Back_End lef tcbn28hpcplusbwp30p140hvt_110a lef tcbn28hpcplusbwp30p140hvt.lef] \
    [file join $tsmcn28_stdcell_root digital Back_End lef tcbn28hpcplusbwp30p140lvt_110a lef tcbn28hpcplusbwp30p140lvt.lef] \
    [file join $sram_32   LEF ts1n28hpcphvtb32x128m4swbaso_180a.lef] \
    [file join $sram_64   LEF ts1n28hpcphvtb64x128m4swbaso_180a.lef] \
    [file join $sram_128  LEF ts1n28hpcphvtb128x128m4swbaso_180a.lef] \
    [file join $sram_256  LEF ts1n28hpcphvtb256x128m4swbaso_180a.lef] \
    [file join $sram_512  LEF ts1n28hpcphvtb512x128m4swbaso_180a.lef] \
    [file join $sram_1024 LEF ts1n28hpcphvtb1024x128m4swbaso_180a.lef] \
    [file join $sram_8192 LEF ts1n28hpcphvtb8192x128m4swbaso_180a.lef] \
]

# Fail early if any MMMC input file is missing.
foreach required_file [concat $tsmcn28_ss_libs $tsmcn28_ff_libs $tsmcn28_tt_libs $tsmcn28_lefs [list $tsmcn28_setup_qrc $tsmcn28_hold_qrc $tsmcn28_tt_qrc]] {
    if {![file exists $required_file]} {
        error "Missing MMMC input file: $required_file"
    }
}

# SS setup view.
create_library_set -name SS.setup_set -timing $tsmcn28_ss_libs
create_timing_condition -name SS.setup_cond -library_sets [list SS.setup_set]
create_rc_corner -name SS.setup_rc -temperature 125.0 -qrc_tech $tsmcn28_setup_qrc
create_delay_corner -name SS.setup_delay -timing_condition SS.setup_cond -rc_corner SS.setup_rc
create_analysis_view -name SS.setup_view -delay_corner SS.setup_delay -constraint_mode $constraint_mode_name

# FF hold view.
create_library_set -name FF.hold_set -timing $tsmcn28_ff_libs
create_timing_condition -name FF.hold_cond -library_sets [list FF.hold_set]
create_rc_corner -name FF.hold_rc -temperature -40.0 -qrc_tech $tsmcn28_hold_qrc
create_delay_corner -name FF.hold_delay -timing_condition FF.hold_cond -rc_corner FF.hold_rc
create_analysis_view -name FF.hold_view -delay_corner FF.hold_delay -constraint_mode $constraint_mode_name

# TT extra hold view.
create_library_set -name TT.extra_set -timing $tsmcn28_tt_libs
create_timing_condition -name TT.extra_cond -library_sets [list TT.extra_set]
create_rc_corner -name TT.extra_rc -temperature 25.0 -qrc_tech $tsmcn28_tt_qrc
create_delay_corner -name TT.extra_delay -timing_condition TT.extra_cond -rc_corner TT.extra_rc
create_analysis_view -name TT.extra_view -delay_corner TT.extra_delay -constraint_mode $constraint_mode_name

# Activate the views: setup at SS, hold at FF and TT.
set_analysis_view -setup {SS.setup_view} -hold {FF.hold_view TT.extra_view}
