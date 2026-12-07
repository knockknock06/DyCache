# VCS compile flags, testbench top and RTL location.
VCS_FLAGS = -full64 -sverilog -timescale=1ns/1ps -error=PCWM -error=IWNF
TB_TOP    = tb_vpu128
RTL_DIR   = ..
# Default: compile and simulate.
all: run
# Compile RTL (via filelist.f) + testbench into simv.
simv: $(TB_TOP).sv $(RTL_DIR)/vpu128.sv $(RTL_DIR)/vpu_lut_pkg.sv
	vcs $(VCS_FLAGS) -f $(RTL_DIR)/filelist.f $(TB_TOP).sv -top $(TB_TOP) -o simv -l compile.log
# Run and print the PASS/FAIL/TIMEOUT line from the log.
run: simv
	./simv -l sim.log
	@grep -E '\*\*\* (PASS|FAIL) \*\*\*|TIMEOUT' sim.log || echo 'NO RESULT'
# Remove build and simulation outputs.
clean:
	rm -rf simv simv.daidir csrc *.log *.vpd *.fsdb ucli.key DVEfiles
.PHONY: all run clean
