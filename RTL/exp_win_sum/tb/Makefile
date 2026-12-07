# VCS self-checking simulation of exp_win_sum: `make` compiles and runs, then
# greps the PASS/FAIL verdict out of sim.log.
VCS_FLAGS = -full64 -sverilog -timescale=1ns/1ps -error=PCWM -error=IWNF
TB_TOP    = tb_exp_win_sum
RTL_DIR   = ..
all: run
# Compile the RTL filelist plus TB sources into ./simv.
simv: $(TB_TOP).sv exp_win_sum_ref.sv $(RTL_DIR)/exp_win_sum.sv $(RTL_DIR)/exp_lut_pkg.sv
	vcs $(VCS_FLAGS) -f $(RTL_DIR)/filelist.f exp_win_sum_ref.sv $(TB_TOP).sv -top $(TB_TOP) -o simv -l compile.log
# Run the simulation and print the verdict line.
run: simv
	./simv -l sim.log
	@grep -E '\*\*\* (PASS|FAIL) \*\*\*|TIMEOUT' sim.log || echo 'NO RESULT'
# Remove VCS build and simulation artifacts.
clean:
	rm -rf simv simv.daidir csrc *.log *.vpd *.fsdb ucli.key DVEfiles
.PHONY: all run clean
