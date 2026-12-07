#include "verilated.h"
#include "VTestDriver.h"
#include "VTestDriver___024root.h"
#include <iostream>
#include <memory>
#include <cstdlib>

int main(int argc, char** argv) {
    auto context = std::make_unique<VerilatedContext>();
    context->commandArgs(argc, argv);
    auto top = std::make_unique<VTestDriver>(context.get());
    uint64_t evaluations = 0;
    while (!context->gotFinish()) {
        top->eval();
        if (std::getenv("DYCACHE_RTL_DEBUG") && ++evaluations % 200000 == 0) {
            auto r = top->rootp;
            std::cerr << "RTL PC 0x" << std::hex
                << r->TestDriver__DOT__testHarness__DOT__chiptop0__DOT__system__DOT__tile_prci_domain__DOT__element_reset_domain_rockettile__DOT__core__DOT__wb_reg_pc
                << " mepc=0x" << r->TestDriver__DOT__testHarness__DOT__chiptop0__DOT__system__DOT__tile_prci_domain__DOT__element_reset_domain_rockettile__DOT__core__DOT__csr__DOT__reg_mepc
                << " mcause=0x" << r->TestDriver__DOT__testHarness__DOT__chiptop0__DOT__system__DOT__tile_prci_domain__DOT__element_reset_domain_rockettile__DOT__core__DOT__csr__DOT__reg_mcause
                << std::dec << '\n';
        }
        if (!top->eventsPending()) break;
        context->time(top->nextTimeSlot());
    }
    top->final();
    return 0;
}
