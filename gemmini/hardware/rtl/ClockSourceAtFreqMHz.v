
module ClockSourceAtFreqMHz #(parameter PERIOD="") (
    input power,
    input gate,
    output clk);
  timeunit 1ns/1fs;
  reg clk_i = 1'b0;
  realtime next_edge = PERIOD / 2.0;
  always begin
    #(next_edge - $realtime) clk_i = ~clk_i & (power & ~gate);
    next_edge = next_edge + PERIOD / 2.0;
  end
  assign clk = clk_i;
endmodule