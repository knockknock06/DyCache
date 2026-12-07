package dycachebf16

import chisel3._
import org.chipsalliance.cde.config.{Config, Parameters}
import freechips.rocketchip.diplomacy.LazyModule
import freechips.rocketchip.tile.BuildRoCC
import gemmini._

// The Focus template has separate 64/256/256-KiB input/weight/output budgets.
// Gemmini has one shared scratchpad. Round physical storage to a power of two;
// the workload must restrict input/weight occupancy to those logical budgets.
object FocusBF16Config {
  import gemmini.Arithmetic.FloatArithmetic._
  val config: GemminiArrayConfig[gemmini.Float, gemmini.Float, gemmini.Float] = GemminiFPConfigs.BF16DefaultConfig.copy(
    meshRows = 16, meshColumns = 16,
    dataflow = Dataflow.WS,
    inputType = gemmini.Float(8, 8), weightType = gemmini.Float(8, 8),
    accType = gemmini.Float(8, 24),
    spatialArrayInputType = gemmini.Float(8, 8),
    // Expanded BF16 weights travel as FP32 to match the FP32 partial-sum path.
    spatialArrayWeightType = gemmini.Float(8, 24),
    spatialArrayOutputType = gemmini.Float(8, 24),
    sp_capacity = CapacityInKilobytes(512),
    acc_capacity = CapacityInKilobytes(256),
    tile_latency = 0,
    mvin_scale_args = None, mvin_scale_acc_args = None,
    acc_scale_args = None,
    has_nonlinear_activations = false, has_max_pool = false,
    has_training_convs = false, has_normalizations = false,
    has_loop_conv = false,
    headerFileName = "gemmini_params.h"
  )
}
class WithFocusBF16 extends Config((site, here, up) => {
  case BuildRoCC => Seq((p: Parameters) => {
    implicit val q: Parameters = p
    LazyModule(new Gemmini(FocusBF16Config.config))
  })
})
class FocusBF16RocketConfig extends Config(new WithFocusBF16 ++ new chipyard.GemminiRocketConfig)
