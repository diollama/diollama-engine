package chipyard

import org.chipsalliance.cde.config.Config
import freechips.rocketchip.subsystem.{InSubsystem, RocketTileAttachParams, TilesLocated}

// BaseTile publishes core.bootFreqHz in the CPU node, independently of
// the clock sink. This synchronous tile takes its actual clock from sbus.
class WithRocketBootFrequency extends Config((site, here, up) => {
  case TilesLocated(InSubsystem) => up(TilesLocated(InSubsystem), site).map {
    case tp: RocketTileAttachParams =>
      val tile = tp.tileParams
      tp.copy(tileParams = tile.copy(core = tile.core.copy(bootFreqHz = 1000000000)))
    case other => other
  }
})

class SocmGemminiCalib1GHzConfig extends Config(
  new WithRocketBootFrequency ++
  new chipyard.config.WithTileFrequency(1000) ++
  new chipyard.config.WithSystemBusFrequency(1000) ++
  new chipyard.config.WithMemoryBusFrequency(1000) ++
  new chipyard.config.WithPeripheryBusFrequency(1000) ++
  new gemmini.GemminiCustomConfig ++
  new freechips.rocketchip.subsystem.WithNBigCores(1) ++
  new chipyard.config.WithSystemBusWidth(gemmini.GemminiCustomConfigs.customConfig.dma_buswidth) ++
  new chipyard.config.AbstractConfig)
