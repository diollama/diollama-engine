# Gemmini timing calibration against RTL

The SoCmulator Gemmini model (`simulator/npu`) is a transaction-level timing
model. This directory holds the RTL reference it is calibrated against, the
comparison tool, and the calibration result.

## Reference

| Item | Value |
|---|---|
| RTL | Gemmini `185293e` (`reference/gemmini-aisa-aisa-customizations`), target config `GemminiCustomConfigs.customConfig` = `baselineInferenceConfig` |
| SoC | chipyard 1.10 (`reference/chipyard-aisa-aisa-customizations`), `SocmGemminiCalibConfig` = `GemminiCustomConfig ++ WithNBigCores(1) ++ WithSystemBusWidth(dma_buswidth) ++ AbstractConfig` |
| Simulator | Verilator 5.046, single thread; DRAMSim2 DDR3 (`DDR3_micron_64M_8B_x4_sg15`), core and uncore at 500 MHz |
| Binaries | `make RTL=1` in `workloads/gemmini-tests` (riscv-tests HTIF runtime, same sources and `-O2` flags as the gem5 `BAREMETAL=1` builds) |
| Counter | `rdcycle` on the Rocket core, as printed by each test |

`rtl-reference.tsv` lists every cycle count each test printed (`test`, `metric`,
`cycles`). Metric names:

- `gemmini_*`, `*_cycles` after "Starting gemmini ...": the Gemmini region of a
  bareMetalC test (issue of the first command to the end of the final fence, as
  the upstream test measures it). These are gated.
- `cpu_*`: the test's CPU-only reference loop. Not gated; used to judge how
  closely the gem5 core matches Rocket.
- `calib_micro` rows: directed patterns from `../calib_micro.c`, each the second
  of two runs, issue to fence end. Points limited by CPU issue (`configex_*`,
  `*_1`) are diagnostics and not gated.

Tests that print no cycle count (`mvin_mvout`, `mvin_mvout_acc`, `matmul_ws`,
`matmul_os`, `global_average`, `matrix_add`) have no Gemmini region to compare;
their commands are covered by the `calib_micro` patterns.

## Calibration and held-out sets

- Calibration: `tiled_matmul_ws`, `tiled_matmul_os`, `tiled_matmul_ws_At`,
  `tiled_matmul_ws_perf`, `conv`, `conv_rect`, `conv_first_layer`,
  `conv_with_pool`, `conv_dw`, `resadd`, and `calib_micro`.
- Held out (never used to change the model): `tiled_matmul_ws_Bt`,
  `tiled_matmul_ws_full_C`, `tiled_matmul_ws_low_D`,
  `conv_with_kernel_dilation`, `resadd_stride`, `conv_perf`, `padded`,
  `raw_hazard`, `mvin_scale`.

Acceptance: every gated calibration metric within +-5% of RTL. Held-out errors
are reported, not gated.

## Reproducing

```sh
# RTL reference (host, Verilator): see .omo/rtl for the chipyard copy and env.sh
python3 -I compare.py --emit-reference <dir of <test>.log>  > rtl-reference.tsv

# gem5 (container socm-gem5-dev), per test:
gem5/build/RISCV/gem5.opt -re --outdir=<dir>/<test> configs/soc/riscv_gemmini_se.py \
    --bare-metal --caches --clock 500MHz --iocache-latency 1 <core flags> <elf>
python3 -I compare.py rtl-reference.tsv <dir>     # exit 1 if a gated metric is out
```

## Result

Filled in after the final calibration run.
