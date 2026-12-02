# Gemmini timing calibration against RTL

The DioLlama Gemmini model (`simulator/npu`) is a transaction-level timing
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

# gem5 (container diollama-gem5-dev), per test:
gem5/build/RISCV/gem5.opt -re --outdir=<dir>/<test> configs/soc/riscv_gemmini_se.py \
    --bare-metal --caches --clock 500MHz --iocache-latency 1 <core flags> <elf>
python3 -I compare.py rtl-reference.tsv <dir>     # exit 1 if a gated metric is out
```

## Result

**26 of 28 gated rows within +-5% of RTL.** Misses: `resadd` (-10.9%) and
`tiled_matmul_ws_At` (-5.6%, 10 cycles outside the band). Full comparator output:
`compare-final.txt`. gem5 flags: `--bare-metal --caches --clock 500MHz
--iocache-latency 1 --rocket`; tiled tests built with `QUIET_TILED=1`.

Functional results on the calibrated model (ce3fd8a): unit tests 7/7 under clang
ASan/UBSan and GCC -Werror; bareMetalC 44/44 baremetal, 44/44 SE, 44/44 Linux FS
(`.omo/inv/run-fs-group.sh`, four groups of 11 from the boot checkpoint).

### Gated rows (RTL / gem5 cycles)

| Test | Metric | RTL | gem5 | Error |
|---|---|---:|---:|---:|
| tiled_matmul_ws | Gemmini region | 2,399 | 2,306 | -3.9% |
| tiled_matmul_os | Gemmini region | 3,800 | 3,936 | +3.6% |
| tiled_matmul_ws_At | Gemmini region | 1,536 | 1,450 | **-5.6%** |
| tiled_matmul_ws_perf | Gemmini region | 37,880 | 38,483 | +1.6% |
| conv | Gemmini region | 14,097 | 14,538 | +3.1% |
| conv_rect | Gemmini region | 51,919 | 49,508 | -4.6% |
| conv_first_layer | Gemmini region | 8,309 | 8,549 | +2.9% |
| conv_with_pool | Gemmini region | 14,291 | 14,746 | +3.2% |
| conv_dw | Gemmini region | 75,770 | 74,355 | -1.9% |
| resadd | Gemmini region | 755 | 673 | **-10.9%** |

`calib_micro`, n = 4 / 16 / 32 (all 18 gated points pass; n=1 and `configex` are
diagnostic):

| Pattern | n=1 | n=4 | n=16 | n=32 |
|---|---:|---:|---:|---:|
| mvin | 67 / 64 | 103 / 101 | 314 / 305 | 595 / 579 |
| mvout | 49 / 50 | 99 / 98 | 292 / 290 | 548 / 546 |
| mvin_acc | 103 / 101 | 296 / 293 | 1065 / 1061 | 2106 / 2101 |
| mvout_acc | 68 / 69 | 144 / 144 | 453 / 453 | 873 / 878 |
| ws_compute | 99 / 96 | 195 / 192 | 579 / 576 | 1091 / 1088 |
| ws_accumulate | 84 / 84 | 132 / 132 | 324 / 324 | 580 / 580 |
| configex | 15 / 17 | 36 / 41 | 90 / 84 | 142 / 148 |

### Held out (not used to change the model)

| Test | RTL | gem5 | Error |
|---|---:|---:|---:|
| conv_with_kernel_dilation | 24,813 | 24,809 | -0.0% |
| tiled_matmul_ws_low_D | 1,618 | 1,537 | -5.0% |
| tiled_matmul_ws_full_C | 1,399 | 1,309 | -6.4% |
| conv_perf | 2,178,780 | 1,969,193 | -9.6% |
| resadd_stride | 961 | 836 | -13.0% |
| tiled_matmul_ws_Bt | 1,778 | 1,527 | -14.1% |

CPU-only reference loops (core match, not gated): -0.2% to -0.4% for the tiled
matmul loops, +8.1% for the transposed ones, -15% to -23% for the conv loops.

### Method

Each change is a mechanism read from the RTL and checked against an RTL
measurement (directed patterns, Verilator signal taps, Rocket commit traces), not
a constant fitted to one row. Per-round detail with RTL file:line references and
the controls that were tried and rejected: `rounds/t2.md` .. `rounds/t2g.md`.

| Area | Mechanism | RTL source |
|---|---|---|
| DMA read | Gets with 16 source IDs held to the last D beat; broadcast and pixel-repeat writes | `DMA.scala:73-95,290-296`, `XactTracker.scala:69-83`, `BeatMerger.scala` |
| DMA write | credit released at local read dispatch; 5-entry metadata queue; masked Puts direct to the LLC when no upstream owner, else the coherent proxy | `StoreController.scala:141-194`, `Scratchpad.scala:248-255,444-700`, `DMA.scala:400-584` |
| Shared bus | A beats round-robin with locked multi-beat Puts; acks and read data share D | `Scratchpad.scala:197-202`, rocket-chip `tilelink/Arbiter.scala:87-114` |
| Execute | mesh-op counting, standalone vs overlapped PRELOAD, same-bank read conflicts, DMA write priority on single-port SPAD banks, 37-cycle result tail (measured) | `MeshWithDelays.scala:48-56`, `ExecuteController.scala:212-621`, `Scratchpad.scala:137-165,520-547` |
| ACC | two-port ACC with read-modify-write bank reservation; 8-stage scale; finite mvin scaler | `AccumulatorMem.scala:137-147,326-335`, `AccumulatorScale.scala:98-139`, `Configs.scala:44-45,148` |
| Loops | two contexts, independent-load lookahead, one RS allocation per edge, bank-local store hazards | `LoopMatmul.scala:808-870`, `LoopConv.scala:1212-1267`, `ReservationStation.scala:237-431` |
| Ingress | registered queues before the RS (6 edges raw, 4 conv, 3 matmul) | `Controller.scala:131-168` |
| Host core | `--rocket`: single-issue Minor; RoCC without serialization, 2-entry posted queue, busy-fence interlock; wrong-stream I$ refill detached on redirect | rocket-chip `RocketCore.scala:63-66,293,932`, `LazyRoCC.scala`, `Frontend.scala:86,139-211` |
| Host memory | 16 KiB 4-way L1s, 512 KiB L2, 16-byte bus without header beat | `SocmGemminiCalibConfig.dts`, rocket-chip `tilelink/Xbar.scala:388-413` |

Timing parameters (`GemminiTiming`, `GemminiRocc.py`): clock 500 MHz; RS 8/16/4
(`Configs.scala:52-55`); 16 transaction IDs per stream (`Configs.scala:63`); LD/ST
command trackers 2/2 (`LoadController.scala:84`, `StoreController.scala:141`);
CONFIG 1 edge (`LoadController.scala:143-149`); EX tags 5, minimum rows 4
(`MeshWithDelays.scala:48-56`, `ExecuteController.scala:285-301`); SP read delay 4
(`GemminiConfigs.scala:42`); ACC scale 8 (`Configs.scala:148`); host hit floor 12
edges (RTL DMA counter measurement, round t2b).

### Residuals

- **resadd -10.9%.** Load completions drift irregularly against RTL (41 clocks early
  on the first load, 1 on the third, 64 on the sixth), so no fixed latency explains
  it. Under scaling, RTL writer occupancy is 2,007 ID-cycles vs 648 in the model:
  the RTL's InclusiveCache L2 (MSHR, directory and SourceD contention between the
  reader and writer) is not reproduced by gem5's classic cache.
- **tiled_matmul_ws_At -5.6%.** The first weight tile issues the same 23 Gets and 52
  beats in both; RTL launches them at clocks 10-38 vs 4-31 and receives the last
  beat at 104 vs 67. The gap is memory-return timing, not a command-start cost; the
  same L2 difference is the likely cause.
- **L2 follow-up (rounds t2f, t2g).** RTL taps on the InclusiveCache: in the
  scaled resadd probe 1,507 of the 2,007 writer ID-cycles fall between the L2
  accepting a Put and SourceD granting it (grant to ack: 101); in WS At, RTL serves
  21 beats of the next load before the first load's 52 beats finish. Fewer gem5 L2
  MSHRs change neither row. A coupled SourceD-arbitration model (MSHR priority plus
  directory-write-queue backpressure) replayed with recorded requests matches all
  602 accelerator grants and 418 reader-ID pops cycle for cycle, but in the live
  guest run it moves resadd to 872 and At to 1,440, both worse, because the classic
  cache's ownerless hits and the separate local-write schedule do not compose with
  it. It was not kept. Closing these rows needs a cycle-level InclusiveCache in
  place of gem5's classic L2, not a parameter.
- **Held out:** the transposed and stride variants (`_Bt` -14.1%,
  `resadd_stride` -13.0%) are fast for the same reasons, and `_Bt`'s instruction
  expansion was not traced on RTL. `conv_perf` -9.6% is a long run whose error
  accumulates from the conv inter-burst scheduling, which is approximate.
- **Core:** CPU-only conv loops run 15-23% faster than Rocket; Minor's FU and
  bypass timing is not Rocket's. Gemmini regions are gated, the CPU loops are not.
