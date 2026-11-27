# Gemmini T2c: quiet windows, fixed Rocket-shaped Minor

**Acceptance not met. 22/28 accelerator-gated rows pass, up from 19/28 on the incoming model with the same quiet tests.** The new passes are `tiled_matmul_ws`, `tiled_matmul_ws_At` and `ws_accumulate_4`. No formerly passing gated row failed. OS, pooled conv, resadd and the three SP store points still miss. `compare.py` exited **1**. It additionally flags three CONFIG_EX diagnostics; the lead's gate excludes these, n=1, CPU, ideal and held-out rows. All 60 RTL reference rows have final gem5 measurements.

## Measurement

Final: `.omo/cal/run-sub.sh t2c-all --rocket`, with `TESTS` set to `calib_micro`, both complete lists in `.omo/rtl/sets.txt`, and `gemmini_counter`. `--bare-metal --caches --clock 500MHz --iocache-latency 1`. The runner now selects `.omo/q-BAREMETAL` for `tiled_*`, the extended micro ELF for `calib_micro`, `.omo/all-bm` otherwise. No change to CPU shape, measurement boundary, comparator, RTL or decoder. Ground truth is the regenerated `workloads/gemmini-tests/calibration/rtl-reference.tsv`, including both long held-out convolutions. In particular, `mvout_4` is **99**, not the older 97: 104 misses by 5.05%. No rounding before gating.

`compare.txt` is the unmodified comparator output; `.omo/cal/t2c-all/<test>/` contains the final simulator outputs, stats and configurations. `before-after.tsv` aligns all incoming and final results to the same reference (incoming: `.omo/cal/q-rocket` for tiled tests, `.omo/cal/t2b-final` otherwise).

## Mechanisms and independent evidence

1. **A local DMA write wins the single-port SPAD bank.** `Configs.scala:29–45` selects four single-ported SP banks, but two-port ACC. `Scratchpad.scala:137–165,520–547` prevents reads on a bank's write edge. Previously EX reserved an aggregate number of cycles at pass start; a DMA return arriving after that decision could never stall it. `GemminiDevice::reserve_local_writes` now publishes write-bank edges, including broadcast/block offsets and the reversed, half-bounded pixel addresses from `PixelRepeater.scala:44–85`. `mesh_edge` advances the A/B/D row counters on each edge: same-bank priority and at-most-one-row lead from `ExecuteController.scala:316–359`, real versus padded SRAM requests from `:424–439`. Other banks still operate. EX transpose input comes from the following compute on a fused pass; a standalone multiply does not reread that operand (`:123–161,584–621`). The functional tile arithmetic was not changed. This is an input-port model, not a new simulation of every PE or every SRAM use.

   On the revision just before live bank arbitration (`t2c-r1`), WS / At / perf were **2,101 / 1,370 / 36,398**. With arbitration: **2,293 / 1,565 / 38,824**, against **2,399 / 1,536 / 37,880**. The bank-only native regression issues identical commands against disjoint rows, moving only the concurrent 16-row zero write one bank away: same bank delays compute issue by **exactly 16 clocks**. Previous timing oracles unchanged.
2. **EX result tail measured at the controller, not fitted to `rdcycle`.** `tap.cc` is a scratch simulation main linked to the existing Verilated `VTestDriver__ALL.a`, not an RTL modification. It samples `about_to_fire_all_rows` (`ExecuteController.scala:405–409,635–680`) and `io.completed.valid` (`:970–988`). On the terminal multiply of all 16 WS bursts (both warmup and measured runs, two patterns × four sizes), the compute ROB completion is one clock after the last input; the last valid output tag completes **38 device clocks** after the last input. Example from `micro-tap.log`: last input 2,224,509, early completion 2,224,511, final completion 2,224,585, **two harness sample intervals per 500 MHz device clock**. `MeshWithDelays.scala:196–235` aligns output valid/last with tag ID. The model already charges the last occupied input cycle, so its **post-interval tail is 37**, not 38 or the old estimate of 39. No evidence of a changed WS steady-state slope. This measures the ordinary terminal WS pass; it does not establish that OS flush or arbitrary ACC-input passes have identical end-to-end latency.
3. **Kept the concurrent narrow-scaler change after isolating it.** `BeatMerger.scala:44–69,106–132`, `VectorScalarMultiplier.scala:65–77,100–138,158–179`, `Configs.scala:73–107` and `DMA.scala:85–96` connect finite input/three reorder entries/four pipelined lanes to D-channel ready and last-beat ID release. The model schedules the next input and limits D return progress when the scalar path cannot drain. `resadd-scale.log` and `../calib-t2b/resadd-{rtl,model}.log` are the same separate probe. In warmed rep 1, scale 1→2 changes reader ID occupancy **4,387→7,049** on RTL, **3,726→3,647** on the incoming model, **3,726→6,550** with the scaler change alone. Rep 2 RTL delta is **2,673**. Application gain is only six cycles (669→675); this fix corrects the counter direction, not the whole application. The model sequences vector lane service; it does not simulate every per-lane round-robin arbitration.
4. **Padding is metadata, not an ACC read.** `StoreController.scala:123–130,155–182` generates a garbage address for padded pool taps and asserts store-enable only on the last tap. `Scratchpad.scala:248–286,600–625` sends garbage through norm/scale/issue metadata without using `AccumulatorScale`. Charge the three queue crossings instead of the ACC scale latency for these taps. Preserve order, number of taps and written bytes. Other stages are still collapsed; no separate fitted “pool factor.”

## Timing provenance

Scala lines refer to pinned Gemmini `185293e`, unless another component is named. `CustomConfigs.scala:16–18,53` selects baseline inference.

| Setting | Effective value | Origin / limitation |
|---|---|---|
| Clock; array; row widths | 500 MHz; 16×16; int8 / int32 | Verilator boot log; `Configs.scala:23–37` |
| Banks | 4 SP, 2 ACC; 4096 / 512 rows per bank | `Configs.scala:36–45`; 256 / 64 KiB; bridge `gemminiDefaultConfig` |
| Reservation station LD/EX/ST; generated allocations | 8/16/4; ≤1 per edge | `Configs.scala:52–55`, `ReservationStation.scala:309–343`; lookahead is not a cycle-exact unroller |
| Raw / conv-generated / matmul-generated ingress floor | 6 / 4 / 3 edges | `Controller.scala:131,145,155,162`; `LoopConv.scala:1212`, `LoopMatmul.scala:808`; RS and controller arrival overlap contention |
| Controller CONFIG; serial | 1 edge; false | `LoadController.scala:143–149`, `ExecuteController.scala:541–581`; serial is software ordering mode |
| Independent DMA IDs / aggregate host slots | 16 each / 32 | `Configs.scala:63`, `DMA.scala:75–96,390–401` |
| Load / store command trackers | 2 / 2 | `LoadController.scala:84`, `StoreController.scala:141`: 16/DIM + 1 |
| DMA bus / max packet | 16 B / 64 B | `Configs.scala:63–67`, `DMA.scala:178–213,419–465`; host carries useful bytes, model tracks TL envelopes |
| Mesh tags / minimum WS input / post-pass tail | 5 / 4 rows / 37 cycles | `MeshWithDelays.scala:48–56`, `ExecuteController.scala:285–301`; measured 38 edge-to-edge above |
| SP read delay / ACC store scale / issue metadata | 4 / 8 cycles / 5 entries | `GemminiConfigs.scala:42`, `Configs.scala:148`, `Scratchpad.scala:248–255,496,600–625` |
| Narrow mvin scaling | 1 input register, 3 tags, 4 lanes; 4 multiply stages | `VectorScalarMultiplier.scala:35–45,65–77,100–138,158–179`, `Configs.scala:106`; identity does not need multiply |
| Host response floor | 12 device clocks, cached Rocket configuration | Warm first-beat source occupancy in `../calib-t2/dma-counters-rtl.log` and isolated Put sweep below. Lower bound, not a miss penalty |
| Host core / caches | Fixed scalar Minor; 16 KiB × 4 L1s, 512 KiB × 8 L2, 16 B shared bus, 1 KiB coherent write proxy, separate coherent read port | Round-2 decision; Rocket `RocketCore.scala:63–66,293,932`; target DTS; Rocket `tilelink/Xbar.scala:388–413`. No proxy in RTL. Classic DDR3-1600 is not the RTL DRAMSim2 controller |

## Residuals and rejected alternatives

* **OS: measured issue-span lower bound.** This is the raw software loop in `gemmini.h:383–507`, not the LOOP_WS generator. In `os-raw.log`, excluding the pre-window FLUSH, the span from the first CONFIG handshake to the final MVOUT handshake (`Controller.scala:131–139`) is **(9,269,443−9,262,313)/2 = 3,565 RTL clocks**. The model acceptance trace (`.omo/cal/t2c-trace/tiled_matmul_os/timing.json`; issue minus queue wait, command IDs 2–160) spans **4,145 clocks**. Both the control and final binary report **zero RS stalls**; the final fence waits **57 clocks**. The recorded host issue span *alone* exceeds **3,990**, the +5% outer-window limit. Eliminating every post-issue mesh/drain cycle cannot pass this recorded run. This is evidence about this host stream and memory hierarchy, not a claim that CPU instruction timing explains every cycle or every possible memory-system change. Rejected shortening OS PRELOAD/flush to cancel host time.
* **SP mvout:** long slope **18 vs 16** cycles/tile. The second 4-tile window is already 104 vs 99 even though the independent short warm probes have almost no device stalls. At n=32, round-2 writer trace showed 39 local stalls and 6,988 writer ID-cycles vs RTL 3 and 6,721. `put-path.c` independently tests 42 warmed single-row combinations, varying byte alignment and width from 1 to 64. Every RTL single packet costs **12 ID-cycles**; split rows cost **24**, including multi-beat envelopes. Both sides agree on envelope bytes. Model charges 12 for single-beat, 13/15 for 2/4-beat packets, because its response floor starts on final submission. This **cannot explain aligned 16-byte SP stores**, nor justify increasing all store latencies. Classic cache fills/writes are line-granular; RTL `inclusivecache/src/SourceD.scala:90–101,204–234` can skip the old-data read for a full write beat. A coherent zero-threshold streaming/no-allocate control (`probe-proxy.py`, `proxy-micro.log`) worsened 4/16/32 to **107/314/602**. Did not keep that or enlarge the write cache to the benchmark working set. A bare cacheable partial WriteReq can lose coherence with a dirty CPU line; no such bypass used.
* **Pool:** ordinary conv is 658 cycles high; the additional pooling cost is **745** model vs **194** RTL. Neither the 1,209-cycle absolute error nor the 551-cycle differential should be assigned entirely to a max unit. Padding bypass alone is insufficient. In hardware, dispatch is separate, normalizer bypass has a two-entry data queue (`Normalizer.scala:619–633`), and only tags admitted to `AccumulatorScale` occupy the five issue entries. Model still admits/stalls local reads against a common writer queue. The report does not attribute a measured cycle count to an unmeasured queue.
* **Resadd:** final 675 vs 755. It uses forced A before accumulating B in `LoopMatmul.scala:817–820,889–894`; ACC RMW takes the bank read port (`AccumulatorMem.scala:137–147,326–335`). Warm scale=2 probe: writer occupancy 648 vs RTL 2,008 ID-cycles, although elapsed delta for enabling the input scaler is already 210 vs RTL 201. The single-row Put control above rules out a blanket slow masked-write constant: isolated RTL irregular Puts were *faster*, not slower. Stream contention/coherence, overlap and host setup remain incompletely modeled.
* **Memory-controller control:** a separate run (`t2c-ddr`) used the DRAMSim2 ini's 1.5 ns tCK, single x64 rank of sixteen x4 devices, bank-interleaved mapping and open-page limit in classic MemCtrl. SP store and resadd counts did not change; conv and first-layer worsened to 15,201 and 9,216. Matching DRAM geometry is not equivalent to matching its controller. Rejected as a calibration fix; reverted. No CPU parameter experiment.
* **Diagnostics:** final 16→32 RTL / model slopes are mvin **17.5625 / 16.5**, mvout **16 / 18**, mvin_acc **65.0625 / 64.9375**, mvout_acc **26.25 / 26.5**, ws_compute **32 / 32**, ws_accumulate **16 / 16**. Four of six slopes pass; mvin misses the slope check despite all three gated points passing. CONFIG and n=1 include host issue, fence, startup and cache state; they were not used to fit hardware constants. Held-out `_Bt` remains particularly fast; the target has a WS B-transpose instruction expansion (`TransposePreloadUnroller.scala:32–79`) not reproduced by the functional tile transpose.

## Verification

Final linked build: `build-mesh.log`. `bash .omo/verify-npu.sh` with the added bank test: `CLANG_BUILD=0`, **7/7** clang ASan/UBSan; `GCC_BUILD=0`, **7/7** GCC `-Werror` (`verify.log`). All **27/27** final ELFs emitted `semi:ADP_Stopped_ApplicationExit (code 0)`, including `tiled_matmul_ws`, `conv`, `mvin_mvout_acc`, `gemmini_counter`. Neither native success nor guest exit was treated as a timing pass. No commits.

## Full compare.py output

```text
set   test                         metric                       rtl      gem5    err%
calib calib_micro                  mvin_1                        67        57   -14.9
calib calib_micro                  mvin_4                       103       106     2.9
calib calib_micro                  mvin_16                      314       304    -3.2
calib calib_micro                  mvin_32                      595       568    -4.5
calib calib_micro                  mvout_1                       49        56    14.3
calib calib_micro                  mvout_4                       99       104     5.1  OUT
calib calib_micro                  mvout_16                     292       307     5.1  OUT
calib calib_micro                  mvout_32                     548       595     8.6  OUT
calib calib_micro                  configex_1                    15        23    53.3
calib calib_micro                  configex_4                    36        49    36.1  OUT
calib calib_micro                  configex_16                   90       112    24.4  OUT
calib calib_micro                  configex_32                  142       208    46.5  OUT
calib calib_micro                  ws_compute_1                  99       103     4.0
calib calib_micro                  ws_compute_4                 195       199     2.1
calib calib_micro                  ws_compute_16                579       583     0.7
calib calib_micro                  ws_compute_32               1091      1095     0.4
calib calib_micro                  ws_accumulate_1               84        90     7.1
calib calib_micro                  ws_accumulate_4              132       138     4.5
calib calib_micro                  ws_accumulate_16             324       330     1.9
calib calib_micro                  ws_accumulate_32             580       586     1.0
calib calib_micro                  mvin_acc_1                   103       107     3.9
calib calib_micro                  mvin_acc_4                   296       299     1.0
calib calib_micro                  mvin_acc_16                 1065      1067     0.2
calib calib_micro                  mvout_acc_1                   68        72     5.9
calib calib_micro                  mvout_acc_4                  144       147     2.1
calib calib_micro                  mvout_acc_16                 453       456     0.7
calib calib_micro                  mvin_acc_32                 2106      2106     0.0
calib calib_micro                  mvout_acc_32                 873       880     0.8
calib conv                         cpu_conv                11621187   9635746   -17.1
calib conv                         gemmini_conv               14097     14755     4.7
calib conv_dw                      cpu_conv                 1128767   1079142    -4.4
calib conv_dw                      gemmini_conv               75770     73321    -3.2
calib conv_first_layer             cpu_conv                 2492015   2000433   -19.7
calib conv_first_layer             gemmini_conv                8309      8691     4.6
calib conv_rect                    cpu_conv                18316698  14957098   -18.3
calib conv_rect                    gemmini_conv               51919     52984     2.1
calib conv_with_pool               cpu_conv                11620724   9566632   -17.7
calib conv_with_pool               cpu_pool                  254310    232885    -8.4
calib conv_with_pool               cpu_conv+pool           11875034   9799517   -17.5
calib conv_with_pool               gemmini_conv               14291     15500     8.5  OUT
calib resadd                       gemmini_cycles               755       675   -10.6  OUT
calib tiled_matmul_os              cpu_cycles               3227510   2955003    -8.4
calib tiled_matmul_os              gemmini_cycles              3800      4290    12.9  OUT
calib tiled_matmul_ws              gemmini_cycles              2399      2293    -4.4
calib tiled_matmul_ws              cpu_cycles               3227235   2950925    -8.6
calib tiled_matmul_ws_At           cpu_cycles               1028334   1018280    -1.0
calib tiled_matmul_ws_At           gemmini_cycles              1536      1565     1.9
calib tiled_matmul_ws_perf         gemmini_cycles             37880     38824     2.5
calib tiled_matmul_ws_perf         ideal                      32768     32768     0.0
held  conv_perf                    gemmini_conv             2178780   2012114    -7.6
held  conv_with_kernel_dilation    cpu_conv                67044825  62981561    -6.1
held  conv_with_kernel_dilation    gemmini_conv               24813     25071     1.0
held  resadd_stride                cpu_cycles                133978    140272     4.7
held  resadd_stride                gemmini_cycles               961       868    -9.7
held  tiled_matmul_ws_Bt           cpu_cycles               1027183   1020171    -0.7
held  tiled_matmul_ws_Bt           gemmini_cycles              1778      1507   -15.2
held  tiled_matmul_ws_full_C       cpu_cycles                899479    964283     7.2
held  tiled_matmul_ws_full_C       gemmini_cycles              1399      1408     0.6
held  tiled_matmul_ws_low_D        cpu_cycles                895692    823940    -8.0
held  tiled_matmul_ws_low_D        gemmini_cycles              1618      1540    -4.8
```
