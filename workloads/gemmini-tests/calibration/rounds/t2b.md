# Gemmini T2b — full Rocket-shaped run

**Acceptance not met: 18/28 gated rows within ±5%.** All six directed ACC DMA points and depthwise convolution now pass. The remaining ten misses are four directed points and six application regions. All 27 gem5 runs terminated with semihosting code 0, including the four required functional checks. No change to test binaries, timer boundaries, comparator tolerance, decoder or RTL; no commits.

## Measurement and core decision

One shape for the control and final comparisons: `--rocket --bare-metal --caches --clock 500MHz --iocache-latency 1`. In `configs/soc/riscv_gemmini_se.py`, Minor decode input, execute input, issue, commit, memory issue and memory commit widths are one. Rocket `rocket/RocketCore.scala:63–66,293,932` fetches two compressed halfwords, decodes one instruction, and retires one. `rocket/Frontend.scala:36–37,84–86` queues five fetch responses, **not** five gem5 cache lines. Left Minor's cache-line fetch and buffering alone, rather than restricting `fetch2InputBufferSize` to one. Kept generic FU and predictor defaults; this is an in-order scalar proxy, not an implementation of Rocket's bypass, replay or branch timing.

The pure CPU matmul controls on this shape are −8.4% and −8.5%, versus roughly −18% on issue/retire-only Minor. CPU convolution still ranges from −4.4% to −19.7%; the stride-resadd CPU control runs *slower* than RTL. The scalar shape increases the `configex_32` error to +46.5%; that is not a reason to charge a Gemmini CONFIG more or fewer cycles.

The run uses `.omo/cal/run-sub.sh t2b-final --rocket` with `TESTS` set to `calib_micro`, all names from `.omo/rtl/sets.txt`, and `gemmini_counter`. `simout.txt`, `simerr.txt`, `stats.txt`, and `config.ini` are in `.omo/cal/t2b-final/<test>/`. The comparator itself, run against `workloads/gemmini-tests/calibration/rtl-reference.tsv`, exited **1**. `.omo/cal/compare-t2b-final.txt` is its output. `SUB_DONE` means the script finished, not that the gate passed.

## Directed rows: CPU cycles

Each entry is **n=1 / 4 / 16 / 32**, in order. “Control” is the incoming accelerator binary remeasured with the chosen CPU shape, not the earlier default Minor run. Errors are final versus RTL. The n=1 column and all CONFIG points are diagnostics.

| Pattern | RTL | Control | Final gem5 | Final error, % | 16→32 slope RTL / final |
|---|---|---|---|---|---|
| mvin | 50 / 103 / 313 / 595 | 40 / 88 / 308 / 573 | 57 / 106 / 304 / 568 | +14.0 / +2.9 / −2.9 / −4.5 | 17.625 / 16.500 |
| mvout | 49 / 97 / 292 / 548 | 54 / 87 / 299 / 587 | 56 / 104 / 307 / 595 | +14.3 / +7.2 / +5.1 / +8.6 | 16.000 / 18.000 |
| mvin_acc | 103 / 293 / 1065 / 2106 | 90 / 301 / 1174 / 2250 | 107 / 299 / 1067 / 2106 | +3.9 / +2.0 / +0.2 / 0.0 | 65.0625 / 64.9375 |
| mvout_acc | 68 / 144 / 453 / 873 | 62 / 130 / 443 / 866 | 72 / 147 / 456 / 880 | +5.9 / +2.1 / +0.7 / +0.8 | 26.250 / 26.500 |
| ws_compute | 99 / 195 / 579 / 1091 | 99 / 195 / 579 / 1091 | 105 / 201 / 585 / 1097 | +6.1 / +3.1 / +1.0 / +0.5 | 32 / 32 |
| ws_accumulate | 84 / 132 / 324 / 580 | 86 / 134 / 326 / 582 | 92 / 140 / 332 / 588 | +9.5 / +6.1 / +2.5 / +1.4 | 16 / 16 |
| configex | 15 / 36 / 90 / 142 | 12 / 38 / 112 / 208 | 23 / 49 / 112 / 208 | +53.3 / +36.1 / +24.4 / +46.5 | 3.25 / 6 |

**14/18** gated micro points pass. Four of six long slopes pass: SP read slope is −6.4% even though its three individual points pass; SP store slope is +12.5%. The original RTL micro log lacks the two ACC n=32 endpoints; only those endpoints were taken from `../calib-t2/rtl-extended.log` (exit 0). The earlier measured values were not replaced on recompilation.

## Application rows: CPU cycles

G = gated, D = diagnostic, H = held out, not used for selection. This table plus the directed table contains every row of the full comparator, including CPU, combined CPU, and ideal.

| Set | Test | Metric | RTL | Final gem5 | Error |
|---|---|---|---:|---:|---:|
| D | conv | cpu_conv | 11621187 | 9635746 | −17.1% |
| G | conv | gemmini_conv | 14097 | 14770 | +4.8% |
| D | conv_dw | cpu_conv | 1128767 | 1079142 | −4.4% |
| G | conv_dw | gemmini_conv | 75770 | 73323 | −3.2% |
| D | conv_first_layer | cpu_conv | 2492015 | 2000433 | −19.7% |
| G | conv_first_layer | gemmini_conv | 8309 | 8697 | +4.7% |
| D | conv_rect | cpu_conv | 18316698 | 14957098 | −18.3% |
| G | conv_rect | gemmini_conv | 51919 | 52984 | +2.1% |
| D | conv_with_pool | cpu_conv | 11620724 | 9566632 | −17.7% |
| D | conv_with_pool | cpu_pool | 254310 | 232885 | −8.4% |
| D | conv_with_pool | cpu_conv+pool | 11875034 | 9799517 | −17.5% |
| G | conv_with_pool | gemmini_conv | 14291 | 15546 | +8.8% |
| G | resadd | gemmini_cycles | 755 | 669 | −11.4% |
| D | tiled_matmul_os | cpu_cycles | 3226951 | 2954941 | −8.4% |
| G | tiled_matmul_os | gemmini_cycles | 13077 | 18046 | +38.0% |
| G | tiled_matmul_ws | gemmini_cycles | 11670 | 14636 | +25.4% |
| D | tiled_matmul_ws | cpu_cycles | 3226811 | 2950961 | −8.5% |
| D | tiled_matmul_ws_At | cpu_cycles | 1027842 | 1020014 | −0.8% |
| G | tiled_matmul_ws_At | gemmini_cycles | 10850 | 14301 | +31.8% |
| G | tiled_matmul_ws_perf | gemmini_cycles | 44198 | 51104 | +15.6% |
| D | tiled_matmul_ws_perf | ideal | 32768 | 32768 | 0.0% |
| H | resadd_stride | cpu_cycles | 133978 | 140272 | +4.7% |
| H | resadd_stride | gemmini_cycles | 961 | 862 | −10.3% |
| H | tiled_matmul_ws_Bt | cpu_cycles | 1027303 | 1020070 | −0.7% |
| H | tiled_matmul_ws_Bt | gemmini_cycles | 11150 | 14461 | +29.7% |
| H | tiled_matmul_ws_full_C | cpu_cycles | 899323 | 822118 | −8.6% |
| H | tiled_matmul_ws_full_C | gemmini_cycles | 10354 | 13954 | +34.8% |
| H | tiled_matmul_ws_low_D | cpu_cycles | 895695 | 823996 | −8.0% |
| H | tiled_matmul_ws_low_D | gemmini_cycles | 10869 | 14316 | +31.7% |

`conv_rect` comes from its completed, exit-0 RTL run. At report time `conv_with_kernel_dilation` and `conv_perf` had no `RTL_EXIT` or completed Gemmini count. Final gem5: dilation CPU **62,981,561**, Gemmini **25,056**; perf Gemmini **2,012,423**. Errors **unavailable**, not zero. Neither host process was touched. Other suite members with no timing print are functional runs, not synthetic timing rows.

## Mechanisms and controlled experiments

Scala references are to the pinned Gemmini `185293e` unless marked Rocket. `CustomConfigs.scala:16–18,53` selects the default configuration except for training convs.

* **Loop admission and lookahead.** The head previously blocked all configuration for the next loop, and a full execute partition blocked a later independent load. `LoopMatmul.scala:808–846,855–870,1083–1106` and `LoopConv.scala:1212–1232,1243–1267,1490–1514` have two contexts, independent load/EX/store producers, one output grant, and queue-specific utilization. The model now accepts same-unroller second-context setup; it can allocate the oldest independent load when a non-load head cannot allocate. LD order, unpublished range conflicts, configuration barriers, serial mode and the single allocation port are preserved. This is a conservative approximation, not five cycle-exact generator FSMs. WS perf inner time fell **43,720 → 36,231** (RTL 37,887). Rejected lowering mesh cycles per MAC: the measured mesh slopes were already correct.
* **Packed-load WAW versus issue.** `ReservationStation.scala:309–343,409–431` orders earlier same-queue *issue*, not full completion. `LoadController.scala:76–96,124–136,164–170` allows two command tags; `PixelRepeater.scala:44–85` makes adjacent packed input destinations overlap in row addresses. A depthwise trace showed 240 MVINs in the first loop, repeatedly issuing only when the previous load retired. In the otherwise identical coherent-reader experiment, changing same-queue WAW from an **issue** barrier to an ordered **publish** barrier moved DW from **92,703 → 73,323**. The younger command may fetch while older overlapping data are outstanding, but may never overwrite architectural rows out of order. No change to DW arithmetic or packed row contents.
* **ACC read-modify-write.** `Configs.scala:44–45` selects a **two-port** ACC, not the optional sub-banked single-port design. `AccumulatorMem.scala:137–147,326–335` multiplexes the same bank's read address between an accumulating write and a read request. `LoopMatmul.scala:84–86,199–201,817–820,889–894` initializes from A and accumulates B for resadd; `Scratchpad.scala:665–700` acknowledges a local store read at bank acceptance. DMA accumulate now reserves that bank's read edge on local writeback, including broadcast/block offsets; a same-bank store waits while other banks and ordinary writes do not. The shape-control resadd was 596, final 669 vs 755. This is a joint change, **not** an isolated 73-cycle RMW effect. It does not justify a blanket two-cycle charge per accumulator access.
* **Coherent Get, not a private read cache.** `DMA.scala:73–95,130–131,180–213,290–296` defines a non-caching reader, up to 16 live Gets, last-D-beat release. Classic gem5 had sent both directions through a 1 KiB write-allocating IOCache. Added an optional read `DmaPort` into the coherent shared bus; fallback remains the existing port. Reads can receive dirty lines from peer caches; partial writes still use the coherent proxy. gem5 `cache/cache.cc:1002–1024,1186–1236` and `packet.hh:1047–1049` explain data and sharer handling. With ingress and response floor already present, **ACC mvin 16/32 fell from 1,180/2,256 to 1,067/2,106**. Retained useful-byte transfers and translation; did not increase proxy capacity to manipulate hit rates.
* **Ingress, counters, and store scaling.** `Controller.scala:131–139,145–168`, `LoopConv.scala:1212`, `LoopMatmul.scala:808`, `ReservationStation.scala:341–343,409–417`, `LoadController.scala:42`, `StoreController.scala:85` imply four registered queues on raw ingress, then RS issue and controller FIFO. Model an earliest controller arrival, not a per-command bubble: six edges raw, four generated conv, three generated matmul. Queue contention already paid overlaps this latency. `Controller.scala:337–347` counts controller busy, not ingress flight. The ACC store path retains the eight-stage scale through five issue-metadata entries (`Scratchpad.scala:248–255,600–625`; `AccumulatorScale.scala:98–139`). These changes fix startup accounting, not all queue occupancies.

## Timing/configuration provenance

| Setting | Effective value | Source / interpretation |
|---|---|---|
| Clock; DIM and lanes | 500 MHz; 16, int8/int32 | RTL run clock print; `Configs.scala:29–32`, target bridge geometry |
| RS LD/EX/ST | 8 / 16 / 4 | `Configs.scala:52–55`; one allocation per edge |
| Reader/writer IDs; host slots | 16 each; 32 aggregate | `Configs.scala:63`; `DMA.scala:75–86,400–401` |
| LD/ST command trackers | 2 / 2 | `LoadController.scala:84`, `StoreController.scala:141`: 16/DIM + 1 |
| DMA bus / max envelope | 128 bits / 64 bytes | `Configs.scala` DMA settings; packet selection `DMA.scala:180–213,419–465` |
| CONFIG service | 1 edge | `LoadController.scala:143–149`, `ExecuteController.scala:579–581` |
| EX tags; minimum rows | 5; 4 | `MeshWithDelays.scala:48–56`; `ExecuteController.scala:285–301` |
| EX result tail | 39 edges | Inherited **estimate**, 2×16 + 4 SP + 2 ACC + 1 output; `GemminiConfigs.scala:42,48,79`. Not a measured fixed latency |
| SP delay; ACC scaling; serial | 4; 8; false | `GemminiConfigs.scala:42`; `Configs.scala:148`; serial is a software ordering control |
| Host hit floor | 12 device edges, cached Rocket | Worktree bridge setting. Independent RTL `../calib-t2/dma-counters-rtl.log`: warm mvin_4 = 768/64 ID-cycles, mvout_8 = 1536/128. Applied as a lower bound, **not** 12 added to misses |
| Host caches | 16 KiB × 4-way L1I/D; 512 KiB × 8-way L2; 16-byte L2 bus, no extra header beat; write proxy 1 KiB × 8-way, 1-cycle lookup | `SocmGemminiCalibConfig.dts`, `SocmGemminiCalibConfig.scala:11`, Rocket `tilelink/Xbar.scala:388–413` and `Arbiter.scala:87–114`. Classic write proxy and DDR3_1600 are host approximations, not RTL structures |

## Why the remaining rows do not pass

| Workload | RTL inner / outer−inner | gem5 inner / outer−inner |
|---|---:|---:|
| tiled_matmul_ws | 2379 / 9291 | 2107 / 12529 |
| tiled_matmul_os | 3735 / 9342 | 4192 / 13854 |
| tiled_matmul_ws_At | 1497 / 9353 | 1249 / 13052 |
| tiled_matmul_ws_perf | 37887 / 6311 | 36231 / 14873 |

The outer print remains the gate. `gemmini.h:1365–1367` calls `printf` **after** the inner counter but **inside** the outer window. `workloads/gemmini-tests/Makefile` links different runtime code for HTIF versus picolibc semihosting. Time outside the inner region includes other host work too. On WS, OS and At, that measured outside time *alone* exceeds the outer RTL +5% bound. On WS perf the **inner** error is −4.4%, **outer** +15.6%. Further accelerating Gemmini to cancel formatting costs is not a defensible calibration. Exact attribution within host execution needs the same runtime/instruction stream or separate timing of the formatting boundary on both systems.

* **SP stores:** +7.2%, +5.1%, +8.6%. The independent counter experiment saw 40 blocked store cycles on gem5 versus 3 on RTL at n=32. The writer still acquires lines through a classic write proxy rather than issuing TL masked Puts, and the model collapses writer dispatch/norm/issue buffering. These are distinct possible contributors; the experiment does not apportion all 47 excess cycles. Bypassing coherence on partial writes would risk stale or lost CPU data.
* **ws_accumulate_4:** 140 vs 132. The slope is exactly 16 and the controller-arrival correction accounts for six additional startup cycles. The estimate for the EX tail, Minor fence/retry timing and the host loop contribute to short-window uncertainty. No evidence for reducing every COMPUTE by two cycles.
* **conv_with_pool:** 15,546 vs 14,291. Relative to ordinary conv, the model charges 776 more cycles, RTL 194; not all of the absolute error is pooling. Tap consumption and store-en gating are real (`StoreController.scala:155–182`); the single staged store queue is not the RTL's separate dispatch, norm, scale and issue queues. No isolated counter proves which stage accounts for the residual.
* **resadd:** 669 vs 755 despite adding bank contention. RS/pipeline dependencies, cold memory service and the CPU setup are not separately measured here. The partial store read path and scheduled DMA writeback are approximations, not a complete per-bank cycle scheduler. Assigning the 86-cycle shortfall to the adder is unsupported.

## Verification

**Paired runtime control (diagnostic, not a replacement gate).** `formatter-control.sh` links scratch copies of the four test bodies with riscv-tests' `vprintfmt`, integer conversion and 64-byte line buffer. Only the buffer flush uses semihosted `write` instead of the RTL runtime's HTIF mailbox. Both arms ran on the same gem5 executable and snapshotted scalar config; all eight exits were zero (`formatter-control.log`). Outer-minus-inner cycles, stock → shared formatter: **WS 12,529 → 2,258; OS 13,854 → 2,437; At 13,052 → 2,505; perf 14,873 → 2,488.** Inner cycles changed by at most 28. This isolates a large guest-runtime contribution; it does not reproduce HTIF timing or prove every outside cycle belongs to `printf`. Substituting these scratch counts would swing the outer error negative, not validate the original workload.

**Final-binary writer counter check.** In the counter-instrumented SP store n=32 window, gem5 sees 39 local store stalls and 6,988 writer source-ID cycles, versus 3 and 6,721 on RTL (`writer-counters.log` vs `../calib-t2/dma-counters-rtl.log`). At n=8 both systems see zero local stalls and 1,536 ID cycles. This separates the larger working-set backpressure from a constant per-Put error.

**Resadd scale control.** `resadd-probe.c` preserves 35×27 geometry, changes only A's scale between calls, and records counters outside each timed region (`resadd-{rtl,model}.log`, both exit 0). Warm repetition 2, scale 1 → 2: RTL **515 → 715** cycles (+200), gem5 **469 → 673** (+204). Increasing scaler service time to repair the absolute resadd error would spoil this differential. The internal behavior is not equivalent: RTL read-ID occupancy increases from 4,376 to 7,049 ID-cycles and load scratchpad-wait increases from 102 to 167 cycles; model occupancy decreases from 3,726 to 3,647 and wait from 126 to 117. The model reserves local writes *after* scheduling D completion; it therefore does not propagate scaler congestion through BeatMerger to the D channel. First scaled call measured RTL 748 vs warm 715; gem5 673 both times. The cold-start discrepancy and the missing backpressure are separate observations, not additive correction factors.

Final linked build succeeded (`build.log`). `bash .omo/verify-npu.sh` on final model printed `CLANG_BUILD=0`, `100% tests passed, 0 tests failed out of 7`; `GCC_BUILD=0`, `100% tests passed, 0 tests failed out of 7` (`verify.log`). In the 1,000-tick native rig the existing SP round trip gains exactly six ingress edges, giving 50,100 serial and 49,100 parallel ticks. Decode/framing faults at acceptance now precede delayed controller faults; the test checks all four IDs and retains the fault reason and data checks. No functional or tolerance oracle was relaxed.

`tiled_matmul_ws`, `conv`, `mvin_mvout_acc`, and `gemmini_counter` each emitted `semi:ADP_Stopped_ApplicationExit (code 0)` on the final binary. These are correctness checks, not evidence that their timing passed.
