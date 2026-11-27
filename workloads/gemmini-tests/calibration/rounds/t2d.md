# T2d — Rocket command issue and Gemmini store timing

**24/28 gated rows pass, up from 22/28; four still miss. All required functional runs passed.**

## Measurement contract

The reference is `workloads/gemmini-tests/calibration/rtl-reference.tsv`, unchanged. The baseline is the T2c final binary on the same scalar `--rocket` configuration. Tiled timing tests use `.omo/q-BAREMETAL`, not the printf-bearing functional binaries. Gated rows are the ten calibration application regions and the eighteen accelerator-bound micro points; CONFIG, n=1, CPU, ideal and held-out results are diagnostics. A passing exit code does not count as a timing pass.

## Host issue findings and changes

* Rocket presents a command from **WB**, not decode or speculative EX (`rocket/RocketCore.scala:729–751,982–987`). A rejected WB command replays; an accepted command with `xd=0` does not wait for the coprocessor to finish. `rocket/IDecode.scala:743–748` distinguishes the integer write enable from the two source enables. `tile/LazyRoCC.scala:91–100,415–423` routes commands through a registered FIFO; in this elaboration `RoccCommandRouter.sv` instantiates `Queue_98`, whose `ram_combMem_40.sv:83` has exactly two entries. This queue is **in addition** to Gemmini's two-entry `Controller.scala:131–139` raw-command queue.
* Minor already executes a non-memory instruction at its in-order commit head (`cpu/minor/execute.cc`, `commitInst` and `commit`), not at speculative issue. `IsNonSpeculative` is not a serializing drain on this path. Keep it: O3 needs it for externally visible accelerator effects. The old decoder shared one result-writing instruction for funct3 3 and 7. The new `rocc_post` declares sources but no destination. The canonical device decoder still rejects invalid framing; the change is not permission to accept unsupported opcodes. `xd=1` still captures the response once, returning the saved value rather than submitting a duplicate.
* `gemmini_rocc.{cc,hh}` now buffer posted commands in FIFO order, offer one head per device edge, and resume a blocked head on the device's unstall notification. A full queue replays at the host; an accepted post does not. Counter reads cannot overtake older buffered commands. The synchronous response fast path when the router is empty is an approximation; this is not an asynchronous Rocket GPR scoreboard. Queued posts carry issuing hart and address-space view. The existing SE page translation and FS SATP/privilege translation remain in the transfer path. Busy/drain include buffered posts and writer completions.
* An ordinary busy FENCE is a **level interlock** on Rocket (`RocketCore.scala:346–358,893–916`), not the rejected-command WB redirect. `arch/riscv/rocc.cc` distinguishes a side-effect-free fence wait from a command retry. `cpu/minor/execute.cc` retains that fence at the in-order head; no retirement, PC advance, register update, LSQ barrier completion or stream squash while busy. It rechecks on the next active edge, under Minor’s normal interrupt arbitration. Other faults retain their old behavior, and other cores use the normal park/replay implementation. No CPU widths, FU parameters or predictor parameters changed.
* **Why CONFIG is still slow:** both ELFs run a three-instruction loop. In `config-retire.txt`, cycles relative to a warm accepted command are 0 (`rocc`), 1 (`c_addiw`), 2 (`bne`), 6 (next `rocc`). The excess is after the predicted branch, not between post and integer successor. The T2c paired raw-accept trace measured thirty 4-clock RTL gaps and one 7-clock gap at n=32; Minor had thirty 6-clock gaps and one 10-clock gap. Minor Fetch2 predicts then discards the remainder of the fetched line (`fetch2.cc:191–238,505–514`); Rocket steers `predicted_npc` at I-cache lookup (`Frontend.scala:192–211`). Moving RoCC issue ahead of precise retirement, making it zero-cost, or changing the scalar width to repair this loop would model the wrong mechanism.

## Device timing

* Previously one five-entry queue did three jobs: throttling local reads, reserving scale tags and holding a row until its last outgoing beat. That coupled RS completion to the wrong stage. The model now advances norm, scale and issue metadata separately. Norm and scale each have `sp_read_delay+2` entries; the issue queue has `sp_read_delay+1`, with same-edge dequeue/replacement. Real ACC rows consume the passthrough normalizer's two data entries and a bank response slot. Garbage taps pass metadata in order without an ACC read or scale operation. SP data take one SRAM edge and four read-pipe edges independently of metadata. Sources: `Scratchpad.scala:159–168,248–295,479–504,600–625,695–722`; `Normalizer.scala:618–633`; `AccumulatorMem.scala:294–327`; `AccumulatorScale.scala:125–139`. The model remains a timed queue model, not a copy of the Chisel SRAM arbiter.
* The writer captures its own row, may accept the next on the last A beat, and uses the existing source-ID scoreboard for remote acks (`DMA.scala:390–401,550–607`). Non-final pool taps consume writer input but do not send a Put (`StoreController.scala:123–131,175–187`). Functional payload packing, reduction, masks and addresses are unchanged. No early write acknowledgement; the fence still drains remote writes. The standalone SP round trip gains one writer-register edge: relative to raw admission, serial **51,100** ticks and parallel **50,100**, with the same 100-tick memory response. The data, stall, beat-count and ID-occupancy assertions remain active.
* The two-port ACC has a two-edge pending-write pipeline (`GemminiConfigs.scala:48`; `AccumulatorMem.scala:114–147,326–335`). An accumulating write takes its bank's read port; a read to an exact pending row, or a subsequent accumulate to that row, must also wait. The device tracks local write row/edge, not a blanket per-bank latency. The ordinary write port is independent. This models hazards from scheduled DMA writes, not a cycle-by-cycle arbiter over all EX output writes.
* Load-command tracker slots are registered: completing a tag does not combinationally make that same tag allocatable (`LoadController.scala:84–99,113–129`; `DMACommandTracker.scala:64–80,89–94`). A different free tag can still be used. The simulator carries the earliest reuse edge on the slot, not a bubble on every MVIN. Earlier-round array/mesh timing, accelerator configuration and coherent-memory parameters retain the provenance in `../calib-t2c/report.md`.

## Gate result and residual evidence

**24/28 pass (T2c: 22/28). Acceptance not met.** `mvout_4` and `mvout_16` newly pass; zero previously passing rows left tolerance. `conv` and `conv_first_layer` round to +5.0% but are both below the bound before rounding. The comparator also flags three CONFIG diagnostics and exits 1. All 60 reference rows are present; 41 changed. The slope check now passes for five of six patterns: 16→32 RTL / model cycles per tile are SP loads 17.5625 / 17, SP stores 16 / 18, ACC loads 65.0625 / 65, ACC stores 26.25 / 26.5625, WS compute 32 / 32 and WS accumulate 16 / 16.

| Still outside ±5% | RTL | T2c | T2d | Interpretation |
|---|---:|---:|---:|---|
| `tiled_matmul_os` | 3800 | 4290 | 4282 | First CONFIG to last MVOUT **4141** final device-accept clocks vs **3565** RTL; the recorded issue span exceeds the entire 3990-clock upper bound. Final has zero command stalls and 61 clocks of fence wait. Seven T2c inter-command intervals account for 487 excess clocks net. The bounded host trace (`os-window.gz`, intermediate build) includes 23 I-cache misses. These observations do not identify 487 clocks as cache misses or justify shortening OS mesh execution. |
| `mvout_32` | 548 | 595 | 589 | Removing the fault/refetch fence cost helps the short windows but does not change the 18-cycle slope. `dma-counter.log`: 39 local stalls and 6988 writer ID-clocks vs RTL 3 and 6721. RTL full-beat Puts can skip old-data array reads (`inclusivecache/src/SourceD.scala:90–101,204–215`); the coherent classic write proxy still acquires and evicts whole cache lines. Neither returning credit before coherence completion nor sizing that proxy to the benchmark is an RTL fix. |
| `conv_with_pool` | 14291 | 15500 | 15571 | Ordinary conv is already 699 clocks slow; pooled-minus-ordinary is 775 model vs 194 RTL. Separating the writer stages reproduces long ACC counter cadence (at n=32, both sides have 765 active, 18 first-wait, 303 local wait), but does not fix the application differential. In the intermediate build ordinary / pooled were 14732 / 15495; the final tag rule and arbitration revision affect both. No measurement isolates the remaining 581-clock differential to the max operation. |
| `resadd` | 755 | 675 | 679 | Warm scale=2 probe: 682 model vs 715 RTL, reader ID occupancy 6550 vs 7049 and writer 648 vs 2007. Scale 1→2 changes the final probe from 465→682 vs RTL 515→715. A flat RMW or multiplier penalty would damage that differential. Exact bank hazards cannot substitute for shared TL traffic and cold ownership; absolute contribution of each remains unknown. |

Held-out `_Bt` is still fast (−15.5%); `resadd_stride` −10.3% and `conv_perf` −7.0%. `_low_D` is just outside 5% before rounding. None selected the timing rules. The model does not implement the RTL B-transpose unroller or a coherent TileLink LLC. CPU-only rows are unchanged on the fixed shape.

## Functional verification and limitations

* `build-r3.log`: linked `gem5.opt`; `verify-r3.log`: **7/7** clang ASan/UBSan and **7/7** GCC `-Werror`. No relaxed unit tolerance. `check.sh t2d-verified` ran **27/27** timing/held-out/spot ELFs and separately **44/44** original `.omo/all-bm` ELFs, all with process exit **0** and `semi:ADP_Stopped_ApplicationExit (code 0)`. Full transcripts, exit receipts, stats and configs: `.omo/cal/t2d-verified{,-bm}`. The functional backpressure test checked every copy after 57 actual command retries.
* A candidate using pre-reserved load write edges to block SP stores failed the stock counter timing assertion (120 frozen / 120 live). It turned one store into a 79-clock local service and the last post into a 69-clock queue wait. `rtl-counter.log` is a fresh run of the unchanged counter test: 128 frozen / 163 live. Rejected this partial SP arbiter rather than altering the workload or counter. The final model bounds SP data pipeline storage but does **not** claim full SP read/write arbitration for stores. The same baremetal binary on final gem5 reports 97 frozen / 120 live, reset to zero and 3 live RS loads (`counter-r3.log`). The isolated ACC RMW mechanism and mesh input arbitration are retained.
* Additional SE checks: copy/backpressure passed. A directed two-transfer rd/snapshot/reset test passed (`se-counter-directed.log`: 15 / 15 / 30 / 0). The stock **SE** counter timing test on the calibration shape still exits **1**: the snapshot was taken at 120 and the live count remained 120 (`se-rd.log`). This is not a required baremetal run; it is an outstanding SE timing discrepancy, not a claim that all SE tests pass. Negative noncanonical-rd framing was rejected as expected; O3 and an interrupting Linux guest were not run. No change to instruction fences, host page walks, guest tests, comparator or coherence policy. No commits.

## Full compare.py output

```text
set   test                         metric                       rtl      gem5    err%
calib calib_micro                  mvin_1                        67        51   -23.9
calib calib_micro                  mvin_4                       103       101    -1.9
calib calib_micro                  mvin_16                      314       305    -2.9
calib calib_micro                  mvin_32                      595       577    -3.0
calib calib_micro                  mvout_1                       49        50     2.0
calib calib_micro                  mvout_4                       99        98    -1.0
calib calib_micro                  mvout_16                     292       301     3.1
calib calib_micro                  mvout_32                     548       589     7.5  OUT
calib calib_micro                  configex_1                    15        17    13.3
calib calib_micro                  configex_4                    36        43    19.4  OUT
calib calib_micro                  configex_16                   90       112    24.4  OUT
calib calib_micro                  configex_32                  142       208    46.5  OUT
calib calib_micro                  ws_compute_1                  99        96    -3.0
calib calib_micro                  ws_compute_4                 195       192    -1.5
calib calib_micro                  ws_compute_16                579       576    -0.5
calib calib_micro                  ws_compute_32               1091      1088    -0.3
calib calib_micro                  ws_accumulate_1               84        84     0.0
calib calib_micro                  ws_accumulate_4              132       132     0.0
calib calib_micro                  ws_accumulate_16             324       324     0.0
calib calib_micro                  ws_accumulate_32             580       580     0.0
calib calib_micro                  mvin_acc_1                   103       101    -1.9
calib calib_micro                  mvin_acc_4                   296       293    -1.0
calib calib_micro                  mvin_acc_16                 1065      1061    -0.4
calib calib_micro                  mvout_acc_1                   68        69     1.5
calib calib_micro                  mvout_acc_4                  144       144     0.0
calib calib_micro                  mvout_acc_16                 453       453     0.0
calib calib_micro                  mvin_acc_32                 2106      2101    -0.2
calib calib_micro                  mvout_acc_32                 873       878     0.6
calib conv                         cpu_conv                11621187   9635746   -17.1
calib conv                         gemmini_conv               14097     14796     5.0
calib conv_dw                      cpu_conv                 1128767   1079142    -4.4
calib conv_dw                      gemmini_conv               75770     74379    -1.8
calib conv_first_layer             cpu_conv                 2492015   2000433   -19.7
calib conv_first_layer             gemmini_conv                8309      8721     5.0
calib conv_rect                    cpu_conv                18316698  14957098   -18.3
calib conv_rect                    gemmini_conv               51919     52984     2.1
calib conv_with_pool               cpu_conv                11620724   9566632   -17.7
calib conv_with_pool               cpu_pool                  254310    232885    -8.4
calib conv_with_pool               cpu_conv+pool           11875034   9799517   -17.5
calib conv_with_pool               gemmini_conv               14291     15571     9.0  OUT
calib resadd                       gemmini_cycles               755       679   -10.1  OUT
calib tiled_matmul_os              cpu_cycles               3227510   2955003    -8.4
calib tiled_matmul_os              gemmini_cycles              3800      4282    12.7  OUT
calib tiled_matmul_ws              gemmini_cycles              2399      2290    -4.5
calib tiled_matmul_ws              cpu_cycles               3227235   2950925    -8.6
calib tiled_matmul_ws_At           cpu_cycles               1028334   1018280    -1.0
calib tiled_matmul_ws_At           gemmini_cycles              1536      1562     1.7
calib tiled_matmul_ws_perf         gemmini_cycles             37880     38820     2.5
calib tiled_matmul_ws_perf         ideal                      32768     32768     0.0
held  conv_perf                    gemmini_conv             2178780   2026329    -7.0
held  conv_with_kernel_dilation    cpu_conv                67044825  62981561    -6.1
held  conv_with_kernel_dilation    gemmini_conv               24813     25102     1.2
held  resadd_stride                cpu_cycles                133978    140272     4.7
held  resadd_stride                gemmini_cycles               961       862   -10.3
held  tiled_matmul_ws_Bt           cpu_cycles               1027183   1020171    -0.7
held  tiled_matmul_ws_Bt           gemmini_cycles              1778      1503   -15.5
held  tiled_matmul_ws_full_C       cpu_cycles                899479    964283     7.2
held  tiled_matmul_ws_full_C       gemmini_cycles              1399      1405     0.4
held  tiled_matmul_ws_low_D        cpu_cycles                895692    823940    -8.0
held  tiled_matmul_ws_low_D        gemmini_cycles              1618      1537    -5.0
```

## Before / after (all rows)

Same reference in both columns; delta = T2d − T2c.

```tsv
set	test	metric	rtl	t2c	t2d	delta	gated
calib	calib_micro	mvin_1	67	57	51	-6	0
calib	calib_micro	mvin_4	103	106	101	-5	1
calib	calib_micro	mvin_16	314	304	305	1	1
calib	calib_micro	mvin_32	595	568	577	9	1
calib	calib_micro	mvout_1	49	56	50	-6	0
calib	calib_micro	mvout_4	99	104	98	-6	1
calib	calib_micro	mvout_16	292	307	301	-6	1
calib	calib_micro	mvout_32	548	595	589	-6	1
calib	calib_micro	configex_1	15	23	17	-6	0
calib	calib_micro	configex_4	36	49	43	-6	0
calib	calib_micro	configex_16	90	112	112	0	0
calib	calib_micro	configex_32	142	208	208	0	0
calib	calib_micro	ws_compute_1	99	103	96	-7	0
calib	calib_micro	ws_compute_4	195	199	192	-7	1
calib	calib_micro	ws_compute_16	579	583	576	-7	1
calib	calib_micro	ws_compute_32	1091	1095	1088	-7	1
calib	calib_micro	ws_accumulate_1	84	90	84	-6	0
calib	calib_micro	ws_accumulate_4	132	138	132	-6	1
calib	calib_micro	ws_accumulate_16	324	330	324	-6	1
calib	calib_micro	ws_accumulate_32	580	586	580	-6	1
calib	calib_micro	mvin_acc_1	103	107	101	-6	0
calib	calib_micro	mvin_acc_4	296	299	293	-6	1
calib	calib_micro	mvin_acc_16	1065	1067	1061	-6	1
calib	calib_micro	mvout_acc_1	68	72	69	-3	0
calib	calib_micro	mvout_acc_4	144	147	144	-3	1
calib	calib_micro	mvout_acc_16	453	456	453	-3	1
calib	calib_micro	mvin_acc_32	2106	2106	2101	-5	1
calib	calib_micro	mvout_acc_32	873	880	878	-2	1
calib	conv	cpu_conv	11621187	9635746	9635746	0	0
calib	conv	gemmini_conv	14097	14755	14796	41	1
calib	conv_dw	cpu_conv	1128767	1079142	1079142	0	0
calib	conv_dw	gemmini_conv	75770	73321	74379	1058	1
calib	conv_first_layer	cpu_conv	2492015	2000433	2000433	0	0
calib	conv_first_layer	gemmini_conv	8309	8691	8721	30	1
calib	conv_rect	cpu_conv	18316698	14957098	14957098	0	0
calib	conv_rect	gemmini_conv	51919	52984	52984	0	1
calib	conv_with_pool	cpu_conv	11620724	9566632	9566632	0	0
calib	conv_with_pool	cpu_pool	254310	232885	232885	0	0
calib	conv_with_pool	cpu_conv+pool	11875034	9799517	9799517	0	0
calib	conv_with_pool	gemmini_conv	14291	15500	15571	71	1
calib	resadd	gemmini_cycles	755	675	679	4	1
calib	tiled_matmul_os	cpu_cycles	3227510	2955003	2955003	0	0
calib	tiled_matmul_os	gemmini_cycles	3800	4290	4282	-8	1
calib	tiled_matmul_ws	gemmini_cycles	2399	2293	2290	-3	1
calib	tiled_matmul_ws	cpu_cycles	3227235	2950925	2950925	0	0
calib	tiled_matmul_ws_At	cpu_cycles	1028334	1018280	1018280	0	0
calib	tiled_matmul_ws_At	gemmini_cycles	1536	1565	1562	-3	1
calib	tiled_matmul_ws_perf	gemmini_cycles	37880	38824	38820	-4	1
calib	tiled_matmul_ws_perf	ideal	32768	32768	32768	0	0
held	conv_perf	gemmini_conv	2178780	2012114	2026329	14215	0
held	conv_with_kernel_dilation	cpu_conv	67044825	62981561	62981561	0	0
held	conv_with_kernel_dilation	gemmini_conv	24813	25071	25102	31	0
held	resadd_stride	cpu_cycles	133978	140272	140272	0	0
held	resadd_stride	gemmini_cycles	961	868	862	-6	0
held	tiled_matmul_ws_Bt	cpu_cycles	1027183	1020171	1020171	0	0
held	tiled_matmul_ws_Bt	gemmini_cycles	1778	1507	1503	-4	0
held	tiled_matmul_ws_full_C	cpu_cycles	899479	964283	964283	0	0
held	tiled_matmul_ws_full_C	gemmini_cycles	1399	1408	1405	-3	0
held	tiled_matmul_ws_low_D	cpu_cycles	895692	823940	823940	0	0
held	tiled_matmul_ws_low_D	gemmini_cycles	1618	1540	1537	-3	0
```
