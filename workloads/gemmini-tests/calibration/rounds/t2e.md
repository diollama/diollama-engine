# T2e — Gemmini functional regression and timing calibration

**Stock SE regression fixed; pooling now passes on the bank-aware model.** Among the 28 gated rows, only resadd and quiet WS At remain outside ±5%. No additional RTL-justified mechanism tested closed either row. The historical measurements below are identified as checkpoint results; the full comparison is for the final binary.

## Post-checkpoint investigation (`f2464d4`, gem5 `1ad476fc2b`)

The only retained release-code change after the checkpoint is the lookahead hazard calculation in `GemminiDevice::feed`. It decodes a pending store configuration while checking whether a younger load can issue. For a pooled read contained in one ACC bank, its protected interval is `[base, end of bank)`, as in `ReservationStation.scala:237–249`; if the row extent would cross banks or the config is not this case, keep the full-address-space check. `LoopConv.scala:1216–1232,1243–1267` has independent store and load producers. This changes allocation eligibility, not store latency, addresses, data or issue width.

On the checkpoint the second pooled loop's configuration was already accepted, but its first bias load waited until clock **6,995** relative to the first `LOOP_CONV_WS`. The unallocated store in the first loop spuriously protected **both** banks. With the bank-local rule that bias load issues at **3,544** instead. `conv_with_pool`: **15,236 → 14,746**, vs RTL **14,291** (+3.2%). This agrees with the earlier finding that each individual pooled store was already correct.

**No additional mechanism established closure for At or resadd.** The first At weight tile has the same **23 Gets / 52 D beats** in both systems and identical relative addresses and useful lengths. Relative to loop-run acceptance, RTL launches them at clocks **10–38** and consumes their last D beats at **23–104**. Model launches are **4–31**; its *logical* last-D edges are **17–67** (reconstructed from host callback order and serialized envelope beats, not the earlier callback timestamps). The load retires at **110 vs 73**. This rules out a 37-cycle constant ingress penalty. For resadd the six load completions below likewise show a nonuniform discrepancy. The semihosted and RTL ELFs have different data placements. Diagnostic relinks to match their data cache-set offsets, not substituted for the gates, yielded **1,435 At** and **670 resadd**; matching alignment alone did not fix either. A separate BeatMerger control (`BeatMerger.scala:47–69,106–132`) allowed complete early blocks out before the packet tail and held the next packet until the last block could leave. It worsened both gates (**1,426 At / 661 resadd**) and was removed. The evidence does not identify an RTL-derived constant for the residual shared-cache response order. No per-row override, timing-window change, or commit.

The unchanged `.omo/all-se/gemmini_counter` failed even with the literal `--caches` invocation. The raw command timeline (`se-before/timing.json`, microseconds) has the last MVIN at 183.370–183.394, a store still blocked in the RS, and the counter read and snapshot at 183.484 and 183.487. All eight loads had sent their rows. The observed 120 frozen / 120 live is exactly 8 × 15 sending-row cycles (`LoadController.scala:156–175`), not a snapshot arithmetic or printf error. Reducing only IOCache latency to one did not fix it. Restoring the shared coherent IOCache for the generic configuration, instead of allowing reads to bypass its configured latency, gave 410 frozen / 670 live, then zero after reset and 4 RS loads at the fused read. No change to counter or workload. The calibrated `--rocket` shape has a different memory path and must be checked separately.

## OS: matched instruction retirement

Ran stock Verilator with the arguments from `rtl-run.sh` plus `+verbose` on `.omo/q-RTL/tiled_matmul_os`; gem5 Exec on `.omo/q-BAREMETAL/tiled_matmul_os`, T2d binary, ticks 7,455,000,000 through 7,466,000,000. `os-retire-pairs.tsv` retains all 2,312 matched dynamic instructions in `sp_tiled_matmul_os` (including 154 posts). Alignment is by function-relative PC and dynamic order; no dropped internal basic blocks. RTL function base `0x80002000`, gem5 `0x800004fe`. Use Rocket's printed commit cycle, not Verilator sample count. First-to-last retire cost: **3,313 RTL / 4,001 Minor**, 688 cycles excess *inside the same kernel*. First/last custom instructions in that kernel span 3,193 / 3,839. These windows are not the outer window.

One `bgeu` at offset `+0x1d8` twice took 82 clocks to retire the target `+0x1e4` vs 4 on RTL. In the second case Fetch1 issued a speculative I$ miss on `0x80000740` at tick 7,458,242,000; at 7,458,244,000 it knew the predicted target `0x800006e2`, but did not submit its cached line `0x800006c0` until 7,458,402,000. Other expensive intervals include `+0x118 → +0xf6` (87 vs 5). The 64 dynamic visits to `+0x2c0` also include repeated taken backedges: sum of preceding retirement intervals 352 Minor vs 120 RTL. This is not evidence for faster integer multiplies or a cheaper Gemmini CONFIG. `Frontend.scala:86,139–146,192–211` kills wrong-stream fetch responses and steers fetch from the S1 BTB; `ICache.scala:354–378,418` suppresses another refill, not every hit, while a refill is in flight.

Controls on incoming binary: 4-byte packets alone 5,492; 4-byte packets / five-entry response queue / three lookups 4,279; same with zero prediction feedback delay 4,153; reducing integer FU latency as well 4,208. Two concurrent **lines** and zero feedback gave 3,934, but moved quiet WS to 2,253, At to 1,416 and rectangular conv to 48,207, all outside tolerance. These controls change warm execution everywhere. They are not a basis for setting all FUs or using test-specific shapes. A stale-refill-only control instead accelerated the OS kernel while keeping the pure CPU control close to its incoming value.

## Separating pooling, irregular stores, and mixed traffic

* Stock `conv` and `conv_with_pool` ran with the existing read-only `calib-t2c/tap-store` linked against the pinned Verilated netlist. At falling-edge samples, divide sample differences by two. At `Scratchpad.scala:248–255,665–700` the four 225-tap pooled commands took **352 / 357 / 343 / 345 clocks** each (first through last dispatch dequeue). Corresponding gem5 MVOUT durations were **352 / 357 / 343 / 345**. Ordinary conv had 324 local reads, 36 commands; first six RTL spans 11/20/13/19/14/20 vs model 11/20/14/21/13/20. However, starts of pooled commands 1 and 3 were **3,049 RTL** clocks apart versus **4,247** on the frontend control. The disagreement lies between service bursts, not in per-tap max or ACC scale latency. No pool-cycle constant changed.
* `store-sweep.c` removes both loads from the 35×27 irregular resadd geometry and varies only output stride. Warm RTL rows (stride: elapsed / writer ID-cycles / local wait / TL bytes): 27: **179/580/65/1744**, 32: **152/423/42/1120**, 64: **153/443/42/1120**. First directory-Put implementation gave **182/648/68/1744**, **153/455/43/1120**, **153/455/43/1120**. In mixed warm scale-2 resadd, by contrast, writer occupancy was **2,007 RTL / 648 model**. A penalty on each 27-byte row would make the isolated case worse. Reader and writer meet at `Scratchpad.scala:197–202`; coherence and contention matter. The mixed diagnostic showed all 702 model Gets saw a peer in the directory. `MSHR.scala:604–633` in `generators/sifive-cache/design/craft/inclusivecache/src` shows the LLC probes clients for a Trunk Get or write permission and waits for the grant/probe before execution.
* Warm SP store (`calib_dma_counters`) long-window baseline: 39 local stalls and 6,988 writer ID-cycles for n=32 vs RTL 3 / 6,721. In the first directory-based Put control, **78 bus-busy direct attempts, only 2 accepted direct writes**, and 128 dirty proxy writebacks in the measured window (`dma-route/xbar.gz`); treating a NACK as a reason to acquire a line recreates the proxy's traffic. `DMA.scala:419–465,495–548` emits masked/non-caching Puts; `SourceD.scala:90–101,244–284` services lane masks in the shared array. No change to writer credits, test footprint or floor to conceal misses.

## Delivered model and provenance

* **Precise frontend.** `gem5/src/cpu/minor/{BaseMinorCPU.py,fetch1.hh,fetch1.cc}` optionally detach one already-issued, wrong-stream refill from the transfer FIFO on redirect. The old sender state remains alive until its response, the Fetch2 reservation is released exactly once, and drain waits for the detached response. Current-stream faults/requests retain their original ordering. `mem/cache/base.cc` allows a readable instruction hit while a read-only cache is blocked solely for lack of MSHRs; misses and pending retries still wait. The calibrated I$ has one refill MSHR. Prediction feedback is same-edge; D$ tag/data lookup is two cycles (parallel, not additive), reflecting S1 lookup/S2 data in Rocket `DCache.scala:311–354,455`. Final CPU matmul controls −0.3% OS / −0.2% WS, vs −8.4/−8.6% previously. Minor is still line-based, not Rocket's exact predictor; changing packet size alone made OS worse. Only two integer multiplies and no divide retire in the matched kernel. No FU/decoder/issue-width changes.
* **Get/Put and coherence.** `simulator/bridge/gem5/{GemminiRocc.py,gemmini_rocc.hh,gemmini_rocc.cc}` and the cached SE/baremetal config expose an optional LLC Put port and its bus directory. `gem5/src/mem/snoop_filter.hh` checks presence including transient fills; `dev/dma_device.{hh,cc}` provides a send-edge hook. Every retry rechecks presence, never reuses a previous negative lookup. When any upstream cache could own the line, or an earlier proxy write is buffered to it, use the coherent proxy. Otherwise the ordinary timing WriteReq goes directly through the same snooped bus to the LLC. No speculative credit, functional write or cache-size change. For a possibly owned read line, coalesce a full-line CleanShared to PoU, then issue actual coherent Gets; clean lines transfer no dirty data. This is conservative because a classic directory indicates presence, not Rocket Trunk state. Stock mixed probe found an Owned proxy line with an in-service upgrade: its MSHR promised the WriteClean **and** let the block service it immediately. `mem/cache/mshr.cc` now returns deferred for that clean; the existing target replay serves it after the upgrade. No assertion disabled. Default generic cached configuration uses its configured IOCache for both directions. Assumes the optional directory and port belong to the same coherent crossbar as configured here; not an arbitrary topology. Linux FS was not rerun.
* **Shared bus.** `GemminiDevice.{h,cc}` serialize the two streams' A beats with message-level round-robin and locked multi-beat Puts. Acks and read data reserve the same D interface; independent 16-ID scoreboards remain. `Scratchpad.scala:197–202`; Rocket `tilelink/Arbiter.scala:87–114`; `DMA.scala:85–92,390–401,550–584`. Prior model admitted 13 simultaneous Get/Put starts in the default stock SE counter and let acks pass held read data. Native tests retain the original exact saturation counters for each direction alone; issuing both streams together cannot saturate both sets of IDs at once under the former schedule. Additional concurrent test checks 64 distinct A edges, 64 distinct D edges and every one-beat packet's fixed 20-edge response. Existing data/byte/counter checks remain.
* **Pool overlap.** `GemminiDevice::feed` no longer treats all pending CONFIG_ST as load barriers: preserve hazards against stores whose unpublished ranges are not known yet by conservatively considering their address space. Load FIFO order, RS capacity and one allocation per edge are unchanged. `LoopConv.scala:1216–1232,1243–1267`; `ReservationStation.scala:237–258,309–319`. Nine clocks improvement in the isolated final shape, not a solution to the entire residual.
* Inherited device parameters and sources are in `../calib-t2{c,d}/report.md`: geometry 16×16, RS 8/16/4, controller tags 2/2, 128-bit DMA/64-byte envelope, SP/scale latencies 4/8, measured mesh tail 37, cached Rocket response floor 12. No new fitted device latency. Final 16→32 slopes RTL/model: mvin **17.5625/17.125**, mvout **16/16**, mvin_acc **65.0625/65**, mvout_acc **26.25/26.5625**, WS **32/32** and **16/16**.

## Checkpoint residuals and verification (superseded for pooling)

**Follow-up controller capture (unchanged release).** For stock `resadd`, aligning at the accepted `LOOP_WS`, the six load completions were at **221, 357, 365, 449, 510, 589** RTL clocks and **180, 336, 364, 414, 476, 525** model clocks. Store completions were **539, 610, 622** vs **517, 579, 591**. The first 41-clock lead almost disappears by the third load; a new 64-clock lead opens by the last accumulating B load. A single fixed load startup or store drain cannot explain this sequence. `controller-tap.cc`, `ctl-resadd.txt` and `ctl-model-resadd/timing.json` retain the observer, handshake records and matched model timeline.

* **Resadd 673 vs 755.** The stock RTL retire trace has first timer / LOOP_WS / last timer **9,132 / 9,209 / 9,887**: 77 host setup, 678 remaining clocks. Under the shared-bus control these were 49 / 625, total 674. Thus the entire gap cannot be an accelerator delay. Warm scaled probe writer occupancy rose from 648 to 830, still far below RTL 2,007; the independent 27-byte store-only control was already slightly slow, not fast. The classic cache, non-cycle-exact unroller and timing of shared LLC/D congestion are not equivalent to RTL. Substituting actual DRAMSim2 with the target INIs in a separate build did not change that control's stock resadd cycles (674). Standard build restored; no extra dependency left.
* **Pool 15,236 vs 14,291.** Ordinary conv is 441 clocks high. Pool minus ordinary is 698 vs 194 RTL. The tap measurement above rules out a per-max penalty. Inter-burst scheduling remains approximate. **At 1,450 vs 1,536** is a new miss, ten clocks below the integer passing range (1,460–1,612). Neither increasing a mesh tail already independently measured on RTL nor using a separate core configuration for At is justified. Single-refill line/prediction and D$ ablations are in `controls.tsv`. Some shapes pass At or pool but fail OS or rect. Retained one shape for all rows. Held-out stride resadd and B transpose remain particularly fast; the latter still lacks the RTL instruction expansion.
* `build-release.log`: linked final gem5.opt. `.omo/cal/t2e-release-se`: **44/44** process and SE guest exits 0, literal generic `--caches`. `.omo/cal/t2e-release-bm`: **44/44** stock baremetal exits 0 on calibrated shape. `.omo/cal/t2e-release`: **27/27** calibration, held-out and spot ELFs exited 0. Both sets of baremetal receipts include semihosted ADP application exit. Additional stock SE on calibrated shape: **174 frozen / 240 live / 0 reset / 3 RS loads**, exit 0. `verify-release.log`: clang ASan/UBSan **7/7**, GCC -Werror **7/7**. No commits. Large verbose traces and scratch ELFs removed. Comparator **exit 1** on all 60 measured rows; its two CONFIG diagnostic OUTs are not accelerator gates.

## Final verification after checkpoint

**26/28 timing gates pass** (24/28 T2d, 25/28 checkpoint). All 18 gated micro points pass. Only one of the 60 measurements changed relative to the checkpoint: pooled Gemmini convolution **15,236 → 14,746**, versus 14,291 RTL. Remaining misses: **resadd 673 vs 755 (−10.9%)** and **WS At 1,450 vs 1,536 (−5.6%)**. Comparator exit **1**, also flags two non-gated CONFIG diagnostics. No post-checkpoint gem5 source change or commit.

Final link: `build-bank-final.log`. Verified native bank-only inputs: `verify-bank.log`, 7/7 clang ASan/UBSan and 7/7 GCC -Werror. Final executable: `.omo/cal/t2e-bank-final-se` **44/44** stock SE, `.omo/cal/t2e-bank-final-bm` **44/44** stock baremetal, `.omo/cal/t2e-bank-final` **27/27** calibration/held-out/spot guests. Each process and guest exit was 0. Stock SE counter: 409 frozen, 672 live, 0 after reset, four RS loads. No post-checkpoint Linux FS run.

## Full compare.py output

```text
set   test                         metric                       rtl      gem5    err%
calib calib_micro                  mvin_1                        67        64    -4.5
calib calib_micro                  mvin_4                       103       101    -1.9
calib calib_micro                  mvin_16                      314       305    -2.9
calib calib_micro                  mvin_32                      595       579    -2.7
calib calib_micro                  mvout_1                       49        50     2.0
calib calib_micro                  mvout_4                       99        98    -1.0
calib calib_micro                  mvout_16                     292       290    -0.7
calib calib_micro                  mvout_32                     548       546    -0.4
calib calib_micro                  configex_1                    15        17    13.3
calib calib_micro                  configex_4                    36        41    13.9  OUT
calib calib_micro                  configex_16                   90        84    -6.7  OUT
calib calib_micro                  configex_32                  142       148     4.2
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
calib conv                         cpu_conv                11621187   9805728   -15.6
calib conv                         gemmini_conv               14097     14538     3.1
calib conv_dw                      cpu_conv                 1128767   1110576    -1.6
calib conv_dw                      gemmini_conv               75770     74355    -1.9
calib conv_first_layer             cpu_conv                 2492015   2052714   -17.6
calib conv_first_layer             gemmini_conv                8309      8549     2.9
calib conv_rect                    cpu_conv                18316698  15403342   -15.9
calib conv_rect                    gemmini_conv               51919     49508    -4.6
calib conv_with_pool               cpu_conv                11620724   9740592   -16.2
calib conv_with_pool               cpu_pool                  254310    196227   -22.8
calib conv_with_pool               cpu_conv+pool           11875034   9936819   -16.3
calib conv_with_pool               gemmini_conv               14291     14746     3.2
calib resadd                       gemmini_cycles               755       673   -10.9  OUT
calib tiled_matmul_os              cpu_cycles               3227510   3217605    -0.3
calib tiled_matmul_os              gemmini_cycles              3800      3936     3.6
calib tiled_matmul_ws              gemmini_cycles              2399      2306    -3.9
calib tiled_matmul_ws              cpu_cycles               3227235   3221706    -0.2
calib tiled_matmul_ws_At           cpu_cycles               1028334   1112066     8.1
calib tiled_matmul_ws_At           gemmini_cycles              1536      1450    -5.6  OUT
calib tiled_matmul_ws_perf         gemmini_cycles             37880     38483     1.6
calib tiled_matmul_ws_perf         ideal                      32768     32768     0.0
held  conv_perf                    gemmini_conv             2178780   1969193    -9.6
held  conv_with_kernel_dilation    cpu_conv                67044825  65617256    -2.1
held  conv_with_kernel_dilation    gemmini_conv               24813     24809    -0.0
held  resadd_stride                cpu_cycles                133978    140073     4.5
held  resadd_stride                gemmini_cycles               961       836   -13.0
held  tiled_matmul_ws_Bt           cpu_cycles               1027183   1110483     8.1
held  tiled_matmul_ws_Bt           gemmini_cycles              1778      1527   -14.1
held  tiled_matmul_ws_full_C       cpu_cycles                899479    896090    -0.4
held  tiled_matmul_ws_full_C       gemmini_cycles              1399      1309    -6.4
held  tiled_matmul_ws_low_D        cpu_cycles                895692    897948     0.3
held  tiled_matmul_ws_low_D        gemmini_cycles              1618      1537    -5.0
```

## Before/after (all changed rows)

```tsv
set	test	metric	RTL	T2d	T2e	delta
calib	calib_micro	mvin_1	67	51	64	13
calib	calib_micro	mvin_32	595	577	579	2
calib	calib_micro	mvout_16	292	301	290	-11
calib	calib_micro	mvout_32	548	589	546	-43
calib	calib_micro	configex_4	36	43	41	-2
calib	calib_micro	configex_16	90	112	84	-28
calib	calib_micro	configex_32	142	208	148	-60
calib	conv	cpu_conv	11621187	9635746	9805728	169982
calib	conv	gemmini_conv	14097	14796	14538	-258
calib	conv_dw	cpu_conv	1128767	1079142	1110576	31434
calib	conv_dw	gemmini_conv	75770	74379	74355	-24
calib	conv_first_layer	cpu_conv	2492015	2000433	2052714	52281
calib	conv_first_layer	gemmini_conv	8309	8721	8549	-172
calib	conv_rect	cpu_conv	18316698	14957098	15403342	446244
calib	conv_rect	gemmini_conv	51919	52984	49508	-3476
calib	conv_with_pool	cpu_conv	11620724	9566632	9740592	173960
calib	conv_with_pool	cpu_pool	254310	232885	196227	-36658
calib	conv_with_pool	cpu_conv+pool	11875034	9799517	9936819	137302
calib	conv_with_pool	gemmini_conv	14291	15571	14746	-825
calib	resadd	gemmini_cycles	755	679	673	-6
calib	tiled_matmul_os	cpu_cycles	3227510	2955003	3217605	262602
calib	tiled_matmul_os	gemmini_cycles	3800	4282	3936	-346
calib	tiled_matmul_ws	gemmini_cycles	2399	2290	2306	16
calib	tiled_matmul_ws	cpu_cycles	3227235	2950925	3221706	270781
calib	tiled_matmul_ws_At	cpu_cycles	1028334	1018280	1112066	93786
calib	tiled_matmul_ws_At	gemmini_cycles	1536	1562	1450	-112
calib	tiled_matmul_ws_perf	gemmini_cycles	37880	38820	38483	-337
held	conv_perf	gemmini_conv	2178780	2026329	1969193	-57136
held	conv_with_kernel_dilation	cpu_conv	67044825	62981561	65617256	2635695
held	conv_with_kernel_dilation	gemmini_conv	24813	25102	24809	-293
held	resadd_stride	cpu_cycles	133978	140272	140073	-199
held	resadd_stride	gemmini_cycles	961	862	836	-26
held	tiled_matmul_ws_Bt	cpu_cycles	1027183	1020171	1110483	90312
held	tiled_matmul_ws_Bt	gemmini_cycles	1778	1503	1527	24
held	tiled_matmul_ws_full_C	cpu_cycles	899479	964283	896090	-68193
held	tiled_matmul_ws_full_C	gemmini_cycles	1399	1405	1309	-96
held	tiled_matmul_ws_low_D	cpu_cycles	895692	823940	897948	74008
```
