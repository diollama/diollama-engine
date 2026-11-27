# T2f: what held up the last two rows

**26/28 gates pass. Neither miss closed.** HEAD `4eff31e` (gem5 `1ad476fc2b`) remains the release model. A new 27-guest run reproduced all 60 measurements byte-for-byte against T2e, including all held-out and CPU rows. No release source, geometry, test, timer, tolerance or binary was changed.

| Gated region | RTL | HEAD | Ten-primary gem5 control | HEAD error | Extra cycles needed just to enter tolerance |
|---|---:|---:|---:|---:|---:|
| resadd | 755 | 673 | 673 | −10.9% | 45 |
| tiled_matmul_ws_At (quiet) | 1,536 | 1,450 | 1,450 | −5.6% | 10 |

**Finding:** the RTL queues work *inside* the L2 after accepting it. The shortfall is not explained by too few modeled A-channel wait cycles. In At the L2 serves 21 beats from the *next* load before finishing the first. In warm scaled resadd, 75% of all writer ID-cycles elapse between L2 A acceptance and the SourceD grant, even with zero directory misses or probes. These are different phenomena. Adding a constant to cache hits, reads or Put acknowledgements would conflate them.

## What was measured

`tap.sh` links `l2-tap.cc` against the existing Verilated archive, without regenerating the DUT. It uses the same falling phase and one sample per 500 MHz target cycle as T2e. It runs `.omo/rtl/bins/resadd`, `.omo/q-RTL/tiled_matmul_ws_At`, and the T2b `resadd-RTL/resadd-probe` with the original DRAMSim2 INIs. All three ran to `$finish`. Separate guest logs and contiguous cycle samples are alongside this report. `replay.py` matches A first-beat acceptance → SourceD grant → last L2 D fire by source ID **and reuse generation**, not by global FIFO order. D fire is `s3_valid_d && s3_valid` (`SourceD.scala:230–242`), not just `valid`, nor necessarily stage 4 retirement. The reader ID pop is sampled separately. These interfaces do not have the same timestamp.

`SocmCalibConfigs.scala:8–12` selects one Rocket and the Gemmini-width system bus. The generated `*.l2.json` gives **one** cache bank, 64-byte blocks, 8 ways, physical set bits 6–15 (1,024 sets), and eight **8-byte** SRAM subbanks. `InclusiveCacheBankScheduler.sv` has 128-bit inner D and 64-bit outer D. For an inner beat the bank mask is the two-lane mask shifted by `2*beat`. `BankedStore.scala:74–80,92–106,120–163`: SinkC > SourceC > SinkD > SourceD write > SourceD read; higher *requested* masks block, even if not all those requests win. With actual contenders as inputs the decoder predicts ready for **every valid SourceD read and write checked**: 491/491 stock resadd, 484/484 warm probe, 797/797 At. This tests the conflict rule, not whether gem5 produces those contenders.

`Parameters.scala:118–124,160–165,292–299`, confirmed by the generated scheduler, SinkA and ListBuffer widths: 40 memory cycles used to **size** resources, not a 40-cycle access penalty. Ten general MSHRs plus one BC and one C; 28 shared secondary entries; 40 Put lists and 40 Put beats. `Scheduler.scala:104–130,163–198,212–270`: allocate the lowest free eligible MSHR for a new set, queue a matching set, possibly bypass on reload, arbitrate eligible schedules round-robin. A probe, fill or directory update may also require a schedule; a queued request does not imply a full bank. `Directory.scala` registers the lookup, allows write bypass, and arbitrates the directory. `MSHR.scala:188–208,607–634` can require an owner probe even on a tag hit. `SourceD.scala:87–145,189–242,270–293` holds a multibeat request through the last stage-1 beat; if stage 2 cannot advance, this affects later grants, including Puts.

| Sample window (target clocks, inclusive) | Peak general MSHRs / queued secondaries / Put lists | Inner A valid, not ready | SourceD bank-denied read / write edges | Directory hits / misses¹ | Probe grants | L2 D valid, not ready |
|---|---:|---:|---:|---:|---:|---:|
| resadd, 171069–171825 | 9 / 16 / 16 | 0 | 10 / 2 | 57 / 3 | 1 | 217 |
| scale=2 rep=2, 213690–214400 | 8 / 16 / 16 | 0 | 7 / 0 | 51 / 0 | 0 | 217 |
| At, 1828126–1829400 | 10 / 7 / 3 | 0 | 5 / 1 | 164 / 0 | 30 | 64 |
| At through first load's last reader beat, 1828126–1828230 | 9 / 7 / 0 | 0 | 1 / 0 | 20 / 0 | 11 | 8 |

¹ Counts of valid directory-result fanouts including CPU activity, not a hit/miss classification of every DMA request. Same-tag secondaries can reuse metadata. Sample windows include drain; not all clocks in the first three windows are inside the benchmark timers. Counts in different columns overlap.

## Quiet At: account for the missing beats

Clocks relative to raw LOOP_WS acceptance (1828126). T2e's RTL reader reservations span **10–38** for the first weight load; the 23 corresponding A handshakes occur at **15–43**. These are not 23 misses. On L2 D, first fire is **19**, final beat for that group **98**; the same final source (reader ID 5, reused) pops at the Gemmini end at **104**. The 80 L2 clocks 19–98 split exactly:

* **52** accepted D beats for the first load.
* **21** accepted D beats for eight younger Gets from the following load. No CPU D beat in this interval.
* **6** valid beats held by downstream backpressure; **1** clock with no valid beat.

The first three A requests target set 207, the next three set 208. Set 209 gets its first grant before the last set-207 request. The two late first-group requests, #21 and #23, arrive at 38/43 and receive grants at 92/94. HEAD's `ctl-model-tiled_matmul_ws_At/timing.json` has the same useful spans and 52 envelope beats. Its first 23 callbacks arrive in issue order **16–44**, before callback #24. `GemminiDevice.cc:782–815` books each whole envelope onto D at callback time; last modeled beat **67**, first load retirement **73**, vs RTL **104/110**. A second load is present in *both* systems, but only RTL intersperses it in this return sequence. The single SRAM read denial cannot serve as a 37-clock startup penalty.

## Resadd: dwell before grant, not a slow ack

The warm probe independently printed **715 cycles, 7,049 reader ID-cycles and 2,007 writer ID-cycles** (`resadd-probe.log`, scale=2 rep=2); do not substitute it for the stock 755-cycle gate. Matched all 49 Puts (48 partial, one full):

| Sum over Puts, ID-cycles | Stock | Warm scale=2 |
|---|---:|---:|
| L2 first A fire → SourceD grant | 1,616 | 1,507 |
| SourceD grant → L2 D ack fire | 104 | 101 |
| L2 first A fire → L2 D ack fire | 1,720 | 1,608 |

In the warm case **37/49** Puts take the same-set queue without direct bypass. **399** writer ID-cycles are outside these L2 endpoints. They are not another penalty to add to the timer. The guest's 2,007 is an integral over simultaneous IDs; neither 1,507 nor 399 measures serial delay to the fence. Stock ack stalls on valid Put D: **zero**. The warm reader sees **235** valid-but-not-ready input edges, and its output towards the scaler sees **207**. On At these totals are 73 and **zero**. `DMA.scala:84–96,290–296` and `BeatMerger.scala:63–70,98–105` connect the local receiver to TL D ready. The warm case does not need any miss, probe, or A denial to build a long internal queue. Stock has three directory misses; its layout, mixture and host setup are not interchangeable with the warmed probe.

## Models tried and decision

1. **Capacity only, end-to-end gem5.** `slots.py` runs the original scalar calibration configuration with ten demand-usable L2 MSHRs instead of 32, without changing targets per MSHR or hit latencies. Both intended settings and exit-zero guests are in `slots-*/{config.ini,simout.txt}`. Neither timer changed by one clock. Classic miss slots do not impose a same-set queue on hits.
2. **Set scheduler and SourceD, fixed-input experiment.** `replay.py` takes accelerator first-A times/addresses/sizes, not the RTL grant order. It models lowest-free general MSHR allocation, per-set FIFO, ready same-tag reload, round-robin arbitration and continuous per-envelope stage-1 beat occupancy for both Gets and Puts. The hit path has two edges from accepted primary to eligible grant (`Directory` registered lookup then MSHR metadata); same-tag reload can compete the next edge. It assumes resident lines without owners and a ready consumer. This is an isolated hit-path model, not a coherent guest run. In At it predicts the final first-group grant at **91 vs 94**, but only **3/23** grant timestamps match, mean absolute error **8.17** clocks, and it predicts a different last request (#21 instead of #23). The trace has 11 probe grants in that window. A close group tail does not validate the service order.
3. **Condition on the real stage-2 ready signal.** Hold stage 1 on sampled `!s2_ready`, leaving the replay's request selection independent of observed grants. For warm resadd, predicted A→grant summed over Puts rises **506 → 1,232**, vs **1,507** observed; mean absolute grant error over all 165 requests drops **26.02 → 6.46** clocks. Stock: **531 → 1,421** vs **1,616**, error **26.82 → 4.80**. In At first-load error does not improve (8.78). This control shows why assuming a free-running port fails. It is **not** an implementable timing oracle: ready itself depends on what the scheduler sent.

**Do not ship any of these as the fix.** The bank decision is validated given contenders, but neither their eligibility nor downstream progress is sufficiently predicted. The bridge already performs real coherent reads/owner clean and partial Put routing (`gemmini_rocc.cc:409–560`). Its callback represents completed coherent work, not a new SinkA request; starting another complete L2 service there would charge some work twice. The NPU's scaled path already holds D according to its local scaler (`GemminiDevice.cc:816–848`), but callback order fixes how far that backpressure reaches. Restoring the measured return order requires coupling directory/probe completion and SourceD beat grants to receiver ready **before** future D service is reserved. The evidence supports that interface distinction, not a row-specific delay or a general proof that no cache model can close the gates.

## Verification and artifacts

* Fresh unchanged-HEAD run, `.omo/cal/t2f-head`: **27/27** process exits zero and semihosted application exits zero (`cal.log`, each guest's `simout.txt`). Scalar `--rocket --bare-metal --caches --clock 500MHz --iocache-latency 1`, quiet tiled binaries. Full, unmodified **60-row** comparator output: [compare.txt](compare.txt); exit **1** for residual timing, byte-identical to T2e. **All held-out deltas zero** (including stride resadd 836, Bt 1,527, full_C 1,309, low_D 1,537, dilation 24,809 and conv_perf 1,969,193). No previously passing gate moved.
* Release source unchanged, so no new verify-npu, stock SE or stock baremetal run claimed. Existing HEAD receipts are T2e `verify-bank.log` (**7/7 each compiler**) and `.omo/cal/t2e-bank-final-{se,bm}` (**44/44 each**). No FS test or operation on the FS copy. No commits.
* Reproduce: `bash .omo/rtl/calib-t2f/tap.sh build`, then invoke the same script separately with `resadd`, `resadd-probe`, `tiled_matmul_ws_At`; `python3 -I .omo/rtl/calib-t2f/replay.py`. `replay.txt` contains the counters and grant orders. The private observer executable was removed; small samples, runner, sources, and guest receipts were retained. No changes to Chipyard or Docker Desktop.

## Full comparison (RTL cycles / HEAD cycles / error %)

All 60 deltas from T2e are zero. Micro points shown in ascending n. CONFIG and n=1 are diagnostics; the other 18 micro points are gated. Application CPU/ideal and held-out measurements are not gated.

| calib_micro | n=1 | n=4 | n=16 | n=32 |
|---|---|---|---|---|
| mvin | 67 / 64 / −4.5 | 103 / 101 / −1.9 | 314 / 305 / −2.9 | 595 / 579 / −2.7 |
| mvout | 49 / 50 / +2.0 | 99 / 98 / −1.0 | 292 / 290 / −0.7 | 548 / 546 / −0.4 |
| configex | 15 / 17 / +13.3 | 36 / 41 / +13.9 | 90 / 84 / −6.7 | 142 / 148 / +4.2 |
| ws_compute | 99 / 96 / −3.0 | 195 / 192 / −1.5 | 579 / 576 / −0.5 | 1091 / 1088 / −0.3 |
| ws_accumulate | 84 / 84 / 0.0 | 132 / 132 / 0.0 | 324 / 324 / 0.0 | 580 / 580 / 0.0 |
| mvin_acc | 103 / 101 / −1.9 | 296 / 293 / −1.0 | 1065 / 1061 / −0.4 | 2106 / 2101 / −0.2 |
| mvout_acc | 68 / 69 / +1.5 | 144 / 144 / 0.0 | 453 / 453 / 0.0 | 873 / 878 / +0.6 |

| Set | Test | Metric | RTL | HEAD | Error % |
|---|---|---|---:|---:|---:|
| calib | conv | cpu_conv | 11621187 | 9805728 | −15.6 |
| calib | conv | gemmini_conv | 14097 | 14538 | +3.1 |
| calib | conv_dw | cpu_conv | 1128767 | 1110576 | −1.6 |
| calib | conv_dw | gemmini_conv | 75770 | 74355 | −1.9 |
| calib | conv_first_layer | cpu_conv | 2492015 | 2052714 | −17.6 |
| calib | conv_first_layer | gemmini_conv | 8309 | 8549 | +2.9 |
| calib | conv_rect | cpu_conv | 18316698 | 15403342 | −15.9 |
| calib | conv_rect | gemmini_conv | 51919 | 49508 | −4.6 |
| calib | conv_with_pool | cpu_conv | 11620724 | 9740592 | −16.2 |
| calib | conv_with_pool | cpu_pool | 254310 | 196227 | −22.8 |
| calib | conv_with_pool | cpu_conv+pool | 11875034 | 9936819 | −16.3 |
| calib | conv_with_pool | gemmini_conv | 14291 | 14746 | +3.2 |
| calib | resadd | gemmini_cycles | 755 | 673 | −10.9 |
| calib | tiled_matmul_os | cpu_cycles | 3227510 | 3217605 | −0.3 |
| calib | tiled_matmul_os | gemmini_cycles | 3800 | 3936 | +3.6 |
| calib | tiled_matmul_ws | gemmini_cycles | 2399 | 2306 | −3.9 |
| calib | tiled_matmul_ws | cpu_cycles | 3227235 | 3221706 | −0.2 |
| calib | tiled_matmul_ws_At | cpu_cycles | 1028334 | 1112066 | +8.1 |
| calib | tiled_matmul_ws_At | gemmini_cycles | 1536 | 1450 | −5.6 |
| calib | tiled_matmul_ws_perf | gemmini_cycles | 37880 | 38483 | +1.6 |
| calib | tiled_matmul_ws_perf | ideal | 32768 | 32768 | 0.0 |
| held | conv_perf | gemmini_conv | 2178780 | 1969193 | −9.6 |
| held | conv_with_kernel_dilation | cpu_conv | 67044825 | 65617256 | −2.1 |
| held | conv_with_kernel_dilation | gemmini_conv | 24813 | 24809 | −0.0 |
| held | resadd_stride | cpu_cycles | 133978 | 140073 | +4.5 |
| held | resadd_stride | gemmini_cycles | 961 | 836 | −13.0 |
| held | tiled_matmul_ws_Bt | cpu_cycles | 1027183 | 1110483 | +8.1 |
| held | tiled_matmul_ws_Bt | gemmini_cycles | 1778 | 1527 | −14.1 |
| held | tiled_matmul_ws_full_C | cpu_cycles | 899479 | 896090 | −0.4 |
| held | tiled_matmul_ws_full_C | gemmini_cycles | 1399 | 1309 | −6.4 |
| held | tiled_matmul_ws_low_D | cpu_cycles | 895692 | 897948 | +0.3 |
| held | tiled_matmul_ws_low_D | gemmini_cycles | 1618 | 1537 | −5.0 |
