# Rocket structure table and calibration numbers

This directory holds the material for the paper's section 3.1: a table that
compares Rocket's structure with gem5's defaults and the DioLlama mapping,
and a paragraph with the measured calibration numbers. Every number in the
paragraph comes, through `render.py`, from the task-19 seal or from the
residual report whose digest `../README.md` prints; the template itself may
hold only the three listed constants.

| File | Role |
|---|---|
| `rocket_shape.tsv` | One row per structure C1-C18: `structure`, `gem5 default`, `Rocket RTL`, `DioLlama mapping`, `approximation`, `probe`, `measured error`, `source:line`, and the table's short cells `table structure`, `table RTL`, `table mapping`. The single source of the table. |
| `rocket_shape.tex` | The compact table, `\label{tab:rocket_shape}`, generated from the TSV. Needs `array`, `booktabs` and `tabularx`; include it once. It has no measured numbers. |
| `section-3.1.tex` | The paragraph with the measured numbers. Generated. |
| `render.py` | Recomputes the numbers, writes the generated parts and checks all files. |

`render.py` generates the `measured error` column of the TSV,
`rocket_shape.tex`, `section-3.1.tex` and the block between the `render.py`
markers in `../README.md`.

## Commands

```sh
python3 -B render.py --evidence E          # recompute and write the generated parts
python3 -B render.py --evidence E --check  # recompute and fail on any difference
python3 -B render.py --self-test           # refuse known faults on synthetic copies
python3 -B render.py --evidence E --dry [--profile P]  # dry check, writes nothing
```

`--dry` recomputes every number from the seal and renders the files in
memory. It writes nothing and prints only `ok` or the first problem: keys,
the 8 and 12 kernel rows, aligned and unaligned pairs, Gemmini and probe
counts, the baseline count, and every probe the table names. Placeholders
in the files are not a problem for `--dry`. `--profile` names the public
profile when it is not yet at `../rocket-v2.json`.

`E` is the `rocket-cpu-calibration` evidence root. Without
`E/sealed/summary.json` the tool prints that task 19 has not sealed and
exits with code 2; it computes and prints no number. Other refusals exit
with code 1 and name the cause.

## What the tool checks

Seal and identity:

* `sealed/checksums.sha256` lists exactly the summary and its evidence, with
  the same digests.
* `../rocket-v2.json` equals the sealed profile. The profile's evidence
  digest matches the evidence list. The profile is the single-core 1 GHz SE
  profile.
* The seven judgments (`probes`, `train`, `gemmini-dev`, `parity-train`,
  `gemmini`, `parity-held`, `held`) are present, passed, and agree with the
  profile's gates.
* `configs/soc/riscv_gemmini_se.py` hashes to the `P_sha256` of every sealed
  candidate record read, so the D/profile line numbers refer to the file the
  measurements were built from.

Numbers, recomputed from the raw records:

* Each row's model and RTL cycle counts are read again from the `record.json`
  files it names. Each record must hash to its sealed digest and report a
  1 GHz clock; an RTL record must lie under `measure/rtl/all/rtl/`. The two
  step-28 first-touch probes differ: the model side is a `run.json` whose
  sealed `config.json` must have a 1000 ps clock period, and the RTL side is
  `../reference-dram-first-v1.json` with its sealed digest. The
  row's ratio and errors are recomputed with the judge's `ratio`.
* Counts, passes, signed geometric means and maximum absolute errors are
  recomputed with the judge's `stats` and must equal the sealed values.
  Probes and Gemmini use their gated rows; held-out kernels use all rows
  and have no gate.
* SE/bare-metal pairs are recomputed from their records, aligned and
  unaligned. The unaligned maximum is the largest absolute difference
  relative to the bare-metal count over all 20 kernels. The README block
  names its kernel and cycles, and separately the largest difference in
  cycles and the training-only maximum; the two maxima are never one figure.
* The Gemmini before value is recomputed: the baseline result that the
  Gemmini stage sealed is read, each of its rows for the 28 gated Gemmini
  keys is recomputed from its pre-calibration and RTL records (digests from
  that result), and the passing rows must equal its pass list and its `B0`.
* The weight-stationary difference is recomputed: for each gated row of the
  programs in the sealed `ws.jsonl`, the SE and bare-metal cycles are read
  from their records, must equal the timed rows of `ws.jsonl`, and their
  differences must equal the sealed and the profile's `ws_delta_cycles`.
  The maximum is taken over these recomputed differences.
* The residual parts in the paragraph (total, L1 data-cache part, return
  parts, unknown rest) come from the section-4 table of
  `E/retries/21/is6/report.md` whose heading carries the model and RTL cycles
  of the held-out kernel with the largest error; the parts must add up to the
  total and the total to that kernel's difference. That report and the
  mechanism report `E/retries/21/is6-2/report.md` must exist and hash to the
  digests `../README.md` prints. The reports are not part of the seal.
* Each of the 8 training and 12 held-out kernels is joined with its aligned
  and unaligned SE pair. A missing kernel, a missing pair or a different
  count is refused. The README block lists every kernel in name order with
  RTL and model cycles, signed error and both SE-BM differences, followed
  by the aggregates. The paragraph names the kernel with the largest error
  in each split.

Files:

* The TSV holds exactly C1-C18 in order, with no empty field and with
  well-formed `source:line` locators whose first entry is a gem5 tree.
* D locators are resolved in this repository: each range must lie within
  its file and contain one of the anchors `render.py` lists for that row
  (`ANCHORS`, e.g. `RocketBTB(numEntries=28, associativity=28)` for C9), and
  each anchor must lie in a cited range. Locators into the other trees are
  checked for form only; they were read by hand (see the audit below).
* The `gem5 default` cells of the TSV equal the values gem5 ships (the
  `DEFAULTS` table in `render.py`), which also supplies the table's default
  column.
* The full text of every authored TSV cell, short cells and locators
  included, and of the table and paragraph templates must hash to `AUTHORED`
  in `render.py`. This does not prove a statement right; it refuses any edit
  since the reviewed version, which must then be reviewed and the digest
  updated with it. Every number of a short cell must also occur in the row's
  long cells.
* `rocket_shape.tex` equals the table generated from the TSV, including its
  caption and note, and the class column follows the TSV's approximation
  class.
* There is exactly one `\label{tab:rocket_shape}` and no duplicate label.
* The "Calibration limits" section of `docs/studio/index.md`, which the
  Studio calibration tooltip names, has one top-level list item per entry of
  the sealed profile's `limitations`. Only the count is checked, not the
  wording.
* The generated parts equal a fresh rendering. Digits written into the
  paragraph template outside its slots must be one of three listed
  constants (1 GHz, 5%, 500 MHz) with its source; a decimal such as `95.75`
  or `.75` is one token and is refused. Spelled-out counts in the template are not
  checked.
* No task-19 placeholder (`TOKEN` in `render.py`) remains in this directory
  or in `../README.md`, and no `TBD` in the TeX or TSV files.

The self-test builds a valid synthetic seal and requires it to pass and to
pass `--dry`. It then requires each of these faults to be refused: an L1
data cache default of 16 KiB in the TSV or in the table; 6 instead of 28
BTB ways in the table; 74 instead of 2 cycles in the table note; 287 BTB
entries in a long TSV cell; 6 ways in a short TSV cell; a profile locator
beyond the end of the file; a profile locator whose range lacks the row's
constants; a profile file other than the sealed one; an RTL record at
500 MHz, a 500 MHz profile and a first-touch run at 500 MHz; a changed
first-touch reference; a deleted table row, sealed row, source locator or
record; an edited summary; a duplicate label; an unresolved placeholder in
the README or the TSV; a number added to or changed in the paragraph; a
missing or altered accounting or mechanism report; a baseline pass list
longer than its passing rows; a WS difference that its records do not give;
a deleted or altered held-out row; a deleted held-out SE pair; an altered
held-out row in the README block; a limitation deleted from the Studio
docs; and a missing seal. Two template cases require `95.75` and `95` in
place of a slot to be refused. It works in a temporary directory and does
not touch this directory or `E`.

## Default-column audit

The `gem5 default` column holds only values that gem5 itself ships, never
a project setting or a historical experiment. U is the peeled gem5
`v26.0.0.0` commit `fed0e07e930fecf1e73dce94dd44e69a5bf70c46`. F is the gem5
fork at `86af9e3ed446d819a28e975fcf9898cf413aee4a`, the qualified build's
gitlink. The defaults are those of
RISC-V Minor with the classic `--caches --l2cache` example, not the
example's implicit CPU choice.

* C1-C8: `src/arch/riscv/RiscvCPU.py:60-61` derives the core from
  `BaseMinorCPU`. The fork adds cache classes and opt-in switches but leaves
  the cited default FU declarations and pool unchanged. `opLat` is pipeline
  depth, `issueLat` the minimum independent issue interval. An operand's
  relative latency is a consumer offset, not an extra producer stage
  (`F/scoreboard.cc:254-260`).
* C9-C11: Minor selects TournamentBP. `BranchPredictor` selects SimpleBTB
  (4096 entries, associativity 1), not MultiLevelBTB.
* C12-C16: `configs/deprecated/example/se.py:133-140,192,286-289` reads the
  common options, builds the system crossbar and calls `config_cache`.
  `configs/common/CacheConfig.py:60-75,112-121,130-159` chooses the generic
  classes and applies size and associativity. `Options.py:186-199` gives
  capacities, ways and line size. `Caches.py:52-78` gives tag, data,
  miss-response and MSHR settings. `src/mem/cache/Cache.py:86-103,131-133`
  requires these inputs without defaults; the example supplies them. The
  three latency fields are not a hit or miss latency. `src/mem/XBar.py:159-196`
  gives bus widths. These files are byte-identical in U and F.
* C17: U has no RoCC busy interlock; the fork adds `src/arch/riscv/rocc.cc`.
  "Not modeled" refers to the accelerator interlock, not ordinary fences.
* C18: the RISC-V TLBs include walkers, but SE's process page table does not
  time a hardware walk.

The 9-15 cycle page-walk cost in C18 is an estimate for an uncontended Sv39
walk to a 4 KiB page with cached upper levels, not a measurement or a bound.
The two accelerator constants in C17 (37 and 12 cycles) were measured at
500 MHz on the 16-by-16 INT8 array; they are not 1 GHz results.

## Source key

Ranges are inclusive. A comma continues the same file. For files identical
in U and F a U locator covers both.

| Prefix | Resolution |
|---|---|
| U, F | The two gem5 trees above. `BaseMinorCPU.py`, `execute.cc`, `scoreboard.cc`, `fetch1.cc`, `lsq.cc`, `rocket_tsi.cc` are in `src/cpu/minor/`. Predictor files including `ras.cc` are in `src/cpu/pred/`. `XBar.py` is in `src/mem/`, `cache.cc` in `src/mem/cache/`. RISC-V files are in `src/arch/riscv/`. `se.py` is in `configs/deprecated/example/`; `Options.py`, `Caches.py`, `CacheConfig.py` are in `configs/common/`. |
| D | DioLlama at commit `9912e67bf4a4b356c2847e65cfc2616736d445cd`: `profile` = `configs/soc/riscv_gemmini_se.py`, whose SHA-256 `91a8d6bba7fc6366f7785045507f3a52f2319766ad83ec7cbb612ffcca598058` is the `P_sha256` of every sealed candidate record; `NpuBridge.py` and `rocc_frontend.cc` are in `simulator/bridge/gem5/`. |
| R, S, T | rocket-chip `src/main/scala/` `rocket/`, `subsystem/`, `tile/`. |
| H | rocket-chip `hardfloat/src/main/scala/`. |
| L | sifive-cache `design/craft/inclusivecache/src/`. |
| Y, A | Chipyard `generators/chipyard/src/main/scala/config/` and `generators/gemmini/src/main/scala/gemmini/`. |
| I, DS | testchipip `src/main/resources/dramsim2_ini/` and Chipyard `tools/DRAMSim2/`. |
| E500 | Historical 500 MHz device evidence of the main checkout: `.omo/rtl/calib-t2/dma-counters-rtl.log` and `.omo/rtl/calib-t2c/micro-tap.log`. |

Earlier revisions cited F line numbers of `587f7293a9`. Four cited files
changed before `86af9e3ed4` (`BaseMinorCPU.py`, `rocket_btb.cc`,
`rocket_btb.hh`, `rocket_tsi.cc`), all by insertions outside the cited
ranges; every F range now gives the line numbers of `86af9e3ed4` and has the
same content as before.

The RTL trees are the pinned Chipyard 1.10.0 checkout listed in
`../rtl/sources.lock`. A locator is not a record hash. The probe column names
diagnostic links only: C1 uses width-sensitive probes owned by C2 and C8,
and C15 and C16 share memory-path probes with other rows. Do not count a
probe twice or attribute its whole time to one row.

A row's class states structural fidelity within its written scope.
`Same` means the listed properties agree, not that elapsed times match.
`Approximate` means a simplified mechanism; `out of scope` an omitted effect.
