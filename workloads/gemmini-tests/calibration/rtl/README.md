# One Rocket at 1 GHz

This is a Verilator reference, not a silicon measurement or a timing-closure
claim. The model uses Chipyard 1.10.0, one RV64GC big Rocket with a blocking
D-cache, and Gemmini `baselineInferenceConfig` (INT8, 128-bit DMA). The
1 ns testbench period is distinct from the host time and the DTS timebase.
The synchronous tile taps sbus. Rocket publishes `bootFreqHz` separately
in its CPU node, so the config sets this metadata as well. The generated
combiner connects both sbus sinks, pbus, mbus, cbus and fbus to uncore.
The last two inherit the uncore period without a separate frequency request.
The harness's separate serial clock is not the CPU clock.

## Build from a source export

Run at the repository root on macOS arm64 with Rosetta for the locked
x86-64 firtool. Install Xcode command line tools, Homebrew OpenJDK 17, GNU
make, gnu-sed, findutils, coreutils, dtc and Verilator. See `sources.lock`
for the exact tested tool versions and file hashes. Use a new, short path
without spaces; a nonempty directory is rejected.

```sh
R=workloads/gemmini-tests/calibration/rtl
DEST=$(mktemp -d)
bash "$R/build.sh" "$DEST"
python3 "$R/verify.py" "$DEST"
python3 "$R/verify.py" "$DEST" --self-test
```

The checkout follows only the listed gitlinks in their pinned parents'
`.gitmodules`. The Chipyard Scala project compiles generators even when
they are not instantiated. FireSim supplies `targetutils` to hardfloat
and mempress; loading all of FireSim would also resolve `sbt-ghpages`,
`sbt-site` and `sbt-unidoc`, unavailable on Maven Central at the pinned
versions. The local sbt project uses the original targetutils sources.
The simulator test harness reads an empty queue at startup; a one-line
guard keeps the Verilator testbench from exiting abnormally.
For this Rocket-only configuration `PLATFORM_OPTS=--assert` selects the
upstream non-CVA6/non-NVDLA flags directly instead of using `grep -P`.

The original IBM `rocc-software` gitlink is no longer publicly fetchable.
The build verifies that gitlink, then takes the byte-identical Apache-2.0
`src/xcustom.h` from UCB's restoration and checks its SHA-256.
The program patch is separate. The historical `tiled_matmul_ws_full_C`
uses `full_C=false` and is **not** a full-width validation. The patch
template preserves two original trailing spaces/runs; the build checks
the Git blob before and after applying it. Use `DEST/tests` with this
repository's Makefile and headers, not the generated Gemmini include tree.

## Cross tools for building ELFs

The public recipe is `docker/gem5-dev.Dockerfile` (hash in `sources.lock`).
The tested Ubuntu 24.04 linux/arm64 base matches `ubuntu:noble-20261120.1`
by rootfs diff ID `sha256:b36fd2f8685339f2e948335d6a25fd6fed0b7370c7bbf7a68f600d701eca682e`.
To pin the platform manifest and direct package versions, use this
Dockerfile filter from the repository root. The original image installed
packages on 2026-12-16 UTC. Use an Ubuntu archive snapshot for that date
if the live archive no longer provides these versions. Do not substitute
new versions silently. This locks the cross tools, not every transitive
package or the resulting image ID.

```sh
sed -e 's|^FROM ubuntu:24.04$|FROM ubuntu@sha256:0441d7a15b4d567b3e581c598cea45bd2f38cb2834c3b706550c8bebf075064f|' \
    -e '/^        build-essential /,/^        gcc-riscv64-linux-gnu /d' \
    -e '/^    \&\& rm -rf/i\
        build-essential=12.10ubuntu1 ca-certificates=20261130ubuntu0.24.04.1 git=1:2.43.0-1ubuntu7.5 m4=1.4.19-4build1 \\\
        scons=4.5.2+dfsg-1 cmake=3.28.3-1build7 ninja-build=1.11.1-2 pkg-config=1.8.1-2build1 \\\
        gcc-riscv64-unknown-elf=13.2.0-11ubuntu1+12 binutils-riscv64-unknown-elf=2.42-1ubuntu1+6 picolibc-riscv64-unknown-elf=1.8.6-2 \\\
        python3=3.12.3-0ubuntu2.1 python3-dev=3.12.3-0ubuntu2.1 python-is-python3=3.11.4-1 zlib1g-dev=1:1.3.dfsg-3.1ubuntu2.3 \\\
        libprotobuf-dev=3.21.12-8.2ubuntu0.4 protobuf-compiler=3.21.12-8.2ubuntu0.4 libgoogle-perftools-dev=2.15-3build1 \\\
        libboost-all-dev=1.83.0.1ubuntu2 libhdf5-dev=1.10.10+repack-3.1ubuntu4 libpng-dev=1.6.43-5ubuntu0.7 libelf-dev=0.190-1.1ubuntu0.2 \\\
        gcc-riscv64-linux-gnu=4:13.2.0-7ubuntu1 g++-riscv64-linux-gnu=4:13.2.0-7ubuntu1 binutils-riscv64-linux-gnu=2.42-4ubuntu2.12 \\\
        gcc-13-riscv64-linux-gnu=13.3.0-6ubuntu2~24.04.2cross1 g++-13-riscv64-linux-gnu=13.3.0-6ubuntu2~24.04.2cross1 \\' \
    docker/gem5-dev.Dockerfile |
  timeout -k 30s 3h docker build --platform linux/arm64 \
    --build-arg DEBIAN_FRONTEND=noninteractive -t rocket-cross -f - .
```

Both `lib/rv64imafdc/lp64d` and `lib/release/rv64imafdc/lp64d` under
`/usr/lib/picolibc/riscv64-unknown-elf` link to `../rv64iafd/lp64d`.
Verify GCC 13.2.0 (unknown-elf), GCC 13.3.0 (linux-gnu) and both GNU ld
2.42. In the cross environment with the repository and `DEST` mounted:

```sh
make -C workloads/gemmini-tests GEMMINI_TESTS="$DEST/tests" OUT="$DEST/elf" \
  PRECISION=int8 DATAFLOW=both QUIET_TILED=1 RTL=1 TESTS=mvin_mvout LOCAL_TESTS=
```

## Run

```sh
bash "$R/run.sh" "$DEST" "$ELF" "$DEST/sample.log"
bash "$R/trace.sh" "$DEST" "$ELF" "$DEST/debug.log"
```

Use fresh log names. Both invocations use one Verilator thread, seed 1,
the two locked DRAMSim2 ini files and a 200 million cycle watchdog.
Each launch uses a new empty directory recorded in `LOG.cwd`; all log
and VCD paths are absolute and outside that directory.
`LOG.stdout` and `LOG.stderr` are raw streams. `LOG` includes both and
`RTL_EXIT`, elapsed host seconds and seed. Only guest ROI counters measure
model cycles. `LOG.vcd` covers reset through exit, including the ROI;
reserve disk space and use the diagnostic build for short probes only.

`q rtl` extracts `stdout.txt` from `rtl.log.stdout` without normalizing
whitespace or line endings. Only the initial `[UART] UART0 is here
(stdin/stdout).` line and the final four-line Verilator 5.046 report
(`- /…/TestDriver.v:…: Verilog $finish`, simulation report banner,
finish/walltime/speed, CPU/threads/allocation) go to `rtl.log.host`.
Both boundaries are mandatory. No interior lines are filtered; even the
byte immediately before the report belongs to the guest. The judge
reconstructs this split from the raw stream and checks both sidecars.
`rtl_stdout_sha256` and `rtl_host_sha256` attest each run separately.
Only the guest `stdout_sha256` must repeat across builds, alongside
the ELF, successful exits, counter observations and cycle checks.

## Parallel collection and recovery

After sourcing the calibration environment, run `q rtl all` and then
`q rtl all --rebuild`. The default is 12 workers; `--workers 1` runs
serially. The collector reserves two logical CPUs, rejects nonpositive
limits and requires at least three CPUs. Each Verilator process keeps
its four-hour watchdog with a 30-second kill grace. `--wall-seconds`
sets a separate deadline for the batch (default 43200, not per worker).
For `q rtl probes --trace`, budget space for simultaneous full VCDs
and reduce the worker count as needed.

For full traces on Python 3.14 with `compression.zstd`, use
`RCC_VCD_ZSTD=1 q rtl probes --trace` and keep that setting on resume.
Only the supervisor compresses the waveform pipe. Verilator receives the
same flags and environment as before. `rtl.log.streams.json` records byte
counts and SHA-256 for both `vcd` (original) and `vcd.zst` (stored).
The collector verifies the stored file and streams its decompressed bytes
through the original hash check at seal, resume and final publication.
Use `zstd -dc rtl.log.vcd.zst` to read the original VCD. Standalone
`trace.sh` and the default batch mode still write uncompressed VCDs.

The standalone shell entry points and `q rtl` use the same simulator
argument builder in `launch.py` (Python 3.12+). In a batch, `run.sh` and
`trace.sh` identify the mode but are never executed. The collector feeds
the verified launcher bytes directly to isolated Python on stdin. It
resolves the interpreter at preflight, checks its hash and executes the
open binary via an inode or descriptor path. Neither watchdog invokes
`timeout`: the collector bounds the supervisor, which launches Verilator
directly and enforces the four-hour limit.
`runner.command.json` and `LOG.streams.json` record the actual argument
vectors and explicit environments of the supervisor and simulator. The
only common variables are `LC_ALL=C` and `PATH=/usr/bin:/bin`; the
supervisor also gets the capture flag, the simulator its private temp paths.
Preflight binds the entry points for that mode, launcher, `sources.lock`,
its `input` files, `inputs.sha256`, simulator, all ini files and ELFs.
Each simulation has its own session and empty working and temporary directories.
The supervisor creates private copies relative to open job and directory
descriptors, hashing the bytes as it copies them. On macOS, it creates
the staging file without write permission, syncs and closes the writer,
then reopens it read-only with `O_NOFOLLOW` and checks the inode.
It sets `UF_IMMUTABLE` before `fclonefileat` so the APFS execution clone
inherits that flag at creation. A writable mapping of the staging inode
cannot modify the clone. Filesystems without this support fail closed.
On Linux the supervisor seals a memfd against writes, growth and shrinkage.
Only read-only handles remain through verification and execution. The
supervisor checks its descriptor table and clears the macOS clone flags
only during cleanup. The simulator and ELF arguments identify the
files themselves, not names inside replaceable staging directories.
DRAMSim receives the pinned ini directory. The supervisor checks its entries
against the original handles and rehashes the open files before and after
execution. `elf_feed` records the program name, actual ELF argument and
digest measured on that handle immediately before launch. The
collector checks any literal `Starting ` operation banners against the
expected ELF, compares hashes against the expected inputs, checks the
source files before and after each launch, and rechecks the batch before
publishing. On timeout the supervisor signals the entire group, escalates
to KILL after 30 seconds if needed, and checks for group disappearance.
The outer watchdog allows 40 seconds for this cleanup.

The supervisor delivers its captured console bytes and stream hashes to
the collector through a dedicated pipe. `LOG.streams.json` is a diagnostic
copy, not the source of the measurements. The supervisor opens all logs
and the optional waveform exclusively before starting the simulator.
Verilator opens `/dev/fd/N` on an inherited pipe, never the saved VCD.
The supervisor hashes and counts each chunk before writing it to disk.
At seal and resume the collector streams the saved file once to compare
its digest and size against the producer observation. It also rejects
replaced output paths. The collector parses the guest and counters in
memory, checks the stored files, then atomically publishes
`complete.json` with the expected sizes, SHA-256 values and counters.
The combined log must contain stdout followed by stderr
(each nonempty stream terminated with LF), then exactly one exit trailer.
Both fresh and resumed runs must match the live capture.

After all workers finish, the collector reads each sealed output once more
and checks its size and SHA-256 against `complete.json` before publishing
`rtl.json`. This includes reused jobs and VCDs. A mismatch quarantines the
affected job and fails the batch without publishing an index. The next
invocation reruns that job and can reuse the others.

Repeat the same command to resume. Only one writer may own a collection.
`complete.json` binds the run's files, including any VCD, to the original
commit, command, simulator, locked configuration, ELF and measurement
inputs. Git runs with an explicit checkout and a minimal environment,
without inherited `GIT_*` variables. Its top level must match the loaded
runner's checkout, and a different commit invalidates reuse.
Whole inventories and region proofs must remain unchanged within
a batch. Across batches, only the program's own inventory entry and region
identity contribute to its metadata key. The collector checks the ELF feed
against the job and inventory, checks both exits and replays the judge's
per-program checks before reuse. Changed or partial runs and the prior
index move to `rtl-previous-*` beside the collection, outside the program
directory. A sorted `rtl.json` appears only after the entire batch succeeds.
The collector never retries a timed-out simulation within the same invocation.

Keep TSI loading. In the pinned TestChipIP sources under
`src/main/resources/testchipip/csrc`, `SimTSI.cc:48–49` enables the
`+loadmem=` path (`testchip_tsi.cc:11–14,36–42`, `testchip_tsi.h:23–33`).
`SimDRAM.cc:44–45,53–74` loads the ELF directly into backing memory.
On both builds this changed the first `add_dep` counter pair from
2328–2393 to 4065–4130. Equal durations do not imply equal observations.

Do not replace reference timings with debug timings.
Resolve each `signals.tsv` row as a unique `scope_suffix.wire` suffix
in the VCD hierarchy. Group rows by `rtl_locator` for source-based probes;
the locator is a probe key, not a claim about the line defining a wire.
An ID instruction advances when valid and not killed. Use valid and ready
together for handshakes. `dmem_grant` is the cache performance signal,
not the request handshake. FP `W1_en` is the arithmetic write port.

## Limitations

- The collector trusts the host OS and system runtime libraries.
- `complete.json` is trusted, not signed. Deliberate rewriting of the seal
  is outside the integrity checks.
- Only the index replacement is atomic. The final scan is not a filesystem
  snapshot. Keep other writers away during publication; changes after
  publication are outside the guarantee. Resume verifies the files again.
- Native validation used macOS on APFS. The Linux memfd path is untested.

## Source notices

No generated RTL, binaries or caches are bundled. Keep upstream notices
with the sources. Paths in this table are relative to each pinned project.

| Source | File used or modified | Notices |
| --- | --- | --- |
| Chipyard | `build.sbt` | BSD-3-Clause `LICENSE`, `LICENSE.SiFive` |
| Rocket Chip | `src/main/scala` | `LICENSE.Berkeley`, `LICENSE.SiFive`, `LICENSE.jtag` |
| riscv-isa-sim | `fesvr/tsi.h` | Regents of the University of California, `LICENSE` (three clauses) |
| gemmini-rocc-tests | `bareMetalC/tiled_matmul_ws_full_C.c` | Boston University, `LICENSE` (three clauses) |
| riscv-tests, riscv-test-env, Gemmini | runtime and generator | each project's `LICENSE` |
| UCB rocc-software | `src/xcustom.h` | IBM, Apache-2.0 `LICENSE` |
| DRAMSim2 | `DRAMSim.h` and implementation | University of Maryland notices in source headers |

The CIRCT and conda-forge zstd archives come from the locked URLs.
Consult CIRCT's upstream license and zstd's `info/licenses/LICENSE`
before redistributing tools separately.
