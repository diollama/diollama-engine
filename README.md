# DioLlama engine

```bash
git clone --recurse-submodules https://github.com/code0-god/diollama-engine.git
```

This repository holds the C++ NPU model, gem5 bridge and pinned `gem5/`, SoC
configs, fast-forward and segmentation tools, profiler and model build
recipe. DioLlama Studio, its runtime packaging and the guest SDK
(`llama.cpp/diollama-sdk/`) are separate; "the parent" below is the
repository that joins them and has this one at `engine/`.
Paths below are relative to this repository unless stated otherwise.

## Build without Studio

Start in a trusted **Git checkout** of the engine with its `gem5` submodule
populated. Verify `git rev-parse HEAD:gem5` against `git -C gem5 rev-parse HEAD`.
Only that exact commit works. No Studio, guest SDK, llama.cpp, weights or
calibration directory is needed for the following check.

Use Bash, Git, tar, GNU `timeout`, Docker with BuildKit, and a **local**
`ubuntu:24.04` image. Only the development image's apt step uses networking.
For a completely offline build, set `LOCAL_TOOLCHAIN=diollama-gem5-dev:latest`
to reuse a trusted toolchain built from `docker/gem5-dev.Dockerfile`. This
checks each installed package instead of running apt. Do not use an engine
builder as the development base. Budget space for two Git mirrors, a working
copy, the build tree and a private volume, in addition to 5 GiB free.

```bash
export TMPDIR=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
bash tools/verify-standalone.sh --dest "$TMPDIR/clean" --evidence "$TMPDIR/proof"
```

The verifier first tests a missing submodule object. It clones through local
bare mirrors, checks both revisions, and overlays only the named packaging
scripts, recipes and test inputs for pre-commit QA. The engine and gem5
compilation units come from Git archives. `proof-*` tags are local and never
stand for a release revision. The proof ignores `BUILDER_SEED`, disables the
builder layer cache and checks for an empty build context before compiling.
It leaves the private image pair and output directory for inspection. Record
their IDs from the log and remove only your own resources when finished.

For a committed release, `bash tools/build-builder.sh` builds the development
and builder images tagged with the engine commit. It archives HEAD, not
unstaged edits. The parent wrapper instead passes its recorded pair and
uses the local `diollama-gem5-dev` toolchain. Do not overwrite a builder
in use. Never publish a proof image.

The offline test runs in a writable private copy of `/dyn` with a read-only
root and empty `/out`. The SDK command there is:

```bash
tools/build-sdk.sh --profile gemmini --hardware tests/hardware.json --out /out
```

`tests/hardware.json` is a **test case**, not a hardware default. The API
is under `simulator/npu/include/diollama/hw`, examples under
`simulator/npu/examples/hw` and contract tests under `simulator/npu/tests/sdk`.
Check `manifest.json` against the image ID and file hashes. Both Gemmini
replays must pass without skips. The RISC-V smoke runs the resulting
`gem5.fast` on gem5's own hello program, checking guest output, normal exit
and retired instructions. It does not test guest SDK preflight or LLM timing.

## License

Apache License 2.0, except where a file or NOTICE says otherwise. Keep
LICENSE, NOTICE, LICENSE.ggml and the notices in the files when you pass on
the source. `tools/standalone.paths` lists, as Git pathspecs, the files that
a source snapshot without the calibration needs. An archive of these loses
the `gem5` link; clone the repository to keep it.

## Reproducing results

Reference environment: Ubuntu 24.04 arm64, GCC 13.3.0 (C++20), Python 3.12,
SCons 4.5.2 and CMake 3.28.3. Record exact package versions, image ID, engine
commit, gitlink, profile, hardware digest and output hashes with each proof.
The apt repository is not frozen. gem5 embeds build time; compare inputs for
reproduction and binary hashes for artifact integrity.

Optional experiments need their own inputs. For RTL comparisons obtain
Gemmini `185293e`, Chipyard 1.10 (`SocmGemminiCalibConfig`) and the matching
500 MHz reference from the calibration owner. For inference obtain the
guest Software SDK from the selected llama.cpp-diollama revision and GGUF
from its authorized provider. Record the original URI, full revision,
license and independently supplied SHA-256 for each file outside this tree.
Before use, verify `printf '%s  %s\n' "$EXPECTED_SHA256" "$FILE" | shasum -a 256 -c -`
and reject any mismatch. Never regenerate a baseline to fit a new result.

## Models

Studio can use the builder's bundled sources or a local engine workspace.
The design compiler emits a C++ profile, not HDL. It may hold stages on the
load, array, PE, accumulator read-out and store paths, in order, and one unit
with its own command between the scratchpad, accumulator and main memory
(`GeneratedProfile.h`), and its own encoding of base commands, which the device
turns into base commands where they enter. Their latencies are the designer's, not calibrated. It registers
`gemmini@<designDigest>` alongside `gemmini`; selecting no design uses the
original profile. Keep the profile name, `gem5.fast` and `libffgemmini.so`
from one build together. Use its SDK header for guest extensions. Check
`accelerator.json` for the selected build and ISA decision, not the stock
report schema. Functional fast-forward is not a timing reference.

For a new SDK command, follow `simulator/npu/examples/hw/dio_shift.h`: share
the name, funct7, response flag and ordered field list between the guest
encoder and the model's `CommandSpec`. Expand that list into a NUL-terminated
ASCII record `NAME FUNCT7 RESPONDS field:reg:low:width ...` in the non-allocated
RISC-V ELF section `.diollama.commands` (reg 1 or 2, RESPONDS 0 or 1).
Ship the header with the profile and rebuild both sides after layout changes.

Check out the pinned `gem5` submodule before building. Run these commands
from the repository root to test the standalone model with CMake and Python 3:

```sh
cmake -S simulator/npu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

The four command streams in `simulator/npu/tests/golden/` come from
`llama.cpp-gemmini/ggml/src/ggml-gemmini/tests/golden/`. The replay tests
require all streams but no llama.cpp checkout.

Inside `diollama-gem5-dev`, run `tools/build-model.sh` to build
`gem5/build/RISCV/gem5.fast` and `workloads/llama/libffgemmini.so`.
For guest preflight, set `DIOLLAMA_SDK` to the SDK directory containing
`tools/dio_preflight.py`. It defaults to `sdk/` under this repository.
The calibration suite additionally requires the sibling `reference/` tree.

### Model builder

From the parent SoCmulator checkout, `bash docker/build-builder.sh` stages the
indexed engine gitlink and its pinned gem5 revision. It builds only
`diollama-engine-builder:<engine commit>` using the local `diollama-gem5-dev`
image. The development toolchain, source trees and warm build stay in that
image, not in the runtime engine.

Run the builder by immutable image ID, offline. Pass that same ID as
`BUILDER_IMAGE_ID`; the image cannot embed its own content hash. Its entry
point is `tools/build-model.sh --profile-dir /generated --out /out
--profile-name gemmini@<digest>`. Mount a trusted compiler's single
`profile.cc` read-only at `/generated/profile.cc` and name the profile it
registers, or mount an empty directory (no name) for the comparison base.
Use a fresh writable directory for `/out`. The profile may hold unit bodies
their author wrote in C++, so build and run it in a container without a
network, never on the host. The image's `org.diollama.abi` label names its compiler.

Only publish results after exit 0: `gem5.fast`, `libffgemmini.so`,
`npu_trace_replay`, `manifest.json` and `build.log`. A compile error leaves
the manifest and log for diagnosis. The manifest's `gates` replay the
vendored streams on the named profile against both baselines; a unit on
the datapath fails them on purpose, so they do not decide the build.
`npu_trace_replay --profile <name> --dump fixture/<file>/<case>@timed
<file>.fixture` runs a command-level quick check on `StandaloneHost`.
To build the replay with a profile on the host, pass
`-DDIOLLAMA_PROFILE_CC=<profile.cc>` to CMake. Compare against the empty
profile built with the same image and variant, not the production PGO
binary.
