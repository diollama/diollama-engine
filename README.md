# DioLlama engine

This repository is the `engine/` gitlink in SoCmulator. It owns the C++
model, gem5 bridge and pinned `gem5/`, SoC configs, fast-forward and
segmentation tools, profiler and model build recipe. The parent owns
Studio, runtime packaging and the separate `llama.cpp/diollama-sdk/`.
Paths below are relative to this repository unless stated otherwise.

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
