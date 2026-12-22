# DioLlama engine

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
point is `tools/build-model.sh --profile-dir /generated --out /out`.
Mount a trusted compiler's single `profile.cc` read-only at `/generated/profile.cc`
or mount an empty directory for the comparison base. Use a fresh writable
directory for `/out`. Never pass source files supplied by a Studio user.

Only publish results after exit 0: `gem5.fast`, `libffgemmini.so`,
`manifest.json` and `build.log`. A compile error leaves the manifest and
log for diagnosis. Compare against the empty profile built with the same
image and variant, not the production PGO binary.
