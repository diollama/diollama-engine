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
