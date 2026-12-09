# Experimental libriscv fast-forward

Unicorn remains the default. The libriscv adapter loads no ELF and installs no Linux
services: it runs the checkpoint's mapped memory and calls the same Python code for
page allocation, syscalls, RoCC, counters, scheduling, and checkpoint export.

Build in the engine container with the source mounted read-only:

```sh
cmake -S /src/workloads/llama/ffriscv -B /tmp/ffr-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ffr-build -j6
export DIOLLAMA_FFR_LIBRARY=/tmp/ffr-build/libffriscv.so
export DIOLLAMA_FFG_LIBRARY=/opt/diollama/DioLlama/workloads/llama/libffgemmini.so
DIOLLAMA_FF_ENGINE=libriscv python3 /src/workloads/llama/fastforward.py ...
```

The build fetches the pinned BSD-3-Clause source and copies its license to
`/tmp/ffr-build/libriscv-LICENSE`. To reuse P0's exact pinned checkout, configure
with `-DFETCHCONTENT_SOURCE_DIR_LIBRISCV=/src/.omo/inv/libriscv/upstream`.
The opt-in shim dispatches RV64 F/D computation to Berkeley SoftFloat from
`gem5/ext/softfloat`; neither vendored source tree is modified. Preserve
`SoftFloat-LICENSE` and `libriscv-LICENSE` with the binary. libriscv still handles
loads, stores, integer instructions and CSR access.

`DIOLLAMA_FF_INSTRUCTIONS=4000000` uses the same instruction quantum on both
engines. This is separate from default Unicorn's 4,000,000-block quantum. The
experimental engine defaults to 4,000,000 instructions and checks the limit on
each instruction, including compressed instructions, custom callbacks and ecalls.
Neither quantum uses host time. As before, syscall yields or a checkpoint can
end a slice early.

Run `python3 /src/workloads/llama/ffriscv/differential.py` with both shared-library
paths exported to exercise exact boundaries and compare FP results and FCSR.
It prints raw differences and distinguishes single-result register representation
from numerical/flag differences. It returns nonzero if raw differences remain.
Compare the two Bd32 checkpoint pairs with `compare_checkpoints.py DIR1 DIR2`;
`--head` allows and lists differences only in the legacy versus live FCSR slots.

This is an equivalence candidate, not a drop-in replacement. In particular,
RISC-V F/D 2.2 returns the numeric operand of FMIN/FMAX with one signaling NaN
(and sets NV) and treats a malformed single box as canonical NaN. The tested
Unicorn build disagrees on these cases; the differential reports them as failures.
