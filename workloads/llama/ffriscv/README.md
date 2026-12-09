# libriscv fast-forward

libriscv is the fast-forward CPU. The adapter loads no ELF and installs no Linux
services: it runs the checkpoint's mapped memory and calls Python for
page allocation, syscalls, RoCC, counters, scheduling, and checkpoint export.

The engine image installs `libffriscv.so` next to `fastforward.py` and puts the
licenses in `/opt/diollama/licenses`. For local development with a read-only
source mount:

```sh
cmake -S /src/workloads/llama/ffriscv -B /tmp/ffr-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ffr-build -j6
export DIOLLAMA_FFR_LIBRARY=/tmp/ffr-build/libffriscv.so
export DIOLLAMA_FFG_LIBRARY=/opt/diollama/DioLlama/workloads/llama/libffgemmini.so
python3 /src/workloads/llama/fastforward.py ...
```

The build fetches the pinned BSD-3-Clause source and copies its license to
`/tmp/ffr-build/libriscv-LICENSE`. The shim dispatches RV64 F/D computation to Berkeley SoftFloat from
`gem5/ext/softfloat`; neither vendored source tree is modified. Preserve
`SoftFloat-LICENSE` and `libriscv-LICENSE` with the binary. libriscv still handles
loads, stores, integer instructions and CSR access.

The default hart quantum is 4,000,000 instructions, including compressed
instructions, custom callbacks and ecalls. `DIOLLAMA_FF_INSTRUCTIONS` overrides
it. A syscall yield or checkpoint can end a slice early. Host time does not
affect the schedule.

Run `python3 workloads/llama/ffriscv/differential.py` in the image to check raw
results and FCSR against `gem5-fp.tsv` (257 cases measured in gem5 SE Atomic).
The test also checks exact slice boundaries, FP register save/restore, and
instruction fetch after a virtual page is remapped.
