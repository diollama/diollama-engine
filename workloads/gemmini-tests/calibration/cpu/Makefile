# Run in a fresh output directory in the pinned development image.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DELETE_ON_ERROR:
K := $(C)/kernels
CPU := $(C)/cpu
SRC := $(W)/llama.cpp/ggml/src
CC := riscv64-linux-gnu-gcc
CXX := riscv64-linux-gnu-g++
BM := riscv64-unknown-elf-gcc
LIB := /usr/lib/picolibc/riscv64-unknown-elf/lib/rv64imafdc/lp64d
ARCH := -march=rv64gc -mabi=lp64d -mcmodel=medany -mno-relax -msmall-data-limit=0
FLAGS := $(ARCH) -O2 -DNDEBUG -ffp-contract=off -fno-fast-math -fno-builtin-memcpy \
         -fno-pic -fno-pie -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables \
         -fno-builtin-powf -fno-builtin-sinf -fno-builtin-cosf -fno-stack-protector
INC := -I. -I$(SRC) -I$(SRC)/../include -I$(SRC)/ggml-cpu
LINK := -static -no-pie -Wl,--no-relax,--gc-sections
ORIGINAL := ggml.o ggml-quants.o quants.o vec.o ops.o oracle.o
vpath %.c $(SRC) $(SRC)/ggml-cpu
vpath %.cpp $(SRC)/ggml-cpu

# Link the same RV64 helpers into the independent ggml translation units,
# extracted drivers and timed closures. Never call through the outer libc.
helpers.o:
	riscv64-unknown-elf-ld -r --no-relax -L$(LIB) \
	    $(addprefix -u ,memcpy memset memmove expf powf logf cosf sinf sincosf \
	        sqrtf floorf ceilf roundf fesetround feclearexcept) \
	    -lm -lc $$($(BM) $(ARCH) -print-libgcc-file-name) -o $@
	test -z "$$(riscv64-unknown-elf-nm -u $@)"
	riscv64-unknown-elf-objcopy --wildcard --localize-symbol='__math_*' $@

$(filter-out vec.o ops.o,$(ORIGINAL)): %.o: %.c
	$(CC) $(FLAGS) $(INC) -std=gnu11 -c $< -o $@
vec.o ops.o: %.o: %.cpp
	$(CXX) $(FLAGS) $(INC) -std=c++17 -c $< -o $@
oracle: $(ORIGINAL) helpers.o
	$(CXX) $(LINK) $^ -lm -o $@
driver-%: runner.c helpers.o
	$(CC) $(FLAGS) -std=gnu11 -I. -I$(K) -DCAL_KERNEL=$* $(LINK) $^ -lm -o $@

.PHONY: verify vectors
verify: oracle $(addprefix driver-,0 1 2 3 4 5 6 7 8 9)
	$(MAKE) -f $(CPU)/Makefile vectors

# Keep the guest cwd separate from the read-only inputs and all evidence.
# Reserve every name until the container exits; never reuse an empty cwd.
define isolated
guest() { \
    local run="$$PWD/$$1" limit="$$2" cwd; shift 2; \
    mkdir -p "$${run%/*}"; mkdir "$$run"; \
    cwd=$$(mktemp -d); \
    (cd "$$cwd"; test -z "$$(ls -A)"; pwd -P > "$$run/cwd"; \
     timeout -k 30s "$$limit" "$$@" > "$$run/stdout" 2> "$$run/stderr"; \
     test -z "$$(ls -A)"); \
}
endef

vectors:
	$(isolated); \
	i=0; while read -r id split symbol hash n rest; do \
	    op=$$((i/2)); i=$$((i+1)); \
	    guest "qemu/$$id/original" 60s "$(QEMU)" "$$PWD/oracle" $$op $$n; \
	    guest "qemu/$$id/extracted" 60s "$(QEMU)" "$$PWD/driver-$$op" $$n; \
	    cmp "qemu/$$id/original/stdout" "qemu/$$id/extracted/stdout"; \
	done < <(tail -n+2 manifest.tsv); test $$i = 20

# Functional ISA replay only. Do not use gem5 to inspect the sealed split.
legacy-runner: legacy.cc
	cmake -S $(W)/simulator/npu -B npu -DDIOLLAMA_NPU_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
	cmake --build npu -j4
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -I$(W)/simulator/npu/include \
	    -I$(UC)/include $< npu/libdiollama_npu.a npu/libdiollama_softfloat.a \
	    $(UC)/lib/libunicorn.so.2 -Wl,-rpath,$(UC)/lib -o $@

.PHONY: replay
replay: legacy-runner
	$(isolated); \
	for id in $(LEGACY); do for mode in rtl bm se; do \
	    echo "$$mode/$$id"; \
	    guest "runs/$$mode/$$id" 1h "$$PWD/legacy-runner" \
	        "$(ELF)/$$mode/$$id" "$$PWD/$$mode/$$id.layout" "$$PWD/runs/$$mode/$$id/pcs"; \
	done; done

COMMON := $(TESTSRC)/riscv-tests/benchmarks/common
PICO := $(ARCH) -O2 --specs=picolibc.specs
HTIF := $(PICO) -nostdlib -nostartfiles -I$(TESTSRC)/riscv-tests/env \
        -fno-builtin-printf -fno-tree-loop-distribute-patterns
SEMI := $(PICO) --oslib=semihost --crt0=semihost \
        -Wl,--defsym=__flash=0x80000000,--defsym=__flash_size=0x1000000 \
        -Wl,--defsym=__ram=0x81000000,--defsym=__ram_size=0x4000000 \
        -Wl,--defsym=__stack_size=0x10000,-e,_diollama_entry
PROBES := $(shell tail -n+2 $(CPU)/probes.tsv | cut -f1)
KERNELS := $(shell tail -n+2 $(if $(filter predictor-v2,$(MAKECMDGOALS)),$(BASE)/)manifest.tsv | cut -f1)
OBJCOPY := riscv64-unknown-elf-objcopy
probes.o: $(CPU)/probes.S
	$(BM) $(ARCH) -O2 -c $< -o $@
entry.o: entry.S
	$(BM) $(ARCH) -c $< -o $@
probe-entry.o: entry.S
	$(BM) $(ARCH) -DCOPY_OBS -c $< -o $@
crt.o: $(COMMON)/crt.S
	$(BM) $(HTIF) -c $< -o $@
syscalls.o: $(COMMON)/syscalls.c
	$(BM) $(HTIF) -c $< -o $@
start.o: $(T)/diollama_start.S
	$(BM) $(PICO) -c $< -o $@
# SYS_WRITEC reads guest memory through PortProxy, not through the store
# buffer. Publish the stack byte before crossing the semihost boundary.
publish.o:
	printf '%s\n' '.global __wrap_sys_semihost' '__wrap_sys_semihost:' \
	    'fence' 'tail __real_sys_semihost' | $(BM) $(ARCH) -x assembler -c - -o $@
$(addsuffix .outer,$(PROBES)): %.outer: $(T)/calib_cpu.c
	$(BM) $(PICO) -fno-builtin-printf -DPROBE=$* -c $< -o $@
	$(OBJCOPY) --redefine-sym $*=roi_entry $@
$(addsuffix .outer,$(KERNELS)): %.outer: %.report.c
	$(BM) $(PICO) -fno-builtin-printf -c $< -o $@
%.body: %.body.c
	$(CC) $(FLAGS) -std=gnu11 -I. -I$(K) -I$(CPU) -c $< -o $@
$(addsuffix .payload,$(PROBES)): EXTRA = -u $*_check
$(addsuffix .payload,$(PROBES)): probes.o probe-entry.o
$(addsuffix .payload,$(KERNELS)): helpers.o entry.o
%.payload: %.body
	riscv64-unknown-elf-ld -r --no-relax --gc-sections -u roi_entry $(EXTRA) \
	    -T $(CPU)/roi.ld $^ -o $@
	test -z "$$(riscv64-unknown-elf-nm -u $@)"
	$(OBJCOPY) -G roi_entry -G $*_check -G observation $@

BARE := -Wl,--no-relax,--section-start=.roi=0x80400000
rtl/%: %.outer %.payload crt.o syscalls.o
	$(BM) $(HTIF) $(BARE) -T $(COMMON)/test.ld $^ -lgcc -o $@
bm/%: %.outer %.payload start.o publish.o
	$(BM) $(SEMI) $(BARE) -Wl,--wrap=sys_semihost $^ -o $@
se/%: %.outer %.payload
	# Load ROI first: variable-sized glibc pages must not select its cache color.
	$(CC) $(LINK) -Wl,-Ttext-segment=0x500000,--section-start=.roi=0x400000 $^ -o $@

.SECONDARY:
.PHONY: images
images: $(foreach mode,rtl bm se,$(addprefix $(mode)/,$(PROBES) $(KERNELS)))
