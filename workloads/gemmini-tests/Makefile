# Builds of selected gemmini-rocc-tests for gem5: static riscv64 Linux
# binaries (SE mode, Linux FS) or, with BAREMETAL=1, bare-metal ELFs
# (picolibc + RISC-V semihosting) for configs/soc/riscv_gemmini_se.py
# --bare-metal.
#
#   make GEMMINI_TESTS=<gemmini-rocc-tests> GEMMINI_INCLUDE=<C headers> \
#        [TESTS="mvin_mvout ..."] [OUT=build] [BAREMETAL=1]
#
# GEMMINI_INCLUDE is the C gemmini.h set (RISC-V-DynDNN-gemmini-include);
# the tests include it as "include/gemmini_testutils.h".

DYN ?= ../../..
GEMMINI_TESTS ?= $(DYN)/reference/gemmini-aisa-aisa-customizations/software/gemmini-rocc-tests
GEMMINI_INCLUDE ?= $(DYN)/reference/RISC-V-DynDNN-gemmini-include
BAREMETAL ?= 0
OUT ?= build

TESTS ?= mvin_mvout mvin_mvout_stride mvin_mvout_block_stride \
         mvin_mvout_zeros mvin_mvout_acc mvin_mvout_acc_full matmul_ws \
         tiled_matmul_ws tiled_matmul_ws_full_C tiled_matmul_ws_low_D \
         tiled_matmul_ws_At tiled_matmul_ws_Bt \
         conv conv_rect gemmini_counter

# Not listed: bareMetalC/conv_stride.c passes WEIGHT_STRIDE (32) for a
# weights_mat declared with OUT_STRIDE (20) columns, and its init_random
# writes one element past each buffer, so it fails on RTL semantics too.
#
# gemmini_counter is timing-sensitive: it expects its MVINs still sending
# when the snapshot is taken. In this model the loads finish while the core
# waits on the full store queue, so it reads 128 three times and exits 1;
# the rd values themselves are correct.

CFLAGS := -static -O2 -std=gnu99 -march=rv64gc -ffast-math -fno-common \
          -DPREALLOCATE=1 -DMULTITHREAD=1 -DPRINT_TILE=0 \
          -I$(OUT)/inc -I$(GEMMINI_TESTS) -I$(GEMMINI_TESTS)/riscv-tests \
          -I$(GEMMINI_TESTS)/riscv-tests/env \
          -I$(GEMMINI_TESTS)/riscv-tests/benchmarks/common
LDLIBS := -lm

ifeq ($(BAREMETAL),1)
# Code at the board's DRAM base 0x80000000, data and a 64 KiB stack above it.
# crt0-semihost exits with main's return value; the default crt0 spins after
# main returns, which hangs tests that end with `return 0` (conv*.c).
CC := riscv64-unknown-elf-gcc
CFLAGS := $(filter-out -static,$(CFLAGS)) -mabi=lp64d -mcmodel=medany \
          -DBAREMETAL --specs=picolibc.specs --oslib=semihost --crt0=semihost \
          -Wl,--defsym=__flash=0x80000000 -Wl,--defsym=__flash_size=0x1000000 \
          -Wl,--defsym=__ram=0x81000000 -Wl,--defsym=__ram_size=0x4000000 \
          -Wl,--defsym=__stack_size=0x10000
else
CC := riscv64-linux-gnu-gcc
endif

# Directed tests kept in this directory.
LOCAL_TESTS ?= rocc_backpressure

all: $(TESTS:%=$(OUT)/%) $(LOCAL_TESTS:%=$(OUT)/%)

$(OUT)/%: %.c gemmini_cycles.c | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(LDLIBS) -o $@

# tiled_* tests: the Linux sizes (512^3) take hours on gem5 Minor; BAREMETAL
# selects their 64^3 sizes (it otherwise only skips mlockall).
$(OUT)/tiled_%: CFLAGS += -DBAREMETAL
$(OUT)/conv $(OUT)/conv%: CFLAGS += -DBAREMETAL

# The test bodies are compiled only for full-width ACC reads, which the
# target config has (acc_read_full_width) but gemmini_params.h omits.
$(OUT)/mvin_mvout_acc_full $(OUT)/mvin_mvout_acc_full_stride: CFLAGS += -DACC_READ_FULL_WIDTH

# These tests check Gemmini's output right after a gemmini.h routine that,
# unlike tiled_matmul_outer, ends without gemmini_fence (tiled_conv,
# tiled_conv_dw, tiled_global_average), so the check races the accelerator.
# Each is built from a copy with gemmini_fence() inserted before the line
# matching FENCE_BEFORE_<test> (default: the conv*.c timing read).
FENCED := $(notdir $(basename $(wildcard $(GEMMINI_TESTS)/bareMetalC/conv*.c))) \
          global_average
FENCE_BEFORE_global_average := if (!is_same(
fence_before = $(or $(FENCE_BEFORE_$1),uint64_t end_gemmini = read_cycles();)

$(FENCED:%=$(OUT)/src/%.c): $(OUT)/src/%.c: $(GEMMINI_TESTS)/bareMetalC/%.c
	@mkdir -p $(@D)
	sed 's/^\([[:space:]]*\)$(call fence_before,$*)/\1gemmini_fence();\n&/' $< > $@
	grep -q 'gemmini_fence();' $@

$(FENCED:%=$(OUT)/%): $(OUT)/%: $(OUT)/src/%.c gemmini_cycles.c | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(LDLIBS) -o $@

$(OUT)/inc/include:
	@mkdir -p $(OUT)/inc
	ln -sfn $(abspath $(GEMMINI_INCLUDE)) $@

$(OUT)/%: $(GEMMINI_TESTS)/bareMetalC/%.c gemmini_cycles.c | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(LDLIBS) -o $@

clean:
	rm -rf $(OUT)

.PHONY: all clean
