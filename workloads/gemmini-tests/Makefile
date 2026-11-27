# Static riscv64 Linux builds of selected gemmini-rocc-tests for gem5 SE.
#
#   make GEMMINI_TESTS=<gemmini-rocc-tests> GEMMINI_INCLUDE=<C headers> \
#        [TESTS="mvin_mvout ..."] [OUT=build]
#
# GEMMINI_INCLUDE is the C gemmini.h set (RISC-V-DynDNN-gemmini-include);
# the tests include it as "include/gemmini_testutils.h".

DYN ?= ../../..
GEMMINI_TESTS ?= $(DYN)/reference/gemmini-aisa-aisa-customizations/software/gemmini-rocc-tests
GEMMINI_INCLUDE ?= $(DYN)/reference/RISC-V-DynDNN-gemmini-include
CC := riscv64-linux-gnu-gcc
OUT ?= build

TESTS ?= mvin_mvout mvin_mvout_stride mvin_mvout_block_stride \
         mvin_mvout_zeros mvin_mvout_acc mvin_mvout_acc_full matmul_ws \
         tiled_matmul_ws tiled_matmul_ws_full_C tiled_matmul_ws_low_D \
         tiled_matmul_ws_At tiled_matmul_ws_Bt

CFLAGS := -static -O2 -std=gnu99 -march=rv64gc -ffast-math -fno-common \
          -DPREALLOCATE=1 -DMULTITHREAD=1 -DPRINT_TILE=0 \
          -I$(OUT)/inc -I$(GEMMINI_TESTS) -I$(GEMMINI_TESTS)/riscv-tests \
          -I$(GEMMINI_TESTS)/riscv-tests/env \
          -I$(GEMMINI_TESTS)/riscv-tests/benchmarks/common
LDLIBS := -lm

# Directed tests kept in this directory.
LOCAL_TESTS ?= rocc_backpressure

all: $(TESTS:%=$(OUT)/%) $(LOCAL_TESTS:%=$(OUT)/%)

$(OUT)/%: %.c gemmini_cycles.c | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(LDLIBS) -o $@

# tiled_* tests: the Linux sizes (512^3) take hours on gem5 Minor; BAREMETAL
# selects their 64^3 sizes (it otherwise only skips mlockall).
$(OUT)/tiled_%: CFLAGS += -DBAREMETAL

# The test body is compiled only for full-width ACC reads.
$(OUT)/mvin_mvout_acc_full: CFLAGS += -DACC_READ_FULL_WIDTH

$(OUT)/inc/include:
	@mkdir -p $(OUT)/inc
	ln -sfn $(abspath $(GEMMINI_INCLUDE)) $@

$(OUT)/%: $(GEMMINI_TESTS)/bareMetalC/%.c gemmini_cycles.c | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(LDLIBS) -o $@

clean:
	rm -rf $(OUT)

.PHONY: all clean
