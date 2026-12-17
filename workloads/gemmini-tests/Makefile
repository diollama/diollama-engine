# Builds of selected gemmini-rocc-tests for gem5: static riscv64 Linux
# binaries (SE mode, Linux FS) or, with BAREMETAL=1, bare-metal ELFs
# (picolibc + RISC-V semihosting) for configs/soc/riscv_gemmini_se.py
# --bare-metal.
#
#   make GEMMINI_TESTS=<gemmini-rocc-tests> [GEMMINI_INCLUDE=<C headers>] \
#        [TESTS="mvin_mvout ..."] [OUT=build] [BAREMETAL=1]
#
# GEMMINI_INCLUDE is the C gemmini.h set, by default include/ next to this
# file (the AISA variant of gemmini-rocc-tests' include/, with its cycle
# reader); the tests include it as "include/gemmini_testutils.h".
# PRECISION=int8 (default), fp32, fp16 or bf16. Match geometry overrides with
# --gemmini-{dim,spad-banks,spad-bank-rows,acc-rows,dma-max-bytes} in gem5.
# Use a separate OUT per build mode (including QUIET_TILED).

DYN ?= ../../..
GEMMINI_TESTS ?= $(DYN)/reference/gemmini-aisa-aisa-customizations/software/gemmini-rocc-tests
GEMMINI_INCLUDE ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST))))/include
BAREMETAL ?= 0
OUT ?= build
GEOMETRY := DIM BANK_NUM BANK_ROWS ACC_ROWS MAX_BYTES
GEOM_OVERRIDES := $(foreach v,$(GEOMETRY),$(if $(GEMMINI_$(v)),$(v)))
PRECISION ?= int8
FP := $(filter-out int8,$(PRECISION))
PARAMS := $(GEMMINI_INCLUDE)/gemmini_params.h
ifneq ($(strip $(GEOM_OVERRIDES) $(FP)),)
PARAM_HEADER := $(OUT)/inc/include/gemmini_params.h
endif

# Every bareMetalC test that is valid for the AISA target config
# (GemminiCustomConfigs.customConfig = baselineInferenceConfig), i.e. all of
# them except EXCLUDED below.
ALL_TESTS := $(notdir $(basename $(wildcard $(GEMMINI_TESTS)/bareMetalC/*.c)))

# The target config has has_training_convs = false: LoopConv masks the
# transposed-layout, input-dilation and rot180 bits, so these tests compute
# an ordinary convolution and cannot match their own references, on RTL too.
EXCLUDED := conv_trans_input_3120 conv_trans_input_3120_with_kernel_dilation \
            conv_trans_output_1203 conv_trans_weight_0132 \
            conv_trans_weight_1203 conv_with_input_dilation \
            conv_with_input_dilation_and_neg_padding \
            conv_with_input_dilation_and_rot180 conv_with_rot180

# No normalization unit (has_normalizations = false): AccumulatorScale
# passes IGELU/LAYERNORM/SOFTMAX through, and gemmini_params.h lacks the
# FULL_BIAS_WIDTH these tests need, so their bodies compile to nothing.
EXCLUDED += tiled_matmul_ws_igelu tiled_matmul_ws_layernorm \
            tiled_matmul_ws_softmax

# Upstream test bugs. conv_stride.c passes WEIGHT_STRIDE (32) for a
# weights_mat declared with OUT_STRIDE (20) columns and its init_random
# writes one element past each buffer. transpose_scale.c calls
# gemmini_extended_config_ex with 8 arguments; the macro takes 6 in both
# this header set and the upstream include/gemmini.h, so it does not build.
EXCLUDED += conv_stride transpose_scale

# DATAFLOW selects the tests a fixed-dataflow array can run (gem5
# --gemmini-dataflow). With ws or os the array ignores the CONFIG_EX
# dataflow bit (ExecuteController.scala:77,559), so a test that asks for
# the other dataflow computes with the wrong one and fails its check.
# NEEDS_OS: the source selects OUTPUT_STATIONARY (or OS in tiled_*);
# raw_hazard happens to pass on WS too, but it asks for OS.
# NEEDS_WS: WEIGHT_STATIONARY, LOOP_WS or LOOP_CONV computations. On an
# OS-only array exactly these fail and the other 23 tests pass (gem5).
DATAFLOW ?= both
NEEDS_OS := matmul matmul_os padded raw_hazard template transpose \
            tiled_matmul_os tiled_matmul_option
NEEDS_WS := matmul matmul_ws padded tiled_matmul_option \
            $(filter conv% tiled_matmul_ws%,$(ALL_TESTS))
ifeq ($(DATAFLOW),ws)
EXCLUDED += $(NEEDS_OS)
else ifeq ($(DATAFLOW),os)
EXCLUDED += $(NEEDS_WS)
else ifneq ($(DATAFLOW),both)
$(error DATAFLOW must be both, ws or os)
endif

ifneq ($(FP),)
ifeq ($(filter fp32 fp16 bf16,$(FP)),)
$(error Unsupported PRECISION)
endif
ifneq ($(FP),fp32)
ifneq ($(DATAFLOW),ws)
$(error FP16 and BF16 need the WS dataflow)
endif
endif
PARAMS := $(GEMMINI_INCLUDE)/gemmini_params_fp.h
# The upstream arithmetic references assume integer saturation or promote
# every partial sum. Exercise the mesh and scales with a per-PE reference.
TESTS ?= $(filter-out $(EXCLUDED),mvin_mvout aligned gemmini_counter mvin_mvout_stride mvin_scale \
         mvin_mvout_block_stride mvin_mvout_zeros mvin_mvout_acc mvin_mvout_acc_stride \
         mvin_mvout_acc_full mvin_mvout_acc_full_stride mvin_mvout_acc_zero_stride \
         matmul_ws matmul_os) fp_matmul
else
TESTS ?= $(filter-out $(EXCLUDED),$(ALL_TESTS))
endif

CFLAGS := -static -O2 -std=gnu99 -march=rv64gc -ffast-math -fno-common \
          -DPREALLOCATE=1 -DMULTITHREAD=1 -DPRINT_TILE=0 \
          -I$(OUT)/inc -I$(GEMMINI_TESTS) -I$(GEMMINI_TESTS)/riscv-tests \
          -I$(GEMMINI_TESTS)/riscv-tests/env \
          -I$(GEMMINI_TESTS)/riscv-tests/benchmarks/common
LDLIBS := -lm
RUNTIME :=

ifeq ($(RTL),1)
# Chipyard RTL simulation (Verilator + fesvr): the riscv-tests HTIF runtime and
# the same flags as upstream bareMetalC's %-baremetal rule, so the Gemmini
# regions match the gem5 BAREMETAL=1 builds of the same sources.
BENCH_COMMON := $(GEMMINI_TESTS)/riscv-tests/benchmarks/common
CC := riscv64-unknown-elf-gcc
CFLAGS := $(CFLAGS) -mcmodel=medany -fno-builtin-printf \
          -fno-tree-loop-distribute-patterns --specs=picolibc.specs \
          -nostdlib -nostartfiles -T $(BENCH_COMMON)/test.ld -DBAREMETAL
LDLIBS := -lm -lgcc
RUNTIME := $(wildcard $(BENCH_COMMON)/*.c) $(wildcard $(BENCH_COMMON)/*.S)
else ifeq ($(BAREMETAL),1)
# Code at the board's DRAM base 0x80000000, data and a 64 KiB stack above it.
# crt0-semihost exits with main's return value; the default crt0 spins after
# main returns, which hangs tests that end with `return 0` (conv*.c).
CC := riscv64-unknown-elf-gcc
CFLAGS := $(filter-out -static,$(CFLAGS)) -mabi=lp64d -mcmodel=medany \
          -DBAREMETAL --specs=picolibc.specs --oslib=semihost --crt0=semihost \
          -Wl,--defsym=__flash=0x80000000 -Wl,--defsym=__flash_size=0x1000000 \
          -Wl,--defsym=__ram=0x81000000 -Wl,--defsym=__ram_size=0x4000000 \
          -Wl,--defsym=__stack_size=0x10000 -Wl,-e,_diollama_entry
# Every hart starts at the ELF entry; diollama_start.S parks harts 1..N-1
# (or runs a test's diollama_secondary) above __ram + __ram_size.
RUNTIME := diollama_start.S
else
CC := riscv64-linux-gnu-gcc
endif

ifneq ($(FP),)
CFLAGS := $(filter-out -ffast-math,$(CFLAGS)) -ffp-contract=off
# SoftFloat runs as guest instructions. Use upstream's single-combination
# mesh case alongside the directed tie and negative-scale cases.
$(OUT)/matmul_ws $(OUT)/matmul_os: CFLAGS += -DFAST
ifeq ($(DATAFLOW),os)
CFLAGS += -DFP_OS
endif
ifneq ($(FP),fp32)
# These sources assign negative integers to elem_t. Encode them instead of
# treating the integer cast as a half (often a NaN).
ENCODED := matmul_ws mvin_mvout_stride mvin_mvout_acc_stride mvin_scale
$(ENCODED:%=$(OUT)/src/%.c): $(OUT)/src/%.c: $(GEMMINI_TESTS)/bareMetalC/%.c
	@mkdir -p $(@D)
	sed -E -e 's/= (\((rand\(\)|RAND) % 64\) - 32);/= encode(\1);/' \
	    -e 's/= in\[r\]\[c\] > 0/= decode(in[r][c]) > 0/' \
	    -e 's/(gemmini_extended_config_ld|MVIN_SCALE)(\(.*), (n|\(n\+1\))\)/\1\2, LOAD_SCALE(\3))/' \
	    -e 's/In\[n\]\[i\]\[j\] = i\*DIM \+ j \+ n;/In[n][i][j] = encode(i*DIM + j + n);/' $< > $@
	! cmp -s $< $@

$(ENCODED:%=$(OUT)/%): $(OUT)/%: $(OUT)/src/%.c gemmini_cycles.c $(PARAM_HEADER) | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(RUNTIME) $(LDLIBS) -o $@

# Cross-compile the same IEEE primitives for the guest CPU, not the device.
SF := ../../gem5/ext/softfloat
SF_NAMES := f16_mulAdd f32_mulAdd f16_to_f32 f32_to_f16 s_mulAddF16 s_mulAddF32 \
    s_roundPackToF16 s_roundPackToF32 s_normSubnormalF16Sig s_normSubnormalF32Sig \
    s_propagateNaNF16UI s_propagateNaNF32UI s_countLeadingZeros8 s_countLeadingZeros16 \
    s_countLeadingZeros32 s_countLeadingZeros64 s_shiftRightJam32 s_shiftRightJam64 \
    s_shortShiftRightJam64 softfloat_raiseFlags softfloat_state
SF_OBJS := $(SF_NAMES:%=$(OUT)/sf/%.o)
CFLAGS += -I$(SF) -DSOFTFLOAT_FAST_INT64
$(SF_OBJS): $(OUT)/sf/%.o: $(SF)/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@
LDLIBS += $(SF_OBJS)
$(PARAM_HEADER): $(SF_OBJS)
endif
endif

# Directed tests kept in this directory. multicore needs --num-cores >= 2;
# diollama_idle is the SE --secondary-binary for cores 1..N-1.
ifeq ($(BAREMETAL),1)
LOCAL_TESTS ?= rocc_backpressure multicore
else
LOCAL_TESTS ?= rocc_backpressure diollama_idle
endif
ifneq ($(FP),)
LOCAL_TESTS := $(filter-out multicore,$(LOCAL_TESTS))
endif

.DEFAULT_GOAL := all
all: $(TESTS:%=$(OUT)/%) $(LOCAL_TESTS:%=$(OUT)/%)
ifneq ($(FP),)
	@echo "Skipped (integer saturation or non-PE reference): $(filter-out $(EXCLUDED) $(TESTS),$(ALL_TESTS)) $(if $(filter 1,$(BAREMETAL)),multicore)"
	@printf '%s\n' $(TESTS) $(LOCAL_TESTS) > $(OUT)/checks.list
endif

$(OUT)/%: %.c gemmini_cycles.c $(PARAM_HEADER) | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(RUNTIME) $(LDLIBS) -o $@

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

$(FENCED:%=$(OUT)/%): $(OUT)/%: $(OUT)/src/%.c gemmini_cycles.c $(PARAM_HEADER) | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(RUNTIME) $(LDLIBS) -o $@

# QUIET_TILED=1 (timing calibration): the AISA header prints from inside
# tiled_matmul_auto, i.e. inside the tests' measured window, and the HTIF and
# semihosting runtimes format and emit it at very different cost. Drop only
# that printf so RTL and gem5 time the same instruction stream.
ifneq ($(strip $(GEOM_OVERRIDES) $(FP) $(filter 1,$(QUIET_TILED))),)
$(OUT)/inc/include:
	@mkdir -p $@
	ln -sf $(abspath $(GEMMINI_INCLUDE))/* $@/
ifeq ($(QUIET_TILED),1)
	rm $@/gemmini.h
	grep -v 'printf("\[tiled_matmul_auto\] start' $(GEMMINI_INCLUDE)/gemmini.h > $@/gemmini.h
	! grep -q 'tiled_matmul_auto\] start' $@/gemmini.h
endif
else
$(OUT)/inc/include:
	@mkdir -p $(OUT)/inc
	ln -sfn $(abspath $(GEMMINI_INCLUDE)) $@
endif

ifneq ($(strip $(GEOM_OVERRIDES) $(FP)),)
$(PARAM_HEADER): FORCE $(PARAMS) | $(OUT)/inc/include
	@test ! -L $(@D) || { echo "Use a fresh OUT for Gemmini geometry overrides"; exit 1; }
	@set -e; for value in $(foreach v,$(GEOM_OVERRIDES),'$(GEMMINI_$(v))'); do \
		case "$$value" in ''|*[!0-9]*|0*) echo "Expected a positive decimal Gemmini geometry value"; exit 1;; esac; \
	done
	sed $(foreach v,$(GEOM_OVERRIDES),-e 's/^#define $(v) .*/#define $(v) $(GEMMINI_$(v))/') \
	    -e '/^#define MAX_BLOCK_LEN_ACC /c\#if MAX_BYTES < DIM * 4\n#define MAX_BLOCK_LEN_ACC 1\n#else\n#define MAX_BLOCK_LEN_ACC (MAX_BYTES/(DIM*4))\n#endif' \
	    -e 's/^#define GEMMINI_PRECISION_fp32$$/#define GEMMINI_PRECISION_$(PRECISION)/' \
	    $(PARAMS) > $@.tmp
	@if test ! -L $@ && cmp -s $@.tmp $@; then rm $@.tmp; else mv -f $@.tmp $@; fi
endif

$(OUT)/%: $(GEMMINI_TESTS)/bareMetalC/%.c gemmini_cycles.c $(PARAM_HEADER) | $(OUT)/inc/include
	$(CC) $(CFLAGS) $< gemmini_cycles.c $(RUNTIME) $(LDLIBS) -o $@

clean:
	rm -rf $(OUT)

.PHONY: all clean FORCE
