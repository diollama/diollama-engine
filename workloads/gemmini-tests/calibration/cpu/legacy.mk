# Loaded after the stock Makefile only for calibration. Assertions in
# generated conv sources otherwise embed OUT and shift following data.
CFLAGS += -ffile-prefix-map=$(CURDIR)=tests -ffile-prefix-map=$(GEMMINI_TESTS)=upstream \
          -ffile-prefix-map=$(OUT)=build

# The assembler has no C .file directive. A single compile/link invocation
# leaves GCC's random ccXXXXXX.o in the ELF symbol table. Keep the symbols
# for replay, but give the startup object a stable name and link position.
startup := $(filter %.S,$(RUNTIME))
ifneq ($(startup),)
start_obj := $(OUT)/obj/start.o
RUNTIME := $(subst $(startup),$(start_obj),$(RUNTIME))
$(addprefix $(OUT)/,$(TESTS) $(LOCAL_TESTS)): $(start_obj)
$(start_obj): $(startup)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@
endif
