# Additional makefile used only in a fresh predictor-v2 directory.
# BASE is the immutable task-26 build, mounted read-only. Do not relink
# any unaffected probe, kernel or legacy workload.
PRED_IDS := $(shell awk '$$2=="pred" || $$2=="front" {print $$1}' $(CPU)/probes.tsv)
PRED_IMAGES := $(foreach mode,rtl bm se,$(addprefix $(mode)/,$(PRED_IDS)))

.PHONY: predictor-v2
predictor-v2: $(PRED_IMAGES)

pred-v2.o: $(CPU)/probes.S $(CPU)/predictor_init.inc
	$(BM) $(ARCH) -DROCKET_PRED_INIT_V2 -O2 -c $< -o $@

$(addsuffix .v2,$(PRED_IDS)): %.v2: pred-v2.o $(BASE)/%.body $(BASE)/probe-entry.o
	riscv64-unknown-elf-ld -r --no-relax --gc-sections -u roi_entry -u $*_check \
	    -T $(CPU)/roi.ld $(BASE)/$*.body pred-v2.o $(BASE)/probe-entry.o -o $@
	test -z "$$(riscv64-unknown-elf-nm -u $@)"
	$(OBJCOPY) -G roi_entry -G $*_check -G observation $@

$(addprefix rtl/,$(PRED_IDS)): rtl/%: %.v2
	$(BM) $(HTIF) $(BARE) -T $(COMMON)/test.ld $(BASE)/$*.outer $< \
	    $(BASE)/crt.o $(BASE)/syscalls.o -lgcc -o $@

$(addprefix bm/,$(PRED_IDS)): bm/%: %.v2
	$(BM) $(SEMI) $(BARE) -Wl,--wrap=sys_semihost $(BASE)/$*.outer $< \
	    $(BASE)/start.o $(BASE)/publish.o -o $@

$(addprefix se/,$(PRED_IDS)): se/%: %.v2
	$(CC) $(LINK) -Wl,-Ttext-segment=0x500000,--section-start=.roi=0x400000 \
	    $(BASE)/$*.outer $< -o $@
