# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Changed for Curatorium from via-align 429759f5: SEARCH_EXTRA turns the stack protector, stack clash
# protection and FORTIFY on by default, and builds position-independent code.

# search.mk: the rules that build the search engine's objects, with the files of weights/ built in. Included by the Makefile.
# All kinds print the same lines.

SEARCH_DIR := src/search
search_src := $(SEARCH_DIR)/src
# The score from which a pair counts as related; it is part of the version word in the status file.
SEARCH_CUTOFF := 2.9
# TUNE=1: in the kinds avx512 and avx2 the assembly passes through tools/heads.cpp (places jumps) and tools/order.cpp
# (reorders instructions where it can prove the result equal). Both affect speed only; TUNE=0 leaves them out.
# They read the assembly of Linux alone.
TUNE ?= $(if $(macos),0,1)
# Further compiler flags for every file. They come after the flags of search_flags that turn the protections
# off, so the default turns the stack protector, stack clash protection and FORTIFY back on.
SEARCH_EXTRA ?= -fstack-protector-strong -fstack-clash-protection -D_FORTIFY_SOURCE=3 -fPIE

# simd_compat.h supplies the AVX-512 intrinsics that a kind lacks; simd128.h supplies AVX2 on SSE2 or NEON.
search_compat := -include $(search_src)/simd_compat.h -Wno-psabi
search_128    := -include $(search_src)/simd128.h $(search_compat)
search_avx512  = -mprefer-vector-width=512 -mtune=sapphirerapids -mbranch-cost=5
search_wide    = -mtune=skylake-avx512 -mprefer-vector-width=512 $(call try,-Wa$(comma)-mbranches-within-32B-boundaries) $(search_compat) -mbranch-cost=5
search_avx2    = -mtune=znver3 $(search_compat) -mbranch-cost=5
# Without -mno-mmx gcc may keep values in MMX registers, which corrupts the x87 state.
search_plain   = -mtune=generic -mno-mmx -DSS_TARGET_PLAIN $(search_128) -mbranch-cost=5
search_neon    = -fsigned-char -DSS_TARGET_ARM $(call try,-mno-outline-atomics) $(call try,-mbranch-protection=none) \
                 $(call try,-fno-gcse -fno-gcse-after-reload -fno-schedule-insns -fno-optimize-strlen) \
                 $(call try,--param=sccvn-max-alias-queries-per-access=100) \
                 $(call try,--param=dse-max-alias-queries-per-store=32) $(search_128)
search_passes := $(if $(filter 1,$(TUNE)),avx512 avx2)

# -ffp-contract=off: only the fused multiply-adds written in the source are used, so all kinds round alike.
search_flags = $(COMMON) -O3 -ffp-contract=off $(arch_$(1)) $(search_$(1)) -fno-math-errno -fno-trapping-math \
  -frename-registers -falign-functions=64 -fno-exceptions -fno-rtti -fno-stack-protector \
  -fno-stack-clash-protection -fcf-protection=none -U_FORTIFY_SOURCE -fno-asynchronous-unwind-tables \
  -I$(search_src) -I$(OBJ)/search -I. -w $(SEARCH_EXTRA)

search_weights := $(sort $(patsubst %.gz,%,$(notdir $(wildcard $(SEARCH_DIR)/weights/*))))
search_objects = $(patsubst $(search_src)/%.cpp,$(OBJ)/$(1)/search/%.search.o,$(sort $(wildcard $(search_src)/*.cpp))) $(OBJ)/$(1)/search/embedded.search.o
search_slow    = $(patsubst $(search_src)/%.cpp,$(OBJ)/$(1)/search/%.search.o,$(wildcard $(addprefix $(search_src)/,lean.cpp ge.cpp aln_k.cpp)))
search_tools  := $(OBJ)/search/heads $(OBJ)/search/order $(OBJ)/search/orders.bin

define search_rules
search_flags_$(1) := $(call search_flags,$(1))
$(OBJ)/$(1)/search/%.search.o: $(search_src)/%.cpp $(SEARCH_DIR)/unit.cpp $(OBJ)/search/system_headers.h $(SEARCH_DIR)/search.mk $(if $(filter $(1),$(search_passes)),$(search_tools))
	@mkdir -p $$(@D)
ifneq ($(filter $(1),$(search_passes)),)
	$(CXX) $$(search_flags_$(1)) -MT $$@ -MF $$(@:.o=.d) -DUNIT_FILE='"$$<"' -S $(SEARCH_DIR)/unit.cpp -o $$@.0.s
	$$(search_check)
	$(OBJ)/search/heads $$@.0.s $$@.1.s && $(OBJ)/search/order $$@.1.s $$@.2.s $(OBJ)/search/orders.bin && $(CXX) -c $$@.2.s -o $$@ && rm -f $$@.?.s
else
	$(CXX) $$(search_flags_$(1)) -DUNIT_FILE='"$$<"' -c $(SEARCH_DIR)/unit.cpp -o $$@
endif

$(OBJ)/$(1)/search/embedded.search.o: $(OBJ)/search/embedded.cpp
	@mkdir -p $$(@D)
	$(CXX) $(COMMON) $(arch_$(1)) -DKIND='"$(1)"' -c $$< -o $$@
endef

# In the kind avx2 these three files run faster with generic tuning.
$(addprefix $(OBJ)/avx2/search/,lean.search.o aln.search.o aln_k.search.o): search_flags_avx2 = $(subst znver3,generic -fno-tree-ter,$(call search_flags,avx2))

# This file keeps values in named registers, which a call would lose.
$(OBJ)/avx512/search/aln_k.search.o: search_check = if grep -q -w call $@.0.s; then \
  echo "$(CXX) can't build the form avx512 (a call in aln_k.cpp); name the others: make FORMS='wide avx2 plain'"; exit 1; fi

# The intrinsics come with simd128.h, simd_compat.h or unit.cpp.
$(OBJ)/search/system_headers.h: $(wildcard $(search_src)/* $(SEARCH_DIR)/*.h)
	$(call system_headers,$^,intrin.h|arm_neon.h)

$(OBJ)/search/heads $(OBJ)/search/order: $(OBJ)/search/%: $(SEARCH_DIR)/tools/%.cpp
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O1 $< -o $@
$(OBJ)/search/orders.bin: $(SEARCH_DIR)/tools/orders.bin.gz
	@mkdir -p $(@D)
	gzip -dc $< > $@

# embedded.cpp includes each weights file with .incbin and lists it by name for model_file() in common.cpp.
# It also holds the line 'build' of the status file and the cutoff.
$(OBJ)/search/embedded.cpp: $(addprefix $(OBJ)/search/w/,$(search_weights)) $(SEARCH_DIR)/search.mk
	@{ echo '#include <cstdint>'; \
	  echo 'struct Embedded { const char* name; const uint8_t* p; const uint8_t* e; };'; \
	  i=0; for f in $(filter-out %.mk,$^); do \
	    printf 'asm("$(if $(macos),.const,.section .rodata)\\n.balign 64\\nss_w%d:\\n.incbin \\"%s\\"\\n.zero 64\\n.text");\n' $$i $$f; \
	    printf 'extern const uint8_t w%d[] asm("ss_w%d");\n' $$i $$i; i=$$((i + 1)); done; \
	  echo 'extern "C" const Embedded ss_embedded[]; const Embedded ss_embedded[] = {'; \
	  i=0; for n in $(search_weights); do \
	    printf '{"%s", w%d, w%d + %d},\n' $$n $$i $$i $$(wc -c < $(@D)/w/$$n); i=$$((i + 1)); done; \
	  echo '{nullptr, nullptr, nullptr}};'; \
	  echo 'extern "C" const char ss_made[], ss_cutoff[];'; \
	  printf '%s\n' 'const char ss_made[] = "build\tform " KIND "; compiler " __VERSION__ "\n", ss_cutoff[] = "$(SEARCH_CUTOFF)";'; } > $@

$(OBJ)/search/w/%: $(SEARCH_DIR)/weights/%.gz
	@mkdir -p $(@D)
	gzip -dc $< > $@

$(OBJ)/search/w/%: $(SEARCH_DIR)/weights/%
	@mkdir -p $(@D)
	cp $< $@
