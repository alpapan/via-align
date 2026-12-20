# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Changed for Curatorium from via-align 429759f5: programs are built position-independent, the front end with
# the stack protector and FORTIFY by default, and make test-hardening checks the form programs.

# make                    builds via-align for this machine, into build/
# make test-hardening     checks every form program is position-independent and imports __stack_chk_fail
# make FORMS=all          builds it for every processor of this architecture; via-align picks the form when it runs
# make FORMS="avx2 plain" builds these forms (avx512, wide, avx2, plain; neon on ARM64)
# make test               runs the self-test (needs mkdssp)
# make test-pdb PDB=...   runs a test on PDB entries, which you download first (see test/run_pdb.sh)
# make install PREFIX=... copies the program there (default /usr/local); make uninstall PREFIX=... removes it
# make PROFILE=1 ...      keeps the symbols, for profilers and debuggers
# make V=1 ...            shows the commands in full
#
# build/bin/via-align only picks and starts build/libexec/via-align/via-align-FORM, which holds the front end
# (src/cli) and the search engine (src/search), built for one kind of processor. The alignment engine (src/align) is align-avx2 or align-plain.

BUILD ?= build
ifneq ($(words $(BUILD)),1)
  $(error BUILD must be a path without blanks)
endif
LIBEXEC := $(BUILD)/libexec/via-align
OBJ     := $(BUILD)/obj

ifneq ($(V),1)
.SILENT:
quiet := -s --no-print-directory
endif

# clean and uninstall need no compiler.
ifneq ($(filter-out clean uninstall,$(or $(MAKECMDGOALS),all)),)

# On macOS the name g++ stands for clang; Homebrew's g++ has its version in the name.
newest = $(lastword $(sort $(wildcard $(1)/g++-[1-9][0-9])))
ifeq ($(origin CXX),default)
  CXX := $(or $(if $(filter Darwin,$(shell uname -s)),$(or $(call newest,/opt/homebrew/bin),$(call newest,/usr/local/bin))),g++)
endif
compiler := $(shell $(CXX) -dM -E -x c++ /dev/null 2>/dev/null | sed -n -E 's/^.define __(clang|GNUC)__ /\1/p')
get_gcc  := apt install g++, dnf install gcc-c++ or brew install gcc; name another one with make CXX=g++-14
ifeq ($(compiler),)
  $(error the compiler $(CXX) was not found. via-align needs g++ 11 or later: $(get_gcc))
else ifneq ($(filter clang%,$(compiler)),)
  $(error $(CXX) is clang, which can't build the search engine. via-align needs g++ 11 or later: $(get_gcc))
else ifneq ($(filter $(addprefix GNUC,4 5 6 7 8 9 10),$(compiler)),)
  $(error $(CXX) is too old. via-align needs g++ 11 or later: $(get_gcc))
endif

# Expands to the options if the compiler accepts them.
try = $(shell echo 'int x;' | $(CXX) $(1) -Werror -x c++ -c -o /dev/null - 2>/dev/null && echo '$(1)')
# The same for options of the linker.
try_link = $(shell t=$$(mktemp) && printf '\043include <thread>\n\043include <zlib.h>\nint main() { std::thread([] {}).join(); return !zlibVersion(); }\n' | \
  $(CXX) -std=c++17 -pthread $(CPPFLAGS) -x c++ - -o $$t $(1) $(LDFLAGS) -lz 2>/dev/null && echo '$(1)'; rm -f $$t)

# The instruction sets of this machine, as the compiler names them.
has = $(if $(filter-out $(shell $(CXX) -march=native -dM -E -x c++ /dev/null 2>/dev/null | sed -n 's/^.define __\([A-Za-z0-9_]*\)__ 1$$/\1/p'),$(1)),,yes)
v3 := AVX2 FMA BMI BMI2 LZCNT MOVBE F16C
v4 := $(v3) AVX512F AVX512BW AVX512CD AVX512DQ AVX512VL
v5 := $(v4) AVX512VBMI AVX512VBMI2 AVX512VNNI AVX512BF16 AVX512BITALG AVX512VPOPCNTDQ AVX512IFMA GFNI
machine := $(shell $(CXX) -dumpmachine)
ifneq ($(filter aarch64% arm64%,$(machine)),)
  known := neon
  KINDS := $(if $(filter-out all,$(FORMS)),$(FORMS),neon)
else ifeq ($(filter x86_64% amd64%,$(machine)),)
  $(error via-align is built for x86-64 and ARM64 only)
else
  known := plain avx2 wide avx512
  KINDS := $(if $(filter all,$(FORMS)),$(known),$(or $(FORMS),$(if $(call has,$(v5)),avx512,$(if $(call has,$(v4)),wide,$(if $(call has,$(v3)),avx2,plain)))))
endif
ifneq ($(filter-out $(known),$(KINDS)),)
  $(error FORMS takes all, or some of: $(known))
endif

# What each kind of processor can run. No file of a kind is built for more.
arch_avx512 := -march=x86-64-v4 -mavx512vbmi -mavx512vbmi2 -mavx512vnni -mavx512bf16 -mavx512bitalg -mavx512vpopcntdq -mavx512ifma -mgfni
arch_wide   := -march=x86-64-v4
arch_avx2   := -march=x86-64-v3
arch_plain  := -march=x86-64
arch_neon   := -march=armv8-a

# Programs are position-independent, so the system loads each at an address of its own choosing.
macos := $(findstring darwin,$(machine))
fixed := $(if $(macos),,$(if $(call try_link,-fPIE -pie),-fPIE))
ifeq ($(or $(fixed),$(call try_link,-O0)),)
  $(error zlib was not found: apt install zlib1g-dev or dnf install zlib-devel; if it lies elsewhere, make CPPFLAGS=-I... LDFLAGS=-L...)
endif
LINK := $(if $(fixed),-pie) $(call try_link,-static-libstdc++ -static-libgcc) $(if $(filter 1,$(PROFILE)),,$(call try_link,-s))
comma := ,
LINK += $(or $(call try_link,-Wl$(comma)--gc-sections),$(call try_link,-Wl$(comma)-dead_strip))
COMMON := -std=c++17 -pthread $(fixed) -ffunction-sections -fdata-sections -MD -MP

for_dssp := $(patsubst share/%,$(LIBEXEC)/%,$(wildcard share/*.dic share/*.cif))
all: programs $(BUILD)/bin/via-align $(LIBEXEC)/options.txt $(LIBEXEC)/sources $(for_dssp)
	@echo 'via-align is built: $(BUILD)/bin/via-align'

# $(call announce,TEXT): the recipe of a marker file "begun", made before a part is compiled, so TEXT is shown once
# after its sources change. A build that was stopped and is started again shows no TEXT.
announce = @mkdir -p $(@D); echo '$(1)'; touch $@

# $(call system_headers,FILES,BUT): writes a header that includes every <header> named in FILES that this system has,
# but for those that match BUT.
system_headers = @mkdir -p $(@D); sed -n 's/^ *\# *include *\(<[^>]*>\).*/\1/p' $(1) | grep -Ev '$(or $(2),^$$)' | sort -u | \
  while read -r h; do printf '\#if __has_include(%s)\n\#include %s\n\#endif\n' "$$h" "$$h"; done > $@.new; \
  if cmp -s $@.new $@; then rm $@.new; else mv $@.new $@; fi

include src/search/search.mk

# The alignment engine is a program of its own, built by its own rules: one form for processors with AVX2, one for all others.
align_form = $(if $(filter avx2 wide avx512,$(1)),avx2,plain)
ALIGN_FORMS := $(sort $(foreach k,$(KINDS),$(call align_form,$(k))))
$(ALIGN_FORMS:%=$(OBJ)/align-%/begun): $(OBJ)/align-%/begun: $(wildcard src/align/*.* src/align/*/*.*)
	$(call announce,compiling the alignment engine for $*)
align-%: $(OBJ)/align-%/begun
	@mkdir -p $(LIBEXEC)
	$(MAKE) $(quiet) -f src/align/align.mk -f tools/strict.mk CXX='$(CXX)' ARCH=$(if $(filter avx2,$*),x86-64-v3,plain) ALIGN_BUILD=$(OBJ)/align-$*
	cp -p $(OBJ)/align-$*/pairs $(LIBEXEC)/align-$*

# CPPFLAGS and CXXFLAGS reach the front end alone; the engines have fixed flags.
# The front end is built with the stack protector and FORTIFY unless CXXFLAGS is given.
CXXFLAGS ?= -fstack-protector-strong -D_FORTIFY_SOURCE=3
# The last flags keep the compiler from changing floating-point results.
CLI_FLAGS  = $(COMMON) -O2 -Wall -Wextra $(CPPFLAGS) $(patsubst -Ofast,-O3,$(CXXFLAGS)) -fsigned-char -fno-fast-math -ffp-contract=off
LINK_FLAGS = $(LINK) $(filter-out -Ofast -ffast-math,$(LDFLAGS))
cli_objects = $(patsubst src/cli/%.cpp,$(OBJ)/$(1)/cli/%.front.o,$(sort $(wildcard src/cli/*.cpp))) $(OBJ)/$(1)/start.front.o

$(OBJ)/cli/system_headers.h: $(wildcard src/cli/*)
	$(call system_headers,$^)

define program_rules
$(call cli_objects,$(1)): | $(OBJ)/$(1)/cli/begun
$(OBJ)/$(1)/cli/begun: $(wildcard src/cli/* src/launcher/*)
	$$(call announce,compiling the front end for $(1))

$(call search_objects,$(1)): | $(OBJ)/$(1)/search/begun
$(OBJ)/$(1)/search/begun: $(wildcard src/search/*.* src/search/*/*)
	$$(call announce,compiling the search engine for $(1); this takes a minute or more)

$(OBJ)/$(1)/cli/%.front.o: src/cli/%.cpp src/launcher/front_unit.cpp $(OBJ)/cli/system_headers.h
	@mkdir -p $$(@D)
	$(CXX) $$(CLI_FLAGS) $(arch_$(1)) $(call try,-Wno-subobject-linkage) -DVIA_KIND='"$(1)"' -I$(OBJ)/cli -I. -DUNIT_FILE='"$$<"' -c src/launcher/front_unit.cpp -o $$@

$(OBJ)/$(1)/%.front.o: src/launcher/%.cpp
	@mkdir -p $$(@D)
	$(CXX) $$(CLI_FLAGS) $(arch_$(1)) -c $$< -o $$@

# The front end comes first: where parts share a function of the standard library, its copy serves, which lets exceptions pass.
$(LIBEXEC)/via-align-$(1): $(call cli_objects,$(1)) $(call search_objects,$(1))
	@mkdir -p $$(@D); echo 'linking $$(@F)'
	$(CXX) -pthread -o $$@ $$(filter %.o,$$^) $$(LINK_FLAGS) -lz
endef
$(foreach k,$(KINDS),$(eval $(call program_rules,$(k))) $(eval $(call search_rules,$(k))))

# The slowest files are named first, so that make -j starts them first.
programs: $(foreach k,$(KINDS),$(call search_slow,$(k))) $(ALIGN_FORMS:%=align-%) $(KINDS:%=$(LIBEXEC)/via-align-%)

launcher_flags := -std=c++17 -Os -Wall -Wextra -fno-exceptions -fno-rtti $(arch_$(firstword $(known)))
$(BUILD)/bin/via-align: src/launcher/launcher.cpp
	@mkdir -p $(@D)
	$(CXX) $(launcher_flags) $(fixed) -o $@ $< $(LINK_FLAGS)

$(LIBEXEC)/options.txt: $(wildcard src/align/settings/*.txt src/align/settings/presets/*)
	@mkdir -p $(@D)
	cp -R src/align/settings/. $(@D)/

# Checksums of the search engine's files, of all source files and of the alignment engine's. An index is used only with the same first one (or one of SEARCH_BEFORE in src/cli/search_stage.cpp),
# a work folder with all three, the prepared chains of a database with the third.
SEARCH_FILES := $(sort $(wildcard src/search/*.* src/search/*/*))
OTHER_FILES  := $(sort $(wildcard share/*.dic src/cli/* src/launcher/* src/align/*.* src/align/core/* src/align/fast/* src/align/portable/* src/align/settings/*.txt src/align/settings/presets/*))
$(LIBEXEC)/sources: $(SEARCH_FILES) $(OTHER_FILES)
	@mkdir -p $(@D)
	@echo $$(cat $(SEARCH_FILES) | cksum | tr ' ' -) $$(cat $^ | cksum | tr ' ' -) $$(cat $(filter src/align/%,$^) | cksum | tr ' ' -) > $@

$(for_dssp): $(LIBEXEC)/%: share/%
	@mkdir -p $(@D)
	cp $< $@

-include $(wildcard $(OBJ)/*/*.d $(OBJ)/*/*/*.d $(OBJ)/*/*/*/*.d)
endif

clean:
	rm -rf $(OBJ) $(BUILD)/test $(BUILD)/bin/via-align $(LIBEXEC)

.DELETE_ON_ERROR:
.PHONY: all programs clean

include install.mk
