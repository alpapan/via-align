# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Changed for Curatorium from via-align 429759f5: ALIGN_EXTRA turns the stack protector and FORTIFY on by
# default, and builds position-independent code.

# Build rules of the alignment engine. Include this file from a Makefile, or run
#     make -f align.mk ARCH=x86-64-v3
#
# ARCH         x86-64-v3 (any processor with AVX2 and FMA) or plain (any x86-64, and ARM64)
# ALIGN_BUILD  folder for the objects and the program
# ALIGN_DRIVER source of the pair driver
# ALIGN_EXTRA  further compiler flags for every file
#
# All forms compute the same numbers; portable/portable.mk gives the flags that see to it.
# After changing CXX or ALIGN_EXTRA, build into an empty folder.

ALIGN_DIR   := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
include $(ALIGN_DIR)/portable/portable.mk
ARCH        ?= x86-64-v3
ALIGN_BUILD ?= build/$(ARCH)
ALIGN_EXTRA ?= -fstack-protector-strong -D_FORTIFY_SOURCE=3 -fPIE
ALIGN_DRIVER ?= $(ALIGN_DIR)/pairs.cpp
ifeq ($(origin CXX),default)
CXX := g++
endif

ifeq ($(ARCH),plain)
ALIGN_ARCH :=
else ifeq ($(ARCH),x86-64-v3)
ALIGN_ARCH := -march=x86-64-v3
else
$(error ARCH must be x86-64-v3 or plain)
endif

ALIGN_CORE_FLAGS := -std=c++17 -O2 -pthread -Wall -Wextra $(ALIGN_ARCH) $(ALIGN_EXTRA) $(PORTABLE_FLAGS)
ALIGN_FAST_FLAGS := -std=c++17 -O3 -pthread -Wall -I$(ALIGN_DIR)/core -I$(ALIGN_DIR)/fast \
                    -include $(ALIGN_DIR)/fast/prelude.hpp $(ALIGN_ARCH) $(ALIGN_EXTRA) $(PORTABLE_FLAGS)

ALIGN_HEADERS  := $(wildcard $(ALIGN_DIR)/core/*.hpp $(ALIGN_DIR)/fast/*.hpp) $(PORTABLE_HEADERS) \
                  $(ALIGN_DIR)/align.mk $(ALIGN_DIR)/portable/portable.mk
ALIGN_CORE_OBJ := $(sort $(patsubst $(ALIGN_DIR)/core/%.cpp,$(ALIGN_BUILD)/core/%.o,$(wildcard $(ALIGN_DIR)/core/*.cpp)))
ALIGN_FAST_OBJ := $(sort $(patsubst $(ALIGN_DIR)/fast/%.cpp,$(ALIGN_BUILD)/fast/%.o,$(wildcard $(ALIGN_DIR)/fast/*.cpp)))

$(ALIGN_BUILD)/pairs: $(ALIGN_BUILD)/pairs.o $(ALIGN_FAST_OBJ) $(ALIGN_CORE_OBJ)
	$(CXX) $(ALIGN_FAST_FLAGS) -o $@ $^

$(ALIGN_BUILD)/pairs.o: $(ALIGN_DRIVER) $(ALIGN_HEADERS) $(wildcard $(ALIGN_DIR)/*.hpp)
	@mkdir -p $(@D)
	$(CXX) $(ALIGN_FAST_FLAGS) -c $< -o $@

$(ALIGN_BUILD)/core/%.o: $(ALIGN_DIR)/core/%.cpp $(ALIGN_HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(ALIGN_CORE_FLAGS) -c $< -o $@

$(ALIGN_BUILD)/fast/%.o: $(ALIGN_DIR)/fast/%.cpp $(ALIGN_HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(ALIGN_FAST_FLAGS) -c $< -o $@
