# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Compiler flags that make the alignment engine compute the same numbers on every processor.
# Add them to every file of the engine and to every program that includes its headers.
# They go with any -march or -mcpu. On x86, -march=x86-64-v3 or newer is several times faster than older ones.
PORTABLE_DIR   := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
PORTABLE_FLAGS := -fno-fast-math -ffp-contract=off -fsigned-char -Wno-psabi -I$(PORTABLE_DIR) -include $(PORTABLE_DIR)/portable.hpp
PORTABLE_HEADERS := $(wildcard $(PORTABLE_DIR)/*.hpp $(PORTABLE_DIR)/*.h)
