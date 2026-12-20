# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Installing and testing. The Makefile includes this file.
# Changed for Curatorium from via-align 429759f5: adds the test-hardening target.

PREFIX ?= /usr/local
# The place to install to, quoted for the shell: it may hold blanks.
target := '$(subst ','\'',$(DESTDIR)$(PREFIX))'

# Stop before the build if a folder to be written, or its nearest parent that exists, is closed to this user.
ifneq ($(filter install,$(MAKECMDGOALS)),)
  closed := $(shell for d in $(target)/bin $(target)/libexec $(target)/libexec/via-align $(target)/share/via-align; do \
    while [ ! -e "$$d" ]; do d=$$(dirname "$$d"); done; [ -w "$$d" ] || echo "$$d"; done)
  ifneq ($(closed),)
    $(error no permission to write to $(DESTDIR)$(PREFIX). Run make install PREFIX=$$HOME/.local or give another folder of your own)
  endif
endif

install: all
	rm -rf $(target)/libexec/via-align $(addprefix $(target)/share/via-align/,README.md METHODS.md DEPENDENCIES.md LICENSE NOTICE example)
	mkdir -p $(target)/bin $(target)/libexec $(target)/share/via-align
	cp -R $(LIBEXEC) $(target)/libexec/via-align
	cp -R README.md METHODS.md DEPENDENCIES.md LICENSE NOTICE example $(target)/share/via-align/
	rm -f $(target)/bin/via-align
	cp $(BUILD)/bin/via-align $(target)/bin/via-align
	@echo via-align is installed in $(target)/bin
	@case ":$$PATH:" in *:$(target)/bin:*) ;; *) echo 'Put that folder on the PATH:' export PATH=\"$(target)/bin:'$$PATH'\";; esac
	@command -v mkdssp > /dev/null || test -x $(target)/bin/mkdssp || echo 'mkdssp was not found. via-align needs version 4.3 or later: conda install -c conda-forge dssp'

uninstall:
	@test -e $(target)/bin/via-align -o -e $(target)/libexec/via-align || { echo via-align is not installed in $(target)'; give the PREFIX that was used to install it'; exit 1; }
	rm -rf $(target)/libexec/via-align $(addprefix $(target)/share/via-align/,README.md METHODS.md DEPENDENCIES.md LICENSE NOTICE example)
	rm -f $(target)/bin/via-align
	rmdir $(target)/share/via-align 2> /dev/null || true
	@echo via-align is removed from $(target)

$(BUILD)/test/make_chains: test/make_chains.cpp
	@mkdir -p $(@D)
	$(CXX) $(filter-out -MD -MP,$(CLI_FLAGS)) -o $@ $< $(LINK_FLAGS)

test: all $(BUILD)/test/make_chains
	bash test/portable/run.sh $(CXX)
	sh test/run.sh $(BUILD) > $(BUILD)/test/log; code=$$?; cat $(BUILD)/test/log; exit $$code

test-pdb: all
	sh test/run_pdb.sh $(BUILD) "$(PDB)"

# The protection check: every form program is position-independent and imports __stack_chk_fail.
test-hardening: all
	sh test/hardening.sh $(BUILD)

.PHONY: install uninstall test test-pdb test-hardening
