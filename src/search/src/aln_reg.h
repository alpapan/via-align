// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// aln_reg.h: binds the vector variables of the alignment kernel in aln_k.cpp to fixed zmm registers.
// Each REG(name, register) entry ties one variable to one register; REG is defined by the file that includes this one.
// Precondition: no function call is made while these variables are in use.

#pragma GCC system_header
REG(a0, "zmm16"); REG(a1, "zmm17"); REG(a2, "zmm18"); REG(a3, "zmm19"); REG(a4, "zmm20"); REG(a5, "zmm21");
REG(b0, "zmm22"); REG(b1, "zmm23"); REG(b2, "zmm24"); REG(b3, "zmm25"); REG(b4, "zmm26"); REG(b5, "zmm27");
REG(wC, "zmm15"); REG(wD, "zmm14"); REG(wE, "zmm13"); REG(wM, "zmm12"); REG(wZ, "zmm11"); REG(vge, "zmm10"); REG(vo, "zmm9"); REG(pick, "zmm8");
