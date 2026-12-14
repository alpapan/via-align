// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Start-up check that the processor supports the instruction-set extensions this binary was compiled with (only those
// listed below are tested). Stops the process with exit status 200 instead of letting it crash later on an illegal
// instruction.

#include <unistd.h>

// Runs before main. Priority 101 is the earliest available to user code, so the check comes before other static
// initialisers that could already use the extended instructions.
__attribute__((constructor(101))) static void check_processor() {
    // Must be called before __builtin_cpu_supports in code that runs as a constructor.
    __builtin_cpu_init();
    bool ok = true;

// AVX, AVX2 and FMA are always tested, the others only if the build flags enable them. The plain build tests nothing:
// portable.hpp makes every test pass.
#ifdef __SSE4_2__
    ok = ok && __builtin_cpu_supports("sse4.2");
#endif
#ifdef __POPCNT__
    ok = ok && __builtin_cpu_supports("popcnt");
#endif
    ok = ok && __builtin_cpu_supports("avx");
    ok = ok && __builtin_cpu_supports("avx2");
    ok = ok && __builtin_cpu_supports("fma");
#ifdef __BMI__
    ok = ok && __builtin_cpu_supports("bmi");
#endif
#ifdef __BMI2__
    ok = ok && __builtin_cpu_supports("bmi2");
#endif
    // _exit leaves at once, without atexit handlers or stream flushing, because the runtime is not fully set up at this
    // point. No message is printed; exit status 200 is the only sign of the failure.
    if (!ok) _exit(200);
}
