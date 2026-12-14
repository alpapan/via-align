// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// fused_sse2.h: floats with a fused multiply-add for plain x86-64, for stretches of code that can be run again.
// The product of two floats is exact as a double; its sum is rounded to a double, then to a float. Rounding twice errs
// only where the double lies midway between two floats, which is mended on the spot, or where the float is under the
// normal ones, of which small() tells at the end; the stretch is then run again in the general form. On rounding twice
// see Boldo and Melquiond, IEEE Trans Comput 57:462 (2008).

#pragma once
#include "s2_more.h"

namespace s2 {
// True if a result under the normal floats was rounded since the last call (the processor's underflow flag).
S2_IN bool small() {
  enum { UNDER = 16 };
  unsigned state;
  __asm__ volatile("stmxcsr %0" : "=m"(state) : : "memory");
  if (__builtin_expect(!(state & UNDER), 1)) return false;
  _mm_setcsr(state & ~UNDER);
  return true;
}

// N vectors of four floats, worked on side by side. f: the floats; l, h: their low and high pair as doubles; the
// compiler drops the form that is not used.
#define FUSED_ALL _Pragma("GCC unroll 4") for (int i = 0; i < N; i++)
template <int N> struct Fused {
  __m128 f[N];
  __m128d l[N], h[N];
  Fused() = default;

  S128_M void set(int i, __m128 x) { f[i] = x, l[i] = _mm_cvtps_pd(x), h[i] = _mm_cvtps_pd(_mm_movehl_ps(x, x)); }

  // The four floats at p, 16-byte aligned.
  S128_M void load(int i, const void* p) {
    auto two = [](const void* p) { return _mm_cvtps_pd((__m128)_mm_loadl_epi64((const Q*)p)); };
    f[i] = _mm_load_ps((const float*)p), l[i] = two(p), h[i] = two((const char*)p + 8);
  }

  // A constant, the same in all lanes of a.
  S128_M Fused(__m512 a) { FUSED_ALL f[i] = _mm512_castps512_ps128(a), l[i] = h[i] = _mm_cvtps_pd(f[i]); }

  // M: 0 is a b + c, 1 is a b - c, 2 is c - a b.
  template <int M> static S128_M Fused sum(const Fused& a, const Fused& b, const Fused& c) {
    Fused r;
    Q midway = zero();
    FUSED_ALL {
      r.l[i] = s2_sum<M>(a.l[i] * b.l[i], c.l[i]);
      r.h[i] = s2_sum<M>(a.h[i] * b.h[i], c.h[i]);
      midway |= _mm_cmpeq_epi32(_mm_slli_epi32(mix<0x88>((Q)r.l[i], (Q)r.h[i]), 3), d32(INT32_MIN));
    }
    if (__builtin_expect(_mm_movemask_epi8(midway), 0)) {
      auto odd = [](__m128d p, __m128d c) { return s2_odd(M == 2 ? -p : p, M == 1 ? -c : c); };
      FUSED_ALL r.l[i] = odd(a.l[i] * b.l[i], c.l[i]), r.h[i] = odd(a.h[i] * b.h[i], c.h[i]);
    }
    FUSED_ALL {
      const __m128 x = _mm_cvtpd_ps(r.l[i]), y = _mm_cvtpd_ps(r.h[i]);
      r.f[i] = _mm_movelh_ps(x, y), r.l[i] = _mm_cvtps_pd(x), r.h[i] = _mm_cvtps_pd(y);
    }
    return r;
  }

#define FUSED_1(name, g)                     \
  friend S128_M Fused name(const Fused& a) { \
    Fused r;                                 \
    FUSED_ALL r.set(i, g);                   \
    return r;                                \
  }
#define FUSED_2(name, g)                                     \
  friend S128_M Fused name(const Fused& a, const Fused& b) { \
    Fused r;                                                 \
    FUSED_ALL r.set(i, g(a.f[i], b.f[i]));                   \
    return r;                                                \
  }
#define FUSED_3(name, M) \
  friend S128_M Fused name(const Fused& a, const Fused& b, const Fused& c) { return sum<M>(a, b, c); }
  FUSED_1(rcp, _mm_div_ps(_mm_set1_ps(1), a.f[i]))
  FUSED_1(root2, _mm_sqrt_ps(a.f[i]))
  FUSED_1(rsq, _mm_div_ps(_mm_set1_ps(1), _mm_sqrt_ps(a.f[i])))
  FUSED_2(operator/, _mm_div_ps)
  FUSED_2(vmax, _mm_max_ps)
  FUSED_2(operator*, _mm_mul_ps)
  FUSED_2(operator+, _mm_add_ps)
  FUSED_2(operator-, _mm_sub_ps)
  FUSED_3(fma_, 0)
  FUSED_3(fms, 1)
  FUSED_3(fnma, 2)
#undef FUSED_1
#undef FUSED_2
#undef FUSED_3
#undef FUSED_ALL
};
}  // namespace s2
