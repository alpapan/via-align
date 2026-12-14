// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// swp_sums.h: the closing part of codes() in swp.h and swp4.h, included as text inside both functions.
// It is not a self-contained header: it uses the locals of the enclosing function (P, k, n0, n1, n2, I, d32, ld,
// SWP_T).
// From the 32-bit sums of weights (n0 by row, n1 and n2 by column) it derives two 16-bit values per lane and stores
// them interleaved in k.r[0..2].

const __m512 ka = _mm512_set1_ps(P.ka), kb = _mm512_set1_ps(P.kb);

// per(n) = ka / (n + kb), computed in float with an exact division and converted to 32-bit integers.
auto per = [&](I n) __attribute__((always_inline)) {
  return _mm512_cvtps_epi32(_mm512_div_ps(ka, _mm512_add_ps(_mm512_cvtepi32_ps(n), kb)));
};
const I r = per(n0), g = d32(P.g), dup = ld(P.dup), place = ld(P.place), bar = d32(P.bar), wout = d32(P.wout);

// Subtracts wout from the 16-bit lanes of t whose index i is at or beyond k.span[h] (unsigned compare).
auto out = [&](I t, I i, int h) __attribute__((always_inline)) {
  return _mm512_mask_sub_epi16(t, _mm512_cmpge_epu16_mask(i, d32(k.span[h])), t, wout);
};

// in: column lanes whose position (place + C2) lies below k.LB; on: row lanes with dup >= BAR2 (signed).
const __mmask32 in = _mm512_cmplt_epu16_mask(_mm512_add_epi16(place, d32(SWP_T(C2))), d32(k.LB)),
                on = _mm512_cmpge_epi16_mask(dup, d32(SWP_T(BAR2)));
// r1, r2: per() of the sums, packed to 16 bits with saturation (r1 plus k.gq; r2 is zero outside `in`). s1, s2: the
// sums scaled by g (mulhrs: n * g / 32768, rounded), s1 plus P.base, then reduced by out(); lanes outside `on` (s1) or
// `in` (s2) hold bar instead.
const I r1 = _mm512_add_epi16(_mm512_packs_epi32(r, r), d32(k.gq)), r2 = _mm512_maskz_packs_epi32(in, per(n1), per(n2)),
        s1 = _mm512_mask_blend_epi16(
            on, bar,
            out(_mm512_add_epi16(_mm512_mulhrs_epi16(_mm512_packs_epi32(n0, n0), g), d32(P.base)),
                _mm512_add_epi16(dup, d32(SWP_T(X2))), 0)),
        s2 = _mm512_mask_blend_epi16(
            in, bar,
            out(_mm512_mulhrs_epi16(_mm512_packs_epi32(n1, n2), g), _mm512_add_epi16(place, d32(SWP_T(C3))), 1));
// Interleave r and s as 16-bit pairs: k.r[0] holds the row values (n0), k.r[1] those of n1, k.r[2] those of n2.
k.r[0] = _mm512_unpacklo_epi16(r1, s1);
k.r[1] = _mm512_unpacklo_epi16(r2, s2);
k.r[2] = _mm512_unpackhi_epi16(r2, s2);
