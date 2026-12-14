// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reads the SIMD aligner's settings (qa::knobs and the per-level plans) from the options. Every option is optional; a
// missing one leaves the default declared in align.hpp.

#include "align.hpp"
#include "options.hpp"
#include "weigh.hpp"
#include <string>
namespace qa {
// Fills knobs from the options, then sets up the weighing kernel and calls set_up().
void set_up_from_options() {
    Knobs& k = knobs;

// Reads option q_align_<field> into the Knobs field of the same name and casts the number to the field's type.
#define QA_NUM(x) k.x = decltype(k.x)(options::number("q_align_" #x, k.x))
    QA_NUM(coarse_under);
    QA_NUM(sure);
    QA_NUM(settled);
    QA_NUM(held_end);
    QA_NUM(held_small);
    QA_NUM(held_least);
    QA_NUM(step_from);
    QA_NUM(step_top);
    QA_NUM(step_near);
    QA_NUM(full_step);
    QA_NUM(grow_step);
    QA_NUM(miss);
    QA_NUM(over);
    QA_NUM(link);
    QA_NUM(step);
    QA_NUM(sample);
    QA_NUM(anchors_full);
    QA_NUM(anchors);
    QA_NUM(anchors_last);
    QA_NUM(norm1);
    QA_NUM(norm2);
    QA_NUM(norm_cap);
    QA_NUM(open);
    QA_NUM(far);
    QA_NUM(per_anchor);
    QA_NUM(long_from);
    QA_NUM(anchors_grow);
    QA_NUM(reach1);
    QA_NUM(reach2);
    QA_NUM(grow_by);
    QA_NUM(beyond);
    QA_NUM(beyond_start);
    QA_NUM(beyond_last);
    QA_NUM(twin);
    QA_NUM(same);
    QA_NUM(limit);
    QA_NUM(reach);
    QA_NUM(xs);
    QA_NUM(ys);
    QA_NUM(r0);
    QA_NUM(ds);
    QA_NUM(sigma);
    QA_NUM(match);
    QA_NUM(first);
    QA_NUM(per_a);
    QA_NUM(per_b);
    QA_NUM(longest);
    QA_NUM(best);
    QA_NUM(arm);
    QA_NUM(overlap);
#undef QA_NUM
    // Per-level plans. Only plan[1] to plan[5] can be set; plan[0] keeps its defaults.
    for (int L = 1; L <= 5; ++L) {
        Plan& p = k.plan[L];
        const std::string h = "q_align_" + std::to_string(L) + "_";

// Reads option q_align_<L>_<field> into the Plan field of the same name for level L.
#define QA_NUM(x) p.x = decltype(p.x)(options::number(h + #x, p.x))
        QA_NUM(held);
        QA_NUM(frames);
        QA_NUM(full);
        QA_NUM(band);
        QA_NUM(keep);
        QA_NUM(grow);
        QA_NUM(settle);
        QA_NUM(last);
        QA_NUM(hint_full);
        QA_NUM(hints);
        QA_NUM(anchors);
        QA_NUM(sample);
        QA_NUM(best);
        QA_NUM(per_a);
        QA_NUM(enough);
        QA_NUM(stop1);
        QA_NUM(stop2);
#undef QA_NUM
    }
    kern::weigh_set_up_from_options();
    set_up();
}
}  // namespace qa
