// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fills the filter's knobs from the q_filter_* options. Kept apart from the filter itself so that only this file
// depends on the options module.

#include "filter.hpp"
#include "options.hpp"
namespace qf {
// Reads each q_filter_* option into the matching field of the global knobs, then calls set_up(). An option that is not
// given leaves the current value of its numeric knob unchanged.
void set_up_from_options() {
    Knobs& k = knobs;
    k.noise = float(options::number("q_filter_noise", k.noise));
    k.most_like = float(options::number("q_filter_most_like", k.most_like));
    k.offset = float(options::number("q_filter_offset", k.offset));
    k.step = int(options::number("q_filter_step", k.step));
    k.pick = float(options::number("q_filter_pick", k.pick));
    k.dense = float(options::number("q_filter_dense", k.dense));
    k.thin = float(options::number("q_filter_thin", k.thin));
    k.open = float(options::number("q_filter_open", k.open));
    k.extend = float(options::number("q_filter_extend", k.extend));
    k.trace_open = float(options::number("q_filter_trace_open", k.trace_open));
    k.trace_extend = float(options::number("q_filter_trace_extend", k.trace_extend));
    k.trace_add = float(options::number("q_filter_trace_add", k.trace_add));
    k.other_share = float(options::number("q_filter_other_share", k.other_share));
    k.trace_room = int(options::number("q_filter_trace_room", k.trace_room));
    set_up();
}
}  // namespace qf
