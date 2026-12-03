#pragma once

#include <string>

#include "mixbench/gated_deltanet/gated_delta_settings.hpp"

namespace mixbench::log_linear_gated_deltanet {

// The text of `methods.log_linear_gated_delta`: every key of `methods.gated_delta` (the same gates,
// the same initial values, so the model starts as the E2 model) plus the longest sequence the level
// weights are sized for. Every key is optional.
struct LogLinearGatedDeltaSettings {
  gated_deltanet::GatedDeltaSettings gated_delta;
  // Fixes the number of Fenwick levels, L = bit_length(max_sequence_length - 1) + 1 (11 at GPT-2's
  // 1024), and with it the width of the lambda projection, (d_model, heads * L). A checkpoint is
  // therefore tied to it; a longer sequence is rejected rather than silently given no weight.
  int max_sequence_length = 1024;
};

// The E2 rules, plus: chunk_size a power of two (chunks must be aligned to the Fenwick buckets, so
// every chunk shares one set of intra-chunk level masks) and max_sequence_length >= 1.
// Throws std::invalid_argument.
void validate_log_linear_gated_delta_settings(const LogLinearGatedDeltaSettings& settings);

// Levels the settings provide.
int level_count(const LogLinearGatedDeltaSettings& settings);

// Parses the text of `methods.log_linear_gated_delta` (`{}` gives the defaults). Unknown keys, wrong
// types and rule violations throw std::invalid_argument.
LogLinearGatedDeltaSettings parse_log_linear_gated_delta_method_section(const std::string& section_yaml);

}  // namespace mixbench::log_linear_gated_deltanet
