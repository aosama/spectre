#pragma once

#include <optional>
#include <string>
#include <vector>

#include "mixbench/scaling_benchmark.hpp"

namespace mixbench {

// Least-squares slope of log(value) against log(sequence length): the
// exponent k in value ~ n^k. Throws std::invalid_argument for fewer than two
// points, mismatched lengths, or a non-positive length or value.
double log_log_slope(const std::vector<double>& sequence_lengths, const std::vector<double>& measured_values);

struct CaseScaling {
  std::string case_label;
  int measured_point_count = 0;
  // Empty when fewer than two lengths were measured. Defaults to empty so the
  // one-field aggregate init in the fit stays warning-clean under -Werror.
  std::optional<double> time_slope = std::nullopt;
  std::optional<double> memory_slope = std::nullopt;
};

// One entry per case label, in first-seen order, fitted over the measured points only.
std::vector<CaseScaling> fit_case_scaling(const std::vector<ScalingMeasurement>& measurements);

// One row per measurement: case,sequence_length,status,median_seconds,fastest_seconds,peak_memory_bytes,failure_reason.
std::string scaling_csv(const std::vector<ScalingMeasurement>& measurements);

// A Markdown summary: the slope table against each case's threshold (when the
// config sets one), then the per-length times and peak memory.
std::string scaling_markdown(const std::vector<ScalingMeasurement>& measurements,
                             const std::vector<ScalingCaseConfig>& cases, const std::string& device_name);

}  // namespace mixbench
