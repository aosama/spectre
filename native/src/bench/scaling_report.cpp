#include "mixbench/scaling_report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mixbench {

// log-log slope via ordinary least squares on (log n, log value): the exponent
// k in value ~ n^k. A slope near 1 is linear, near 2 quadratic. This is the
// whole complexity claim distilled to one number, so the fit is the honest
// least-squares line, not a guess from the two endpoints.
double log_log_slope(const std::vector<double>& sequence_lengths, const std::vector<double>& measured_values) {
  if (sequence_lengths.size() != measured_values.size()) {
    throw std::invalid_argument("log-log slope needs matching length and value counts");
  }
  if (sequence_lengths.size() < 2) {
    throw std::invalid_argument("log-log slope needs at least two measured points");
  }
  for (std::size_t point_index = 0; point_index < sequence_lengths.size(); ++point_index) {
    if (sequence_lengths[point_index] <= 0.0 || measured_values[point_index] <= 0.0) {
      throw std::invalid_argument("log-log slope needs positive lengths and values");
    }
  }

  // Mean of the logged abscissae and ordinates; deviations from the mean make
  // the slope numerically stable instead of dividing two large products.
  const std::size_t point_count = sequence_lengths.size();
  std::vector<double> logged_lengths(point_count);
  std::vector<double> logged_values(point_count);
  double logged_length_sum = 0.0;
  double logged_value_sum = 0.0;
  for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
    logged_lengths[point_index] = std::log(sequence_lengths[point_index]);
    logged_values[point_index] = std::log(measured_values[point_index]);
    logged_length_sum += logged_lengths[point_index];
    logged_value_sum += logged_values[point_index];
  }
  const double logged_length_mean = logged_length_sum / point_count;
  const double logged_value_mean = logged_value_sum / point_count;

  double covariance = 0.0;
  double length_variance = 0.0;
  for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
    const double length_deviation = logged_lengths[point_index] - logged_length_mean;
    const double value_deviation = logged_values[point_index] - logged_value_mean;
    covariance += length_deviation * value_deviation;
    length_variance += length_deviation * length_deviation;
  }
  if (length_variance == 0.0) {
    throw std::invalid_argument("log-log slope needs varied sequence lengths");
  }
  return covariance / length_variance;
}

// Fit both slopes for one case over the points that were actually measured, so
// a skipped or failed length never distorts the exponent.
static CaseScaling fit_one_case(const std::string& case_label, const std::vector<ScalingMeasurement>& case_measurements) {
  CaseScaling case_scaling{case_label};
  std::vector<double> measured_lengths;
  std::vector<double> measured_seconds;
  std::vector<double> measured_memory;
  for (const ScalingMeasurement& measurement : case_measurements) {
    if (measurement.status != MeasurementStatus::Measured) {
      continue;  // a skipped or failed length is not evidence about the slope
    }
    measured_lengths.push_back(static_cast<double>(measurement.sequence_length));
    measured_seconds.push_back(measurement.median_seconds);
    measured_memory.push_back(static_cast<double>(measurement.peak_memory_bytes));
  }
  case_scaling.measured_point_count = static_cast<int>(measured_lengths.size());
  if (measured_lengths.size() >= 2) {
    case_scaling.time_slope = log_log_slope(measured_lengths, measured_seconds);
    case_scaling.memory_slope = log_log_slope(measured_lengths, measured_memory);
  }
  return case_scaling;
}

// One entry per case label, in first-seen order, so the report lists cases the
// config named rather than reordering or deduplicating them.
std::vector<CaseScaling> fit_case_scaling(const std::vector<ScalingMeasurement>& measurements) {
  std::vector<CaseScaling> case_scalings;
  std::vector<std::string> seen_labels;
  for (const ScalingMeasurement& measurement : measurements) {
    const auto label_found = std::find(seen_labels.begin(), seen_labels.end(), measurement.case_label);
    if (label_found == seen_labels.end()) {
      seen_labels.push_back(measurement.case_label);
      case_scalings.push_back(fit_one_case(measurement.case_label, {}));
    }
  }
  for (std::size_t index = 0; index < seen_labels.size(); ++index) {
    std::vector<ScalingMeasurement> case_measurements;
    for (const ScalingMeasurement& measurement : measurements) {
      if (measurement.case_label == seen_labels[index]) {
        case_measurements.push_back(measurement);
      }
    }
    case_scalings[index] = fit_one_case(seen_labels[index], case_measurements);
  }
  return case_scalings;
}

std::string scaling_csv(const std::vector<ScalingMeasurement>& measurements) {
  std::ostringstream document;
  document << "case,sequence_length,status,median_seconds,fastest_seconds,peak_memory_bytes,failure_reason\n";
  for (const ScalingMeasurement& measurement : measurements) {
    const std::string status_text =
        measurement.status == MeasurementStatus::Measured ? "measured"
        : measurement.status == MeasurementStatus::SkippedAboveCaseLimit ? "skipped" : "failed";
    document << measurement.case_label << ',' << measurement.sequence_length << ',' << status_text << ','
             << std::fixed << std::setprecision(6) << measurement.median_seconds << ','
             << measurement.fastest_seconds << ',' << measurement.peak_memory_bytes << ','
             << (measurement.failure_reason.empty() ? "" : measurement.failure_reason) << '\n';
  }
  return document.str();
}

// The ceiling a case is held to, when the config sets one (softmax has none,
// so attention's slope is reported rather than judged). The verdict is
// "meets" when the fitted slope is at or below the ceiling, "exceeds" above it,
// "insufficient-data" when too few lengths were measured to fit.
struct ThresholdVerdict {
  std::string ceiling_text;
  std::string verdict;
};
ThresholdVerdict threshold_verdict(const CaseScaling& case_scaling, const std::vector<ScalingCaseConfig>& cases) {
  const auto threshold_found = std::find_if(cases.begin(), cases.end(),
                                            [&case_scaling](const ScalingCaseConfig& case_config) {
                                              return case_config.label == case_scaling.case_label &&
                                                     case_config.maximum_time_slope.has_value();
                                            });
  if (threshold_found == cases.end() || !threshold_found->maximum_time_slope.has_value()) {
    return {"-", "reported"};  // no ceiling was set for this case
  }
  if (!case_scaling.time_slope.has_value()) {
    return {std::to_string(*threshold_found->maximum_time_slope), "insufficient-data"};
  }
  const bool meets = *case_scaling.time_slope <= *threshold_found->maximum_time_slope;
  return {std::to_string(*threshold_found->maximum_time_slope), meets ? "meets" : "exceeds"};
}

std::string scaling_markdown(const std::vector<ScalingMeasurement>& measurements,
                             const std::vector<ScalingCaseConfig>& cases, const std::string& device_name) {
  const std::vector<CaseScaling> case_scalings = fit_case_scaling(measurements);
  std::ostringstream document;
  document << "# Scaling benchmark\n\n";
  document << "Device: " << device_name << "\n\n";
  document << "Slope of time vs sequence length (lower is better; ~1 linear, ~2 quadratic):\n\n";
  document << "| case | measured points | time slope | threshold | status |\n";
  document << "| --- | ---: | ---: | ---: | --- |\n";
  for (const CaseScaling& case_scaling : case_scalings) {
    const ThresholdVerdict verdict = threshold_verdict(case_scaling, cases);
    const std::string time_slope = case_scaling.time_slope.has_value()
                                       ? std::to_string(*case_scaling.time_slope)
                                       : "-";
    document << "|" << case_scaling.case_label << "|" << case_scaling.measured_point_count << "|" << std::fixed
             << std::setprecision(3) << time_slope << "|" << verdict.ceiling_text << "|" << verdict.verdict << "|\n";
  }
  document << "\nPer-length median time (s) and peak memory (GiB):\n\n";
  document << "| case \\ n |";
  for (const ScalingMeasurement& measurement : measurements) {
    if (measurement.status == MeasurementStatus::Measured) {
      document << measurement.sequence_length << " |";
    }
  }
  document << "\n";
  for (const std::string& case_label : {std::string("time"), std::string("peak_memory")}) {
    document << "|" << case_label << " |";
    for (const ScalingMeasurement& measurement : measurements) {
      if (measurement.status == MeasurementStatus::Measured) {
        const double value = case_label == "time" ? measurement.median_seconds
                                                  : static_cast<double>(measurement.peak_memory_bytes) / (1ULL << 30);
        document << std::fixed << std::setprecision(4) << value << " |";
      }
    }
    document << "\n";
  }
  return document.str();
}

}  // namespace mixbench
