#include "mixbench/scaling_report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mixbench {

namespace {

constexpr double kBytesPerGibibyte = 1024.0 * 1024.0 * 1024.0;

bool all_positive(const std::vector<double>& measured_values) {
  for (const double measured_value : measured_values) {
    if (!(measured_value > 0.0)) {
      return false;
    }
  }
  return true;
}

// Fit both slopes for one case over the points that were actually measured, so
// a skipped or failed length never distorts the exponent. A device that reports
// no peak memory (0 bytes) still gets its time slope; only the memory slope is
// left empty, because log(0) has no meaning and must not end the whole report.
CaseScaling fit_one_case(const std::string& case_label, const std::vector<ScalingMeasurement>& measurements) {
  CaseScaling case_scaling{case_label};
  std::vector<double> measured_lengths;
  std::vector<double> measured_seconds;
  std::vector<double> measured_memory;
  for (const ScalingMeasurement& measurement : measurements) {
    if (measurement.case_label != case_label || measurement.status != MeasurementStatus::Measured) {
      continue;
    }
    measured_lengths.push_back(static_cast<double>(measurement.sequence_length));
    measured_seconds.push_back(measurement.median_seconds);
    measured_memory.push_back(static_cast<double>(measurement.peak_memory_bytes));
  }
  case_scaling.measured_point_count = static_cast<int>(measured_lengths.size());
  if (measured_lengths.size() >= 2) {
    case_scaling.time_slope = log_log_slope(measured_lengths, measured_seconds);
    if (all_positive(measured_memory)) {
      case_scaling.memory_slope = log_log_slope(measured_lengths, measured_memory);
    }
  }
  return case_scaling;
}

// Distinct values in first-seen order: the report lists cases and lengths in the
// order the config named them instead of re-sorting them.
std::vector<std::string> case_labels_in_order(const std::vector<ScalingMeasurement>& measurements) {
  std::vector<std::string> case_labels;
  for (const ScalingMeasurement& measurement : measurements) {
    if (std::find(case_labels.begin(), case_labels.end(), measurement.case_label) == case_labels.end()) {
      case_labels.push_back(measurement.case_label);
    }
  }
  return case_labels;
}

std::vector<int> measured_lengths_in_order(const std::vector<ScalingMeasurement>& measurements) {
  std::vector<int> sequence_lengths;
  for (const ScalingMeasurement& measurement : measurements) {
    if (measurement.status == MeasurementStatus::Measured &&
        std::find(sequence_lengths.begin(), sequence_lengths.end(), measurement.sequence_length) ==
            sequence_lengths.end()) {
      sequence_lengths.push_back(measurement.sequence_length);
    }
  }
  return sequence_lengths;
}

const ScalingMeasurement* find_measured(const std::vector<ScalingMeasurement>& measurements,
                                        const std::string& case_label, int sequence_length) {
  for (const ScalingMeasurement& measurement : measurements) {
    if (measurement.case_label == case_label && measurement.sequence_length == sequence_length &&
        measurement.status == MeasurementStatus::Measured) {
      return &measurement;
    }
  }
  return nullptr;
}

std::string fixed_text(double number, int decimal_places) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(decimal_places) << number;
  return text.str();
}

std::string status_text(MeasurementStatus status) {
  switch (status) {
    case MeasurementStatus::Measured:
      return "measured";
    case MeasurementStatus::SkippedAboveCaseLimit:
      return "skipped";
    case MeasurementStatus::Failed:
      return "failed";
  }
  return "failed";
}

// RFC 4180 quoting. failure_reason is an exception message, so it can carry
// commas, quotes or newlines that would otherwise split one row into several.
std::string csv_field(const std::string& field_text) {
  if (field_text.find_first_of(",\"\n\r") == std::string::npos) {
    return field_text;
  }
  std::string quoted = "\"";
  for (const char character : field_text) {
    quoted += character == '"' ? std::string("\"\"") : std::string(1, character);
  }
  return quoted + "\"";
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
  for (const ScalingCaseConfig& case_config : cases) {
    if (case_config.label != case_scaling.case_label || !case_config.maximum_time_slope.has_value()) {
      continue;
    }
    const double ceiling = *case_config.maximum_time_slope;
    if (!case_scaling.time_slope.has_value()) {
      return {fixed_text(ceiling, 3), "insufficient-data"};
    }
    return {fixed_text(ceiling, 3), *case_scaling.time_slope <= ceiling ? "meets" : "exceeds"};
  }
  return {"-", "reported"};
}

void write_slope_table(std::ostringstream& document, const std::vector<CaseScaling>& case_scalings,
                       const std::vector<ScalingCaseConfig>& cases) {
  document << "| case | measured points | time slope | memory slope | threshold | status |\n";
  document << "| --- | ---: | ---: | ---: | ---: | --- |\n";
  for (const CaseScaling& case_scaling : case_scalings) {
    const ThresholdVerdict verdict = threshold_verdict(case_scaling, cases);
    const std::string time_slope = case_scaling.time_slope ? fixed_text(*case_scaling.time_slope, 3) : "-";
    const std::string memory_slope = case_scaling.memory_slope ? fixed_text(*case_scaling.memory_slope, 3) : "-";
    document << "| " << case_scaling.case_label << " | " << case_scaling.measured_point_count << " | " << time_slope
             << " | " << memory_slope << " | " << verdict.ceiling_text << " | " << verdict.verdict << " |\n";
  }
}

// One row per case and quantity, one column per measured length, so every
// number in the table names its case. A length a case did not measure shows "-".
void write_per_length_table(std::ostringstream& document, const std::vector<ScalingMeasurement>& measurements) {
  const std::vector<int> sequence_lengths = measured_lengths_in_order(measurements);
  document << "| case | quantity |";
  for (const int sequence_length : sequence_lengths) {
    document << ' ' << sequence_length << " |";
  }
  document << "\n| --- | --- |";
  for (std::size_t column_index = 0; column_index < sequence_lengths.size(); ++column_index) {
    document << " ---: |";
  }
  document << '\n';
  for (const std::string& case_label : case_labels_in_order(measurements)) {
    for (const bool is_time_row : {true, false}) {
      document << "| " << case_label << " | " << (is_time_row ? "median time (s)" : "peak memory (GiB)") << " |";
      for (const int sequence_length : sequence_lengths) {
        const ScalingMeasurement* measured = find_measured(measurements, case_label, sequence_length);
        const double cell_value = measured == nullptr ? 0.0
                                  : is_time_row       ? measured->median_seconds
                                                      : static_cast<double>(measured->peak_memory_bytes) / kBytesPerGibibyte;
        document << ' ' << (measured == nullptr ? std::string("-") : fixed_text(cell_value, 4)) << " |";
      }
      document << '\n';
    }
  }
}

}  // namespace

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
  if (!all_positive(sequence_lengths) || !all_positive(measured_values)) {
    throw std::invalid_argument("log-log slope needs positive lengths and values");
  }
  // Deviations from the means keep the fit numerically stable instead of
  // subtracting two large sums of products.
  const double point_count = static_cast<double>(sequence_lengths.size());
  double logged_length_mean = 0.0;
  double logged_value_mean = 0.0;
  for (std::size_t point_index = 0; point_index < sequence_lengths.size(); ++point_index) {
    logged_length_mean += std::log(sequence_lengths[point_index]) / point_count;
    logged_value_mean += std::log(measured_values[point_index]) / point_count;
  }
  double covariance = 0.0;
  double length_variance = 0.0;
  for (std::size_t point_index = 0; point_index < sequence_lengths.size(); ++point_index) {
    const double length_deviation = std::log(sequence_lengths[point_index]) - logged_length_mean;
    covariance += length_deviation * (std::log(measured_values[point_index]) - logged_value_mean);
    length_variance += length_deviation * length_deviation;
  }
  if (length_variance == 0.0) {
    throw std::invalid_argument("log-log slope needs varied sequence lengths");
  }
  return covariance / length_variance;
}

std::vector<CaseScaling> fit_case_scaling(const std::vector<ScalingMeasurement>& measurements) {
  std::vector<CaseScaling> case_scalings;
  for (const std::string& case_label : case_labels_in_order(measurements)) {
    case_scalings.push_back(fit_one_case(case_label, measurements));
  }
  return case_scalings;
}

std::string scaling_csv(const std::vector<ScalingMeasurement>& measurements) {
  std::ostringstream document;
  document << "case,sequence_length,status,median_seconds,fastest_seconds,peak_memory_bytes,failure_reason\n";
  for (const ScalingMeasurement& measurement : measurements) {
    document << csv_field(measurement.case_label) << ',' << measurement.sequence_length << ','
             << status_text(measurement.status) << ',' << fixed_text(measurement.median_seconds, 6) << ','
             << fixed_text(measurement.fastest_seconds, 6) << ',' << measurement.peak_memory_bytes << ','
             << csv_field(measurement.failure_reason) << '\n';
  }
  return document.str();
}

std::string scaling_markdown(const std::vector<ScalingMeasurement>& measurements,
                             const std::vector<ScalingCaseConfig>& cases, const std::string& device_name) {
  std::ostringstream document;
  document << "# Scaling benchmark\n\nDevice: " << device_name << "\n\n";
  document << "Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):\n\n";
  write_slope_table(document, fit_case_scaling(measurements), cases);
  document << "\nPer-length median time and peak memory:\n\n";
  write_per_length_table(document, measurements);
  return document.str();
}

}  // namespace mixbench
