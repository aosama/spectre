#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mixbench/scaling_benchmark.hpp"
#include "mixbench/scaling_report.hpp"

namespace {

constexpr std::size_t kOneMebibyte = 1024 * 1024;

mixbench::ScalingMeasurement measurement(const std::string& case_label, int sequence_length, double median_seconds,
                                         mixbench::MeasurementStatus status = mixbench::MeasurementStatus::Measured) {
  mixbench::ScalingMeasurement measurement{case_label, sequence_length};
  measurement.median_seconds = median_seconds;
  measurement.fastest_seconds = median_seconds;
  measurement.peak_memory_bytes = static_cast<std::size_t>(sequence_length) * kOneMebibyte;
  measurement.status = status;
  return measurement;
}

std::vector<double> power_law(const std::vector<double>& lengths, double exponent) {
  std::vector<double> values;
  for (const double length : lengths) {
    values.push_back(std::pow(length, exponent));
  }
  return values;
}

std::vector<std::string> csv_rows(const std::string& csv) {
  std::istringstream lines(csv);
  std::vector<std::string> rows;
  std::string row;
  while (std::getline(lines, row)) {
    rows.push_back(row);
  }
  return rows;
}

const std::vector<double> kDoublingLengths = {1, 2, 4, 8, 16};

}  // namespace

TEST(ScalingReport, should_fit_slope_one_for_a_linear_power_law) {
  ASSERT_NEAR(mixbench::log_log_slope(kDoublingLengths, power_law(kDoublingLengths, 1.0)), 1.0, 1e-9);
}

TEST(ScalingReport, should_fit_slope_two_for_a_quadratic_power_law) {
  ASSERT_NEAR(mixbench::log_log_slope(kDoublingLengths, power_law(kDoublingLengths, 2.0)), 2.0, 1e-9);
}

TEST(ScalingReport, should_fit_a_sub_linear_slope) {
  ASSERT_NEAR(mixbench::log_log_slope(kDoublingLengths, power_law(kDoublingLengths, 0.5)), 0.5, 1e-9);
}

TEST(ScalingReport, should_fit_n_log_n_between_one_and_two) {
  // n log n is the claim under test; its fitted exponent over a doubling sweep sits just above 1.
  const std::vector<double> lengths = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
  std::vector<double> values;
  for (const double length : lengths) {
    values.push_back(length * std::log2(length));
  }
  const double slope = mixbench::log_log_slope(lengths, values);
  EXPECT_GT(slope, 1.0);
  EXPECT_LT(slope, 1.15);
}

TEST(ScalingReport, should_reject_fewer_than_two_points) {
  EXPECT_THROW(mixbench::log_log_slope({1024}, {0.01}), std::invalid_argument);
}

TEST(ScalingReport, should_reject_mismatched_length_and_value_counts) {
  EXPECT_THROW(mixbench::log_log_slope({1, 2, 4}, {1, 4}), std::invalid_argument);
}

TEST(ScalingReport, should_reject_a_non_positive_length) {
  EXPECT_THROW(mixbench::log_log_slope({0, 2, 4}, {1, 4, 16}), std::invalid_argument);
}

TEST(ScalingReport, should_reject_a_non_positive_value) {
  EXPECT_THROW(mixbench::log_log_slope({1, 2, 4}, {1, 0, 16}), std::invalid_argument);
}

TEST(ScalingReport, should_reject_a_single_repeated_length) {
  EXPECT_THROW(mixbench::log_log_slope({1024, 1024}, {0.01, 0.02}), std::invalid_argument);
}

TEST(ScalingReport, should_accept_exactly_two_points) {
  EXPECT_NEAR(mixbench::log_log_slope({1024, 2048}, {0.01, 0.02}), 1.0, 1e-9);
}

TEST(ScalingReport, should_fit_one_row_per_case_in_first_seen_order) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {
      measurement("first", 1024, 0.01), measurement("first", 2048, 0.02), measurement("second", 1024, 0.05),
      measurement("second", 2048, 0.20), measurement("first", 4096, 0.04)};
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(measurements);
  ASSERT_EQ(case_scalings.size(), 2u);
  EXPECT_EQ(case_scalings[0].case_label, "first");
  EXPECT_EQ(case_scalings[1].case_label, "second");
  EXPECT_EQ(case_scalings[0].measured_point_count, 3);
  EXPECT_EQ(case_scalings[1].measured_point_count, 2);
  EXPECT_NEAR(*case_scalings[0].time_slope, 1.0, 1e-9);
  EXPECT_NEAR(*case_scalings[1].time_slope, 2.0, 1e-9);
  EXPECT_NEAR(*case_scalings[0].memory_slope, 1.0, 1e-9);
}

TEST(ScalingReport, should_leave_slopes_empty_when_too_few_points_were_measured) {
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(
      {measurement("sparse", 1024, 0.01), measurement("sparse", 2048, 0.02, mixbench::MeasurementStatus::Failed)});
  ASSERT_EQ(case_scalings.size(), 1u);
  EXPECT_EQ(case_scalings[0].measured_point_count, 1);
  EXPECT_FALSE(case_scalings[0].time_slope.has_value());
  EXPECT_FALSE(case_scalings[0].memory_slope.has_value());
}

TEST(ScalingReport, should_keep_the_time_slope_when_the_device_reports_no_peak_memory) {
  mixbench::ScalingMeasurement first = measurement("no-memory", 1024, 0.01);
  mixbench::ScalingMeasurement second = measurement("no-memory", 2048, 0.02);
  first.peak_memory_bytes = 0;
  second.peak_memory_bytes = 0;
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling({first, second});
  ASSERT_TRUE(case_scalings[0].time_slope.has_value());
  EXPECT_FALSE(case_scalings[0].memory_slope.has_value());
}

TEST(ScalingReport, should_write_a_header_and_one_row_per_measurement) {
  const std::vector<std::string> rows = csv_rows(mixbench::scaling_csv(
      {measurement("spectre", 1024, 0.01),
       measurement("softmax", 2048, 0.30, mixbench::MeasurementStatus::SkippedAboveCaseLimit)}));
  ASSERT_EQ(rows.size(), 3u);
  EXPECT_EQ(rows[0], "case,sequence_length,status,median_seconds,fastest_seconds,peak_memory_bytes,failure_reason");
  EXPECT_EQ(rows[1].rfind("spectre,1024,measured,0.010000,", 0), 0u);
  EXPECT_EQ(rows[2].rfind("softmax,2048,skipped,", 0), 0u);
}

TEST(ScalingReport, should_quote_a_failure_reason_that_contains_commas_quotes_and_newlines) {
  mixbench::ScalingMeasurement failed = measurement("softmax", 65536, 0.0, mixbench::MeasurementStatus::Failed);
  failed.failure_reason = "allocation of 34, \"huge\" GiB\nrefused";
  const std::string csv = mixbench::scaling_csv({failed});
  EXPECT_NE(csv.find(",\"allocation of 34, \"\"huge\"\" GiB\nrefused\"\n"), std::string::npos);
}

TEST(ScalingReport, should_mark_meets_exceeds_reported_and_insufficient_data_in_markdown) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {
      measurement("tight", 1024, 0.01),   measurement("tight", 2048, 0.02),    // slope 1 -> meets 2.0
      measurement("loose", 1024, 0.01),   measurement("loose", 2048, 0.04),    // slope 2 -> exceeds 1.5
      measurement("softmax", 1024, 0.01), measurement("softmax", 2048, 0.04),  // no threshold -> reported
      measurement("thin", 1024, 0.01)};                                        // one point -> insufficient-data
  const std::vector<mixbench::ScalingCaseConfig> cases = {{"tight", "spectre", "", 0, 2.0},
                                                          {"loose", "spectre", "", 0, 1.5},
                                                          {"softmax", "softmax", "", 0, std::nullopt},
                                                          {"thin", "spectre", "", 0, 1.15}};
  const std::string markdown = mixbench::scaling_markdown(measurements, cases, "cpu");
  EXPECT_NE(markdown.find("| tight | 2 | 1.000 | 1.000 | 2.000 | meets |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| loose | 2 | 2.000 | 1.000 | 1.500 | exceeds |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| softmax | 2 | 2.000 | 1.000 | - | reported |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| thin | 1 | - | - | 1.150 | insufficient-data |"), std::string::npos) << markdown;
}

TEST(ScalingReport, should_label_every_per_length_row_with_its_case) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {
      measurement("spectre", 1024, 0.5), measurement("spectre", 2048, 1.0), measurement("softmax", 1024, 0.25),
      measurement("softmax", 2048, 0.0, mixbench::MeasurementStatus::Failed)};
  const std::string markdown = mixbench::scaling_markdown(measurements, {}, "gpu");
  EXPECT_NE(markdown.find("| case | quantity | 1024 | 2048 |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| spectre | median time (s) | 0.5000 | 1.0000 |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| softmax | median time (s) | 0.2500 | - |"), std::string::npos) << markdown;
  EXPECT_NE(markdown.find("| spectre | peak memory (GiB) | 1.0000 | 2.0000 |"), std::string::npos) << markdown;
}
