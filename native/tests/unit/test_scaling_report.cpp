#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mixbench/scaling_benchmark.hpp"
#include "mixbench/scaling_report.hpp"

namespace {

mixbench::ScalingMeasurement measurement(const std::string& case_label, int sequence_length, double median_seconds,
                                         mixbench::MeasurementStatus status = mixbench::MeasurementStatus::Measured) {
  mixbench::ScalingMeasurement measurement{case_label, sequence_length};
  measurement.median_seconds = median_seconds;
  measurement.fastest_seconds = median_seconds;
  measurement.peak_memory_bytes = static_cast<std::size_t>(median_seconds) * 1024;
  measurement.status = status;
  return measurement;
}

std::vector<double> power_law(double exponent) {
  const std::vector<int> lengths = {1, 2, 4, 8, 16};
  std::vector<double> values;
  for (int length : lengths) {
    values.push_back(std::pow(static_cast<double>(length), exponent));
  }
  return values;
}

}  // namespace

TEST(ScalingReport, ShouldComputeKnownSlopeForLinearPowerLaw) {
  // value ~ n^1: doubling n doubles the time, i.e. a linear (slope-1) curve.
  const std::vector<double> lengths = {1, 2, 4, 8, 16};
  const std::vector<double> values = power_law(1.0);
  ASSERT_NEAR(mixbench::log_log_slope(lengths, values), 1.0, 1e-9);
}

TEST(ScalingReport, ShouldComputeKnownSlopeForQuadraticPowerLaw) {
  // value ~ n^2: the signature of softmax attention's score matrix.
  const std::vector<double> lengths = {1, 2, 4, 8, 16};
  const std::vector<double> values = power_law(2.0);
  ASSERT_NEAR(mixbench::log_log_slope(lengths, values), 2.0, 1e-9);
}

TEST(ScalingReport, ShouldComputeKnownSlopeForSubLinearPowerLaw) {
  // value ~ n^0.5: the flattening a fixed-window mixer shows as n grows.
  const std::vector<double> lengths = {1, 2, 4, 8, 16};
  const std::vector<double> values = power_law(0.5);
  ASSERT_NEAR(mixbench::log_log_slope(lengths, values), 0.5, 1e-9);
}

TEST(ScalingReport, ShouldThrowWithFewerThanTwoPoints) {
  const std::vector<double> lengths = {1024};
  const std::vector<double> values = {0.01};
  EXPECT_THROW(mixbench::log_log_slope(lengths, values), std::invalid_argument);
}

TEST(ScalingReport, ShouldThrowWhenLengthAndValueCountsDiffer) {
  const std::vector<double> lengths = {1, 2, 4};
  const std::vector<double> values = {1, 4};
  EXPECT_THROW(mixbench::log_log_slope(lengths, values), std::invalid_argument);
}

TEST(ScalingReport, ShouldThrowOnNonPositiveLength) {
  const std::vector<double> lengths = {0, 2, 4};
  const std::vector<double> values = {1, 4, 16};
  EXPECT_THROW(mixbench::log_log_slope(lengths, values), std::invalid_argument);
}

TEST(ScalingReport, ShouldThrowOnNonPositiveValue) {
  const std::vector<double> lengths = {1, 2, 4};
  const std::vector<double> values = {1, 0, 16};
  EXPECT_THROW(mixbench::log_log_slope(lengths, values), std::invalid_argument);
}

// Two points is the smallest valid fit; the boundary the "fewer than two" rule
// rejects must be accepted here.
TEST(ScalingReport, ShouldAcceptExactlyTwoPoints) {
  const std::vector<double> lengths = {1024, 2048};
  const std::vector<double> values = {0.01, 0.02};
  ASSERT_NO_THROW(mixbench::log_log_slope(lengths, values));
}

TEST(ScalingReport, ShouldFitOneRowPerCaseInFirstSeenOrder) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {
      measurement("first", 1024, 0.01), measurement("first", 2048, 0.02),
      measurement("second", 1024, 0.05), measurement("second", 2048, 0.20),
      measurement("first", 4096, 0.04)};
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(measurements);
  ASSERT_EQ(case_scalings.size(), 2u);
  EXPECT_EQ(case_scalings[0].case_label, "first");
  EXPECT_EQ(case_scalings[1].case_label, "second");
  EXPECT_EQ(case_scalings[0].measured_point_count, 3);  // both "first" points counted
  EXPECT_EQ(case_scalings[1].measured_point_count, 2);
}

TEST(ScalingReport, ShouldLeaveSlopeEmptyWhenTooFewMeasuredPoints) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {measurement("sparse", 1024, 0.01),
                                                                  measurement("sparse", 2048, 0.02,
                                                                              mixbench::MeasurementStatus::Failed)};
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(measurements);
  ASSERT_EQ(case_scalings.size(), 1u);
  EXPECT_EQ(case_scalings[0].measured_point_count, 1);
  EXPECT_FALSE(case_scalings[0].time_slope.has_value());
}

TEST(ScalingReport, ShouldWriteHeaderAndOneRowPerMeasurement) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {measurement("spectre", 1024, 0.01),
                                                                  measurement("softmax", 2048, 0.30)};
  const std::string csv = mixbench::scaling_csv(measurements);
  std::istringstream lines(csv);
  std::string header;
  std::getline(lines, header);
  EXPECT_EQ(header, "case,sequence_length,status,median_seconds,fastest_seconds,peak_memory_bytes,failure_reason");
  int data_rows = 0;
  std::string row;
  while (std::getline(lines, row)) {
    if (!row.empty()) {
      ++data_rows;
    }
  }
  EXPECT_EQ(data_rows, 2);
}

TEST(ScalingReport, ShouldMarkThresholdStatusInMarkdown) {
  const std::vector<mixbench::ScalingMeasurement> measurements = {
      measurement("tight", 1024, 0.01), measurement("tight", 2048, 0.02),  // slope ~1 -> meets 2.0
      measurement("loose", 1024, 0.01), measurement("loose", 2048, 0.04),  // slope ~2 -> exceeds 1.5
      measurement("softmax", 1024, 0.01), measurement("softmax", 2048, 0.04)};  // no threshold -> reported
  const std::vector<mixbench::ScalingCaseConfig> cases = {
      {"tight", "spectre", "", 0, 2.0}, {"loose", "spectre", "", 0, 1.5}, {"softmax", "softmax", "", 0, std::nullopt}};
  const std::string markdown = mixbench::scaling_markdown(measurements, cases, "cpu");
  EXPECT_NE(markdown.find("meets"), std::string::npos);
  EXPECT_NE(markdown.find("exceeds"), std::string::npos);
  EXPECT_NE(markdown.find("reported"), std::string::npos);
}
