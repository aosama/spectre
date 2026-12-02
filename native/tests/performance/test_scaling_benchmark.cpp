#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include <gtest/gtest.h>

#include "mixbench/scaling_benchmark.hpp"
#include "mixbench/scaling_report.hpp"

namespace {

// One case per mixer at the shapes the bench measures. The settings string is
// the same YAML the config loader dumps, so the test exercises the real parser.
constexpr char kSpectreFixedSettings[] =
    "d_model: 768\nhead_count: 12\nn_fft: 1024\ngate_hidden_width: 64\ncausal_chunk_count: 4\ngate_pooling: causal_prefix_mean\n";
constexpr char kSpectreFullContextSettings[] =
    "d_model: 768\nhead_count: 12\nn_fft: {sequence_length}\ngate_hidden_width: 64\ncausal_chunk_count: 4\ngate_pooling: causal_prefix_mean\n";

// A small sweep fast enough for CPU CI, but wide enough (four doublings) to fit
// a meaningful log-log slope.
mixbench::ScalingBenchmarkConfig cpu_sweep_config() {
  mixbench::ScalingBenchmarkConfig benchmark;
  benchmark.sequence_lengths = {1024, 2048, 4096, 8192};
  benchmark.batch_size = 1;
  benchmark.d_model = 768;
  benchmark.head_count = 12;
  benchmark.warmup_runs = 1;
  benchmark.timed_runs = 2;
  benchmark.output_directory = "runs/scaling-cpu-test";
  benchmark.cases = {
      {"spectre fixed N=1024", "spectre", kSpectreFixedSettings, 0, 1.15},
      {"spectre full-context N=n", "spectre", kSpectreFullContextSettings, 0, 1.3},
      {"softmax attention", "softmax", "", 8192, std::nullopt},
  };
  return benchmark;
}

double optional_slope(const mixbench::CaseScaling& case_scaling) {
  return case_scaling.time_slope.has_value() ? *case_scaling.time_slope : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

// A measurement that failed (an allocation MLX refused) would make every slope
// below it meaningless, so the whole sweep must succeed before any claim.
TEST(ScalingBenchmark, ShouldMeasureAllCasesWithoutFailure) {
  const mixbench::ScalingBenchmarkConfig benchmark = cpu_sweep_config();
  const std::vector<mixbench::ScalingMeasurement> measurements =
      mixbench::run_scaling_sweep(benchmark, std::cout, mlx::core::Device::cpu);
  ASSERT_GE(measurements.size(), 3u * 4u);
  for (const mixbench::ScalingMeasurement& measurement : measurements) {
    EXPECT_EQ(static_cast<int>(measurement.status), static_cast<int>(mixbench::MeasurementStatus::Measured))
        << "case " << measurement.case_label << " at n=" << measurement.sequence_length << " failed: "
        << measurement.failure_reason;
  }
}

// With measured points the fit is a finite number; with fewer than two points
// it is left empty, which the report then prints as "-".
TEST(ScalingBenchmark, ShouldFitFiniteTimeSlopesWhenEnoughPoints) {
  const std::vector<mixbench::ScalingMeasurement> measurements =
      mixbench::run_scaling_sweep(cpu_sweep_config(), std::cout, mlx::core::Device::cpu);
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(measurements);
  for (const mixbench::CaseScaling& case_scaling : case_scalings) {
    ASSERT_TRUE(case_scaling.time_slope.has_value()) << case_scaling.case_label << " has too few measured points";
    EXPECT_FALSE(std::isnan(*case_scaling.time_slope)) << case_scaling.case_label << " slope is NaN";
  }
}

// The complexity claim at its smallest scale: a fixed-window mixer does one
// window of fixed size per position, so its time grows slower than softmax's
// n x n scores as n doubles. This is robust at small n, unlike an absolute
// slope target, which depends on the device and the full 64k range.
TEST(ScalingBenchmark, ShouldShowSoftmaxScalesFasterThanFixedWindowSpectre) {
  const std::vector<mixbench::ScalingMeasurement> measurements =
      mixbench::run_scaling_sweep(cpu_sweep_config(), std::cout, mlx::core::Device::cpu);
  const std::vector<mixbench::CaseScaling> case_scalings = mixbench::fit_case_scaling(measurements);
  const auto fixed_window = std::find_if(case_scalings.begin(), case_scalings.end(), [](const mixbench::CaseScaling& case_scaling) {
    return case_scaling.case_label == "spectre fixed N=1024";
  });
  const auto softmax = std::find_if(case_scalings.begin(), case_scalings.end(), [](const mixbench::CaseScaling& case_scaling) {
    return case_scaling.case_label == "softmax attention";
  });
  ASSERT_TRUE(fixed_window != case_scalings.end());
  ASSERT_TRUE(softmax != case_scalings.end());
  EXPECT_GT(optional_slope(*softmax), optional_slope(*fixed_window))
      << "softmax should scale faster than the fixed-window SPECTRE case";
}
