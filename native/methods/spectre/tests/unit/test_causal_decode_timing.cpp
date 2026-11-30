// Performance MEASUREMENT (label performance-measurement, not run by default): reports the
// per-token decode time as the context grows, which must stay flat in t (decision D9). It asserts
// nothing; T4.2 owns the thresholds. Run with:
//   ctest --test-dir build/<preset> -L performance-measurement -E "/gpu$" --output-on-failure -V
#include <gtest/gtest.h>

#include <chrono>
#include <iostream>
#include <numeric>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/spectre/causal_decode_state.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kTokenCount = 1300;  // 20 ring wraps of a 64-slot ring
constexpr int kWindowLength = 50;

class CausalDecodeTiming : public support::DeviceTest {};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CausalDecodeTiming);

TEST_P(CausalDecodeTiming, should_report_per_token_decode_time_in_windows_along_the_context) {
  const mixbench::spectre::SpectreLayerConfig config{32, 4, 64, 16, 4, mixbench::spectre::GatePooling::CausalPrefixMean};
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(config, 1, GetParam());
  mixbench::spectre::CausalDecodeState state(config, parameters, 1, GetParam());
  const mx::array token = support::to_device_array(support::random_float_values(32, 2), {1, 32}, GetParam());

  std::vector<double> window_microseconds_per_token;
  auto window_started_at = std::chrono::steady_clock::now();
  for (int position = 0; position < kTokenCount; ++position) {
    state.step(token);
    if ((position + 1) % kWindowLength == 0) {
      const auto now = std::chrono::steady_clock::now();
      window_microseconds_per_token.push_back(
          std::chrono::duration<double, std::micro>(now - window_started_at).count() / kWindowLength);
      window_started_at = now;
    }
  }
  std::cout << "[measurement] decode microseconds per token, windows of " << kWindowLength << " tokens\n";
  for (std::size_t window = 0; window < window_microseconds_per_token.size(); ++window) {
    std::cout << "  tokens " << window * kWindowLength << "-" << (window + 1) * kWindowLength - 1 << ": "
              << window_microseconds_per_token[window] << " us\n";
  }
  const double first_window = window_microseconds_per_token.front();
  const double last_window = window_microseconds_per_token.back();
  std::cout << "[measurement] last window / first window = " << last_window / first_window << "\n";
  EXPECT_GT(first_window, 0.0);  // the only assertion: the measurement ran
}
