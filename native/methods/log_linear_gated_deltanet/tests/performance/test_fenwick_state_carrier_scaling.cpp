// Performance test (label performance: asserts a threshold; the presets exclude it). The Fenwick
// carrier does M + 1 = bit_length(n - 1) + 1 batched state updates per chunk, O(n log n) in all, so
// doubling n must cost a little over 2x (log factor 12/11 here), never the 4x of the wide
// mx::split this carrier once used (unstacked_axis.hpp). Run with:
//   ctest --test-dir build/<preset> -L "^performance$" --output-on-failure -V
#include <gtest/gtest.h>

#include "chunk_carrier_timing.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_state_carrier.hpp"

namespace mx = mlx::core;
namespace log_linear = mixbench::log_linear_gated_deltanet;
namespace timing = mixbench::gated_deltanet::testing;

namespace {

constexpr int kChunkCount = 1024;  // the 64k-token bench case at C = 64
constexpr double kMaximumDoublingTimeRatio = 2.6;
constexpr int kTimedRunCount = 7;

// Equal level weights: the timing does not depend on their values, only on how many levels exist.
log_linear::FenwickStateCarrier carrier_for(const timing::CarrierTimingShape& shape, int chunk_count, const mx::Device& device) {
  const int carried_level_count = log_linear::bit_length(chunk_count - 1);
  return log_linear::FenwickStateCarrier(
      mx::full({shape.batch_size, shape.head_count, chunk_count, shape.chunk_length, carried_level_count}, 0.5f,
               mx::float32, device));
}

double fastest_seconds_at(const timing::CarrierTimingShape& shape, int chunk_count, const mx::Device& device) {
  return timing::fastest_forward_backward_seconds(carrier_for(shape, chunk_count, device),
                                                  timing::random_chunk_state_terms(shape, chunk_count, device), device,
                                                  kTimedRunCount);
}

}  // namespace

TEST(FenwickStateCarrierScaling, should_take_at_most_2_6x_the_forward_backward_time_for_twice_the_chunks_on_cpu) {
  const mx::Device cpu(mx::Device::cpu);
  const timing::CarrierTimingShape shape;
  const double seconds_at_chunk_count = fastest_seconds_at(shape, kChunkCount, cpu);
  const double seconds_at_double = fastest_seconds_at(shape, 2 * kChunkCount, cpu);
  timing::report_doubling("Fenwick state carrier", kChunkCount, seconds_at_chunk_count, seconds_at_double);
  EXPECT_LE(seconds_at_double / seconds_at_chunk_count, kMaximumDoublingTimeRatio);
}
