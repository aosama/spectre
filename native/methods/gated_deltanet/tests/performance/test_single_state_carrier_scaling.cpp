// Performance test (label performance: asserts a threshold; the presets exclude it). The single
// state carrier is a loop over n chunks with constant work per chunk, so doubling n must about
// double its forward + backward time. A wide mx::split once made the backward pass O(n^2) (4x per
// doubling, slower than softmax at 64k tokens); see unstacked_axis.hpp. Run with:
//   ctest --test-dir build/<preset> -L "^performance$" --output-on-failure -V
#include <gtest/gtest.h>

#include "chunk_carrier_timing.hpp"
#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mx = mlx::core;
namespace gated_deltanet = mixbench::gated_deltanet;
namespace timing = mixbench::gated_deltanet::testing;

namespace {

// 1024 chunks is the 64k-token bench case at C = 64. 2.6x leaves room for timing noise and cache
// effects on a linear loop (about 2x) and is well clear of the quadratic behaviour (about 4x).
constexpr int kChunkCount = 1024;
constexpr double kMaximumDoublingTimeRatio = 2.6;
constexpr int kTimedRunCount = 7;

}  // namespace

TEST(SingleStateCarrierScaling, should_take_at_most_2_6x_the_forward_backward_time_for_twice_the_chunks_on_cpu) {
  const mx::Device cpu(mx::Device::cpu);
  const timing::CarrierTimingShape shape;
  const gated_deltanet::SingleStateCarrier carrier;
  const double seconds_at_chunk_count = timing::fastest_forward_backward_seconds(
      carrier, timing::random_chunk_state_terms(shape, kChunkCount, cpu), cpu, kTimedRunCount);
  const double seconds_at_double = timing::fastest_forward_backward_seconds(
      carrier, timing::random_chunk_state_terms(shape, 2 * kChunkCount, cpu), cpu, kTimedRunCount);
  timing::report_doubling("single state carrier", kChunkCount, seconds_at_chunk_count, seconds_at_double);
  EXPECT_LE(seconds_at_double / seconds_at_chunk_count, kMaximumDoublingTimeRatio);
}
