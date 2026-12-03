#include "mixbench/log_linear_gated_deltanet/fenwick_state_carrier.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

constexpr int kBatch = 1;
constexpr int kHeads = 2;
constexpr int kChunks = 6;  // chunk index levels m = 1..3
constexpr int kChunkLength = 3;
constexpr int kKeyWidth = 4;
constexpr int kValueWidth = 5;

class FenwickStateCarrierTest : public support::DeviceTest {};

mx::array random_tensor(const mx::Shape& shape, float scale, unsigned seed, const mx::Device& device) {
  std::size_t entry_count = 1;
  for (const int dimension : shape) entry_count *= static_cast<std::size_t>(dimension);
  std::vector<float> entries = support::random_float_values(entry_count, seed);
  for (float& entry : entries) entry *= scale;
  return support::to_device_array(entries, shape, device);
}

// Arbitrary terms: the carrier is plain linear algebra on them, whatever chunk produced them.
gated_deltanet::ChunkStateTerms random_terms(const mx::Device& device) {
  return {random_tensor({kBatch, kHeads, kChunks, kChunkLength, kKeyWidth}, 1.0f, 601, device),
          random_tensor({kBatch, kHeads, kChunks, kKeyWidth, kKeyWidth}, 0.4f, 602, device),
          random_tensor({kBatch, kHeads, kChunks, kKeyWidth, kValueWidth}, 1.0f, 603, device)};
}

mx::array chunk_term(const mx::array& chunked, int chunk_index, const mx::Device& device) {
  return mx::take(chunked, mx::array(chunk_index), 2, device);
}

// One-hot weights on carried level m (column m - 1).
mx::array one_hot_carried_level(int carried_level, const mx::Device& device) {
  std::vector<float> weights(static_cast<std::size_t>(kBatch * kHeads * kChunks * kChunkLength * 3), 0.0f);
  for (std::size_t entry = static_cast<std::size_t>(carried_level - 1); entry < weights.size(); entry += 3) weights[entry] = 1.0f;
  return support::to_device_array(weights, {kBatch, kHeads, kChunks, kChunkLength, 3}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(FenwickStateCarrierTest);

TEST_P(FenwickStateCarrierTest, should_equal_the_single_state_carrier_when_every_carried_lambda_is_one) {
  const gated_deltanet::ChunkStateTerms terms = random_terms(GetParam());
  const gated_deltanet::CarriedReadout fenwick =
      log_linear::FenwickStateCarrier(mx::ones({kBatch, kHeads, kChunks, kChunkLength, 3}, mx::float32, GetParam()))
          .carry(terms, GetParam());
  const gated_deltanet::CarriedReadout single = gated_deltanet::SingleStateCarrier().carry(terms, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(fenwick.inter_chunk_outputs),
                                support::widen_to_double(support::to_host_floats(single.inter_chunk_outputs)), 1e-5, 1e-5));
  EXPECT_TRUE(support::is_close(support::to_host_floats(fenwick.final_state),
                                support::widen_to_double(support::to_host_floats(single.final_state)), 1e-5, 1e-5));
}

TEST_P(FenwickStateCarrierTest, should_put_earlier_chunks_on_the_chunk_index_levels) {
  // Chunk 5 = 0b101: chunk 4 is at m = bit_length(5 ^ 4) = 1, chunks 0..3 at m = 3, nothing at m = 2.
  const gated_deltanet::ChunkStateTerms terms = random_terms(GetParam());
  const mx::Device& device = GetParam();
  mx::array chunks_zero_to_three = mx::zeros({kBatch, kHeads, kKeyWidth, kValueWidth}, mx::float32, device);
  for (int chunk_index = 0; chunk_index < 4; ++chunk_index) {
    chunks_zero_to_three = mx::add(mx::matmul(chunk_term(terms.state_transitions, chunk_index, device), chunks_zero_to_three, device),
                                   chunk_term(terms.state_writes, chunk_index, device), device);
  }
  const mx::array at_level_three = mx::matmul(chunk_term(terms.state_transitions, 4, device), chunks_zero_to_three, device);
  const mx::array chunk_five_queries = chunk_term(terms.effective_queries, 5, device);
  const std::vector<std::pair<int, mx::array>> expected_by_level{
      {1, mx::matmul(chunk_five_queries, chunk_term(terms.state_writes, 4, device), device)},
      {2, mx::zeros({kBatch, kHeads, kChunkLength, kValueWidth}, mx::float32, device)},
      {3, mx::matmul(chunk_five_queries, at_level_three, device)}};
  for (const auto& [carried_level, expected] : expected_by_level) {
    const gated_deltanet::CarriedReadout readout =
        log_linear::FenwickStateCarrier(one_hot_carried_level(carried_level, device)).carry(terms, device);
    EXPECT_TRUE(support::is_close(support::to_host_floats(chunk_term(readout.inter_chunk_outputs, 5, device)),
                                  support::widen_to_double(support::to_host_floats(expected)), 1e-5, 1e-5))
        << "level " << carried_level;
  }
}

TEST_P(FenwickStateCarrierTest, should_reject_too_few_carried_levels_and_mismatched_shapes) {
  const gated_deltanet::ChunkStateTerms terms = random_terms(GetParam());
  EXPECT_THROW(log_linear::FenwickStateCarrier(mx::ones({kBatch, kHeads, kChunks, kChunkLength, 2}, mx::float32, GetParam()))
                   .carry(terms, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(log_linear::FenwickStateCarrier(mx::ones({kBatch, kHeads, kChunks, kChunkLength + 1, 3}, mx::float32, GetParam()))
                   .carry(terms, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(log_linear::FenwickStateCarrier(mx::ones({kBatch, kHeads, kChunks, 3}, mx::float32, GetParam()))
                   .carry(terms, GetParam()),
               std::invalid_argument);
  gated_deltanet::ChunkStateTerms wrong_transitions = terms;
  wrong_transitions.state_transitions = mx::zeros({kBatch, kHeads, kChunks, kKeyWidth, kKeyWidth + 1}, mx::float32, GetParam());
  EXPECT_THROW(log_linear::FenwickStateCarrier(mx::ones({kBatch, kHeads, kChunks, kChunkLength, 3}, mx::float32, GetParam()))
                   .carry(wrong_transitions, GetParam()),
               std::invalid_argument);
}
