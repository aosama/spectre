#include "mixbench/spectre/chunk0_initialization.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kHeadCount = 3;
constexpr int kDHead = 8;
constexpr int kHiddenWidth = 16;
constexpr int kNFft = 32;
constexpr int kBinCount = kNFft / 2 + 1;

class Chunk0Initialization : public support::DeviceTest {};

// A non-constant gate (random output weight and bias, non-trivial LayerNorm): the all-pass
// initialization would make the equivalence below hold trivially (Issue #5, trap 2).
mixbench::spectre::SpectralGateParameters randomized_gate(const mx::Device& device, unsigned seed) {
  mixbench::spectre::SpectralGateParameters parameters =
      mixbench::spectre::make_all_pass_gate_parameters(kHeadCount, kDHead, kHiddenWidth, kNFft, seed, device);
  parameters.output_weight = support::to_device_array(
      support::random_float_values(kHeadCount * kHiddenWidth * 2 * kBinCount, seed + 1),
      {kHeadCount, kHiddenWidth, 2 * kBinCount}, device);
  parameters.output_bias = support::to_device_array(
      support::random_float_values(kHeadCount * 2 * kBinCount, seed + 2), {kHeadCount, 2 * kBinCount}, device);
  parameters.layer_norm_bias = support::to_device_array(
      support::random_float_values(kHeadCount * kDHead, seed + 3), {kHeadCount, kDHead}, device);
  return parameters;
}

mx::array random_descriptors(int row_count, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(kHeadCount * row_count * kDHead, seed),
                                  {kHeadCount, row_count, kDHead}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Chunk0Initialization);

TEST_P(Chunk0Initialization, should_give_every_chunk_the_chunk_zero_gate_for_any_descriptor) {
  const mixbench::spectre::SpectralGateParameters original = randomized_gate(GetParam(), 1);
  const mixbench::spectre::SpectralGateParameters initialized =
      mixbench::spectre::initialize_gate_from_empty_prefix(original, 4, GetParam());

  // What chunk 0 produced before: the original gate on an all-zero descriptor.
  const mx::array zero_descriptor = mx::zeros({kHeadCount, 1, kDHead}, mx::float32, GetParam());
  const mx::array chunk_zero_gate = mixbench::spectre::compute_spectral_gate(original, zero_descriptor, GetParam());

  constexpr int kChunkRows = 5;  // five different descriptors, one per later chunk
  const mx::array gates = mixbench::spectre::compute_spectral_gate(initialized, random_descriptors(kChunkRows, 2, GetParam()), GetParam());
  const std::vector<float> host_gate_real = support::to_host_floats(mx::real(gates, GetParam()));
  const std::vector<float> host_gate_imaginary = support::to_host_floats(mx::imag(gates, GetParam()));
  const std::vector<float> expected_real = support::to_host_floats(mx::real(chunk_zero_gate, GetParam()));
  const std::vector<float> expected_imaginary = support::to_host_floats(mx::imag(chunk_zero_gate, GetParam()));
  for (int head_index = 0; head_index < kHeadCount; ++head_index) {
    for (int row_index = 0; row_index < kChunkRows; ++row_index) {
      for (int bin_index = 0; bin_index < kBinCount; ++bin_index) {
        const std::size_t gate_index = (static_cast<std::size_t>(head_index) * kChunkRows + row_index) * kBinCount + bin_index;
        const std::size_t reference_index = static_cast<std::size_t>(head_index) * kBinCount + bin_index;
        EXPECT_NEAR(host_gate_real[gate_index], expected_real[reference_index], 1e-5)
            << "head " << head_index << " row " << row_index << " bin " << bin_index;
        EXPECT_NEAR(host_gate_imaginary[gate_index], expected_imaginary[reference_index], 1e-5);
      }
    }
  }
}

TEST_P(Chunk0Initialization, should_leave_a_zero_descriptor_gate_unchanged) {
  const mixbench::spectre::SpectralGateParameters original = randomized_gate(GetParam(), 3);
  const mixbench::spectre::SpectralGateParameters initialized = mixbench::spectre::initialize_gate_from_empty_prefix(original, 2, GetParam());
  const mx::array zero_descriptor = mx::zeros({kHeadCount, 1, kDHead}, mx::float32, GetParam());
  const std::vector<float> before = support::to_host_floats(mx::real(mixbench::spectre::compute_spectral_gate(original, zero_descriptor, GetParam()), GetParam()));
  const std::vector<float> after = support::to_host_floats(mx::real(mixbench::spectre::compute_spectral_gate(initialized, zero_descriptor, GetParam()), GetParam()));
  ASSERT_EQ(before.size(), after.size());
  for (std::size_t index = 0; index < before.size(); ++index) EXPECT_NEAR(before[index], after[index], 1e-5);
}

TEST_P(Chunk0Initialization, should_zero_the_output_weight_and_keep_everything_else) {
  const mixbench::spectre::SpectralGateParameters original = randomized_gate(GetParam(), 4);
  const mixbench::spectre::SpectralGateParameters initialized = mixbench::spectre::initialize_gate_from_empty_prefix(original, 4, GetParam());
  for (const float weight : support::to_host_floats(initialized.output_weight)) EXPECT_EQ(weight, 0.0f);
  EXPECT_EQ(support::to_host_floats(initialized.layer_norm_weight), support::to_host_floats(original.layer_norm_weight));
  EXPECT_EQ(support::to_host_floats(initialized.layer_norm_bias), support::to_host_floats(original.layer_norm_bias));
  EXPECT_EQ(support::to_host_floats(initialized.hidden_weight), support::to_host_floats(original.hidden_weight));
  EXPECT_EQ(support::to_host_floats(initialized.hidden_bias), support::to_host_floats(original.hidden_bias));
  EXPECT_EQ(support::to_host_floats(initialized.modrelu_bias), support::to_host_floats(original.modrelu_bias));
}

TEST_P(Chunk0Initialization, should_not_modify_the_parameters_it_was_given) {
  const mixbench::spectre::SpectralGateParameters original = randomized_gate(GetParam(), 5);
  const std::vector<float> weight_before = support::to_host_floats(original.output_weight);
  const std::vector<float> bias_before = support::to_host_floats(original.output_bias);
  mixbench::spectre::initialize_gate_from_empty_prefix(original, 4, GetParam());
  EXPECT_EQ(support::to_host_floats(original.output_weight), weight_before);
  EXPECT_EQ(support::to_host_floats(original.output_bias), bias_before);
}

TEST_P(Chunk0Initialization, should_be_a_no_op_on_the_all_pass_gate) {
  // The all-pass gate already has zero output weight, so its logits are just the bias: unchanged.
  const mixbench::spectre::SpectralGateParameters all_pass =
      mixbench::spectre::make_all_pass_gate_parameters(kHeadCount, kDHead, kHiddenWidth, kNFft, 6, GetParam());
  const mixbench::spectre::SpectralGateParameters initialized = mixbench::spectre::initialize_gate_from_empty_prefix(all_pass, 4, GetParam());
  const std::vector<float> original_bias = support::to_host_floats(all_pass.output_bias);
  const std::vector<float> initialized_bias = support::to_host_floats(initialized.output_bias);
  ASSERT_EQ(original_bias.size(), initialized_bias.size());
  for (std::size_t index = 0; index < original_bias.size(); ++index) EXPECT_NEAR(original_bias[index], initialized_bias[index], 1e-6);
}

TEST_P(Chunk0Initialization, should_support_the_smallest_gate) {
  const mixbench::spectre::SpectralGateParameters tiny = mixbench::spectre::make_all_pass_gate_parameters(1, 1, 1, 2, 7, GetParam());
  const mixbench::spectre::SpectralGateParameters initialized = mixbench::spectre::initialize_gate_from_empty_prefix(tiny, 2, GetParam());
  EXPECT_EQ(initialized.output_bias.shape(), (mx::Shape{1, 4}));
}

TEST_P(Chunk0Initialization, should_reject_fewer_than_two_chunks) {
  const mixbench::spectre::SpectralGateParameters parameters = randomized_gate(GetParam(), 8);
  for (const int too_few_chunks : {1, 0, -3}) {
    EXPECT_THROW(mixbench::spectre::initialize_gate_from_empty_prefix(parameters, too_few_chunks, GetParam()), std::invalid_argument)
        << "causal_chunk_count=" << too_few_chunks;
  }
}
