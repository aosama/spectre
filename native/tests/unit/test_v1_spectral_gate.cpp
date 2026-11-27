#include "spectre/v1_spectral_gate.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "naive_reference.hpp"
#include "spectre/modrelu.hpp"

namespace mx = mlx::core;
namespace support = spectre::testing;

namespace {

constexpr int kHeadCount = 3;
constexpr int kRowCount = 4;
constexpr int kDHead = 8;
constexpr int kHiddenWidth = 16;
constexpr int kNFft = 32;
constexpr int kBinCount = kNFft / 2 + 1;  // F = 17
constexpr double kForwardAtol = 1e-4;
constexpr double kForwardRtol = 1e-4;

class V1SpectralGate : public support::DeviceTest {};

// Host copies of every gate tensor plus the matching device parameters, so the
// same random values feed both MLX and the double-precision oracle.
struct GateCase {
  std::vector<std::vector<float>> host_tensors;  // pooled, then the seven parameters in struct order
  std::vector<mx::Shape> shapes;
  spectre::oracle::NaiveGateParameters naive_parameters;
  std::vector<double> naive_pooled_queries;
};

mx::Shape parameter_shape(int tensor_index, int head_count, int d_head, int hidden_width, int bin_count,
                          int row_count) {
  switch (tensor_index) {
    case 0: return {head_count, row_count, d_head};
    case 1: case 2: return {head_count, d_head};
    case 3: return {head_count, d_head, hidden_width};
    case 4: return {head_count, hidden_width};
    case 5: return {head_count, hidden_width, 2 * bin_count};
    case 6: return {head_count, 2 * bin_count};
    default: return {head_count, bin_count};
  }
}

// Non-constant gate: random output weights and biases (the all-pass init would make every test vacuous, trap 2).
GateCase make_random_case(int head_count, int row_count, int d_head, int hidden_width, int bin_count,
                          unsigned seed, bool zero_first_row) {
  GateCase gate_case;
  const std::vector<float> scales = {1.0f, 1.0f, 0.2f, 0.5f, 0.3f, 0.5f, 0.5f, 0.1f};
  for (int tensor_index = 0; tensor_index < 8; ++tensor_index) {
    const mx::Shape shape = parameter_shape(tensor_index, head_count, d_head, hidden_width, bin_count, row_count);
    const std::size_t element_count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    std::vector<float> values = support::random_float_values(element_count, seed + tensor_index);
    for (float& value : values) value *= scales[tensor_index];
    if (tensor_index == 1) for (float& value : values) value += 1.0f;  // LayerNorm scale around 1
    gate_case.host_tensors.push_back(std::move(values));
    gate_case.shapes.push_back(shape);
  }
  if (zero_first_row) {  // the chunk-0 case: an empty-prefix (all-zero) descriptor
    for (int head_index = 0; head_index < head_count; ++head_index) {
      std::fill_n(gate_case.host_tensors[0].begin() + static_cast<std::size_t>(head_index) * row_count * d_head, d_head, 0.0f);
    }
  }
  auto widen = [&](int tensor_index) { return support::widen_to_double(gate_case.host_tensors[tensor_index]); };
  gate_case.naive_pooled_queries = widen(0);
  gate_case.naive_parameters = {widen(1), widen(2), widen(3), widen(4), widen(5), widen(6), widen(7),
                                head_count, d_head, hidden_width, bin_count};
  return gate_case;
}

spectre::SpectralGateParameters device_parameters(const GateCase& gate_case, const mx::Device& device) {
  auto tensor = [&](int tensor_index) {
    return support::to_device_array(gate_case.host_tensors[tensor_index], gate_case.shapes[tensor_index], device);
  };
  return spectre::SpectralGateParameters{tensor(1), tensor(2), tensor(3), tensor(4), tensor(5), tensor(6), tensor(7)};
}

mx::array device_pooled_queries(const GateCase& gate_case, const mx::Device& device) {
  return support::to_device_array(gate_case.host_tensors[0], gate_case.shapes[0], device);
}

// sum(real(g) * A + imag(g) * B) over all inputs [pooled, 7 parameters, A, B]: a scalar that
// depends on every gate output through both complex components.
std::vector<mx::array> gate_projection_loss(const std::vector<mx::array>& inputs) {
  const spectre::SpectralGateParameters parameters{inputs[1], inputs[2], inputs[3], inputs[4],
                                                   inputs[5], inputs[6], inputs[7]};
  const mx::array gate = spectre::compute_spectral_gate(parameters, inputs[0]);
  return {mx::sum(mx::add(mx::multiply(mx::real(gate), inputs[8]), mx::multiply(mx::imag(gate), inputs[9])))};
}

}  // namespace

SPECTRE_INSTANTIATE_DEVICE_TESTS(V1SpectralGate);

TEST_P(V1SpectralGate, should_emit_one_plus_zero_j_for_the_all_pass_initialization) {
  const spectre::SpectralGateParameters parameters =
      spectre::make_all_pass_gate_parameters(kHeadCount, kDHead, kHiddenWidth, kNFft, 1, GetParam());
  const std::vector<float> host_queries = support::random_float_values(kHeadCount * kRowCount * kDHead, 2);
  const mx::array queries = support::to_device_array(host_queries, {kHeadCount, kRowCount, kDHead}, GetParam());
  const mx::array gate = spectre::compute_spectral_gate(parameters, queries, GetParam());
  ASSERT_EQ(gate.shape(), (mx::Shape{kHeadCount, kRowCount, kBinCount}));
  ASSERT_EQ(gate.dtype(), mx::complex64);
  for (const float real_entry : support::to_host_floats(mx::real(gate, GetParam()))) EXPECT_NEAR(real_entry, 1.0f, 1e-6);
  for (const float imaginary_entry : support::to_host_floats(mx::imag(gate, GetParam()))) EXPECT_NEAR(imaginary_entry, 0.0f, 1e-6);
}

TEST_P(V1SpectralGate, should_build_the_all_pass_parameters_as_specified) {
  const spectre::SpectralGateParameters parameters =
      spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 5, GetParam());  // F = 5, 2F = 10
  for (const float weight : support::to_host_floats(parameters.output_weight)) EXPECT_EQ(weight, 0.0f);
  const std::vector<float> output_bias = support::to_host_floats(parameters.output_bias);
  ASSERT_EQ(output_bias.size(), 20u);
  for (int head_index = 0; head_index < 2; ++head_index) {
    for (int slot = 0; slot < 10; ++slot) {
      EXPECT_EQ(output_bias[head_index * 10 + slot], slot % 2 == 0 ? 1.0f : 0.0f) << "slot " << slot;
    }
  }
  for (const float scale : support::to_host_floats(parameters.layer_norm_weight)) EXPECT_EQ(scale, 1.0f);
  for (const float shift : support::to_host_floats(parameters.layer_norm_bias)) EXPECT_EQ(shift, 0.0f);
  for (const float bias : support::to_host_floats(parameters.modrelu_bias)) EXPECT_EQ(bias, 0.0f);
}

TEST_P(V1SpectralGate, should_draw_reproducible_hidden_weights_from_the_seed) {
  const auto first = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 7, GetParam());
  const auto repeated = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 7, GetParam());
  const auto other_seed = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 8, GetParam());
  EXPECT_EQ(support::to_host_floats(first.hidden_weight), support::to_host_floats(repeated.hidden_weight));
  EXPECT_NE(support::to_host_floats(first.hidden_weight), support::to_host_floats(other_seed.hidden_weight));
}

TEST_P(V1SpectralGate, should_match_the_double_precision_oracle_with_a_randomized_gate) {
  for (const bool zero_first_row : {false, true}) {
    const GateCase gate_case = make_random_case(kHeadCount, kRowCount, kDHead, kHiddenWidth, kBinCount, 10, zero_first_row);
    const mx::array gate = spectre::compute_spectral_gate(device_parameters(gate_case, GetParam()),
                                                          device_pooled_queries(gate_case, GetParam()), GetParam());
    const spectre::oracle::NaiveComplexParts expected =
        spectre::oracle::naive_spectral_gate(gate_case.naive_parameters, gate_case.naive_pooled_queries, kRowCount);
    EXPECT_TRUE(support::is_close(support::to_host_floats(mx::real(gate, GetParam())), expected.real, kForwardAtol, kForwardRtol))
        << "real, zero_first_row=" << zero_first_row;
    EXPECT_TRUE(support::is_close(support::to_host_floats(mx::imag(gate, GetParam())), expected.imaginary, kForwardAtol, kForwardRtol))
        << "imaginary, zero_first_row=" << zero_first_row;
  }
}

TEST_P(V1SpectralGate, should_depend_on_its_input_when_the_gate_is_randomized) {
  // Guards against a vacuous setup: a constant gate could not detect a gate reading the wrong tokens.
  const GateCase first = make_random_case(kHeadCount, kRowCount, kDHead, kHiddenWidth, kBinCount, 20, false);
  GateCase second = first;
  second.host_tensors[0] = support::random_float_values(second.host_tensors[0].size(), 999);
  const spectre::SpectralGateParameters parameters = device_parameters(first, GetParam());
  const std::vector<float> first_real = support::to_host_floats(mx::real(
      spectre::compute_spectral_gate(parameters, device_pooled_queries(first, GetParam()), GetParam()), GetParam()));
  const std::vector<float> second_real = support::to_host_floats(mx::real(
      spectre::compute_spectral_gate(parameters, device_pooled_queries(second, GetParam()), GetParam()), GetParam()));
  double total_difference = 0.0;
  for (std::size_t index = 0; index < first_real.size(); ++index) total_difference += std::abs(first_real[index] - second_real[index]);
  EXPECT_GT(total_difference / first_real.size(), 1e-3);
}

TEST_P(V1SpectralGate, should_interleave_real_parts_at_even_indices) {
  // Zero weights: the gate logits are just output_bias = [1, 2, 3, ..., 2F]; with modReLU bias 0
  // g_k = (logit[2k], logit[2k + 1]) = (2k + 1, 2k + 2).
  spectre::SpectralGateParameters parameters =
      spectre::make_all_pass_gate_parameters(1, 2, 3, 6, 1, GetParam());  // F = 4, 2F = 8
  std::vector<float> counting_bias(8);
  std::iota(counting_bias.begin(), counting_bias.end(), 1.0f);
  parameters.output_bias = support::to_device_array(counting_bias, {1, 8}, GetParam());
  const mx::array queries = support::to_device_array({0.3f, -0.2f}, {1, 1, 2}, GetParam());
  const mx::array gate = spectre::compute_spectral_gate(parameters, queries, GetParam());
  const std::vector<float> real_parts = support::to_host_floats(mx::real(gate, GetParam()));
  const std::vector<float> imaginary_parts = support::to_host_floats(mx::imag(gate, GetParam()));
  for (int bin_index = 0; bin_index < 4; ++bin_index) {
    EXPECT_NEAR(real_parts[bin_index], 2.0f * bin_index + 1.0f, 1e-5) << "bin " << bin_index;
    EXPECT_NEAR(imaginary_parts[bin_index], 2.0f * bin_index + 2.0f, 1e-5) << "bin " << bin_index;
  }
}

TEST_P(V1SpectralGate, should_evaluate_gelu_with_the_tanh_approximation) {
  const mx::array activations = support::to_device_array({0.0f, 1.0f, -1.0f, 6.0f, -6.0f}, {5}, GetParam());
  const std::vector<float> activated = support::to_host_floats(spectre::gelu_tanh(activations, GetParam()));
  EXPECT_NEAR(activated[0], 0.0f, 1e-7);
  EXPECT_NEAR(activated[1], 0.841192f, 1e-5);
  EXPECT_NEAR(activated[2], -0.158808f, 1e-5);
  EXPECT_NEAR(activated[3], 6.0f, 1e-4);   // large positive: identity
  EXPECT_NEAR(activated[4], 0.0f, 1e-4);   // large negative: zero
}

TEST_P(V1SpectralGate, should_support_the_smallest_shapes) {
  const GateCase gate_case = make_random_case(1, 1, 1, 1, 2, 30, false);  // n_fft = 2 -> F = 2
  const mx::array gate = spectre::compute_spectral_gate(device_parameters(gate_case, GetParam()),
                                                        device_pooled_queries(gate_case, GetParam()), GetParam());
  ASSERT_EQ(gate.shape(), (mx::Shape{1, 1, 2}));
  const spectre::oracle::NaiveComplexParts expected =
      spectre::oracle::naive_spectral_gate(gate_case.naive_parameters, gate_case.naive_pooled_queries, 1);
  EXPECT_TRUE(support::is_close(support::to_host_floats(mx::real(gate, GetParam())), expected.real, kForwardAtol, kForwardRtol));
}

TEST_P(V1SpectralGate, should_match_finite_differences_for_every_parameter) {
  // Real parameters flow through complex intermediates (trap 14): prove the gradient convention
  // with central differences, not just by trusting autodiff.
  constexpr float kStep = 1e-3f;
  constexpr int kSamplesPerTensor = 6;
  const GateCase gate_case = make_random_case(2, 3, 4, 6, 5, 40, false);
  const int output_count = 2 * 3 * 5;
  std::vector<std::vector<float>> host_inputs = gate_case.host_tensors;
  std::vector<mx::Shape> shapes = gate_case.shapes;
  host_inputs.push_back(support::random_float_values(output_count, 91));
  host_inputs.push_back(support::random_float_values(output_count, 92));
  shapes.push_back({2, 3, 5});
  shapes.push_back({2, 3, 5});

  auto evaluate_loss = [&](const std::vector<std::vector<float>>& tensors) {
    std::vector<mx::array> inputs;
    for (std::size_t index = 0; index < tensors.size(); ++index) inputs.push_back(support::to_device_array(tensors[index], shapes[index], GetParam()));
    const mx::array loss = gate_projection_loss(inputs)[0];
    mx::eval(loss);
    return loss.item<float>();
  };

  std::vector<mx::array> inputs;
  for (std::size_t index = 0; index < host_inputs.size(); ++index) inputs.push_back(support::to_device_array(host_inputs[index], shapes[index], GetParam()));
  const auto value_and_gradients = mx::value_and_grad(gate_projection_loss, std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
  const std::vector<mx::array> gradients = value_and_gradients(inputs).second;

  for (int tensor_index = 0; tensor_index < 8; ++tensor_index) {
    const std::vector<float> analytic = support::to_host_floats(gradients[tensor_index]);
    const std::size_t element_count = host_inputs[tensor_index].size();
    for (int sample = 0; sample < kSamplesPerTensor; ++sample) {
      const std::size_t entry = (element_count * sample) / kSamplesPerTensor;
      std::vector<std::vector<float>> shifted = host_inputs;
      shifted[tensor_index][entry] += kStep;
      const float loss_up = evaluate_loss(shifted);
      shifted[tensor_index][entry] -= 2 * kStep;
      const float loss_down = evaluate_loss(shifted);
      const double numeric_gradient = (loss_up - loss_down) / (2.0 * kStep);
      EXPECT_NEAR(analytic[entry], numeric_gradient, 2e-3 + 2e-2 * std::abs(numeric_gradient))
          << "tensor " << tensor_index << " entry " << entry;
    }
  }
}

TEST_P(V1SpectralGate, should_reject_pooled_queries_that_are_not_three_dimensional) {
  const spectre::SpectralGateParameters parameters = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 1, GetParam());
  EXPECT_THROW(spectre::compute_spectral_gate(parameters, mx::zeros({2, 4}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}

TEST_P(V1SpectralGate, should_reject_a_head_count_mismatch) {
  const spectre::SpectralGateParameters parameters = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 1, GetParam());
  EXPECT_THROW(spectre::compute_spectral_gate(parameters, mx::zeros({3, 5, 4}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}

TEST_P(V1SpectralGate, should_reject_a_feature_width_mismatch) {
  const spectre::SpectralGateParameters parameters = spectre::make_all_pass_gate_parameters(2, 4, 6, 8, 1, GetParam());
  EXPECT_THROW(spectre::compute_spectral_gate(parameters, mx::zeros({2, 5, 7}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}

TEST_P(V1SpectralGate, should_reject_an_odd_output_width) {
  spectre::SpectralGateParameters parameters = spectre::make_all_pass_gate_parameters(1, 4, 6, 8, 1, GetParam());
  parameters.output_weight = mx::zeros({1, 6, 9}, mx::float32, GetParam());
  parameters.output_bias = mx::zeros({1, 9}, mx::float32, GetParam());
  EXPECT_THROW(spectre::compute_spectral_gate(parameters, mx::zeros({1, 2, 4}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}

TEST_P(V1SpectralGate, should_reject_a_modrelu_bias_of_the_wrong_width) {
  spectre::SpectralGateParameters parameters = spectre::make_all_pass_gate_parameters(1, 4, 6, 8, 1, GetParam());
  parameters.modrelu_bias = mx::zeros({1, 3}, mx::float32, GetParam());  // F is 5
  EXPECT_THROW(spectre::compute_spectral_gate(parameters, mx::zeros({1, 2, 4}, mx::float32, GetParam()), GetParam()), std::invalid_argument);
}

TEST(V1SpectralGateConstruction, should_reject_invalid_all_pass_arguments) {
  EXPECT_THROW(spectre::make_all_pass_gate_parameters(0, 4, 6, 8, 1), std::invalid_argument);
  EXPECT_THROW(spectre::make_all_pass_gate_parameters(2, 0, 6, 8, 1), std::invalid_argument);
  EXPECT_THROW(spectre::make_all_pass_gate_parameters(2, 4, 0, 8, 1), std::invalid_argument);
  EXPECT_THROW(spectre::make_all_pass_gate_parameters(2, 4, 6, 1, 1), std::invalid_argument);
}
