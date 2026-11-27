#include "spectre/v1_spectral_gate.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "spectre/modrelu.hpp"

namespace mx = mlx::core;

namespace spectre {

namespace {

// Biased variance and epsilon 1e-5, as torch.nn.LayerNorm (trap 10).
constexpr float kLayerNormEpsilon = 1e-5f;

void require_shape(const mx::array& tensor, const mx::Shape& expected_shape, const char* tensor_name) {
  if (tensor.shape() != expected_shape) {
    throw std::invalid_argument(std::string(tensor_name) + " has an unexpected shape");
  }
}

void validate_gate_inputs(const SpectralGateParameters& parameters, const mx::array& pooled_queries) {
  if (pooled_queries.ndim() != 3) {
    throw std::invalid_argument("pooled_queries must be (H, M, d)");
  }
  const int head_count = pooled_queries.shape(0);
  const int d_head = pooled_queries.shape(2);
  if (parameters.output_weight.ndim() != 3 || parameters.hidden_weight.ndim() != 3) {
    throw std::invalid_argument("gate weights must carry a leading head axis");
  }
  const int hidden_width = parameters.hidden_weight.shape(2);
  const int output_width = parameters.output_weight.shape(2);
  if (output_width % 2 != 0 || output_width < 4) {
    throw std::invalid_argument("output_weight must have 2F columns with F >= 2, got " +
                                std::to_string(output_width));
  }
  const int bin_count = output_width / 2;
  require_shape(parameters.layer_norm_weight, {head_count, d_head}, "layer_norm_weight");
  require_shape(parameters.layer_norm_bias, {head_count, d_head}, "layer_norm_bias");
  require_shape(parameters.hidden_weight, {head_count, d_head, hidden_width}, "hidden_weight");
  require_shape(parameters.hidden_bias, {head_count, hidden_width}, "hidden_bias");
  require_shape(parameters.output_weight, {head_count, hidden_width, output_width}, "output_weight");
  require_shape(parameters.output_bias, {head_count, output_width}, "output_bias");
  require_shape(parameters.modrelu_bias, {head_count, bin_count}, "modrelu_bias");
}

// (H, M, d) -> (H, M, d), normalized over the feature axis with per-head scale and shift.
mx::array layer_norm_per_head(const SpectralGateParameters& parameters, const mx::array& queries,
                              mx::StreamOrDevice stream) {
  const mx::array mean = mx::mean(queries, -1, true, stream);
  const mx::array centered = mx::subtract(queries, mean, stream);
  const mx::array variance = mx::mean(mx::square(centered, stream), -1, true, stream);
  const mx::array normalized =
      mx::multiply(centered, mx::rsqrt(mx::add(variance, mx::array(kLayerNormEpsilon), stream), stream),
                   stream);
  const mx::array scale = mx::expand_dims(parameters.layer_norm_weight, 1, stream);
  const mx::array shift = mx::expand_dims(parameters.layer_norm_bias, 1, stream);
  return mx::add(mx::multiply(normalized, scale, stream), shift, stream);
}

mx::array head_linear(const mx::array& activations, const mx::array& weight, const mx::array& bias,
                      mx::StreamOrDevice stream) {
  return mx::add(mx::matmul(activations, weight, stream), mx::expand_dims(bias, 1, stream), stream);
}

mx::array uniform_fan_in(const mx::Shape& shape, int fan_in, unsigned seed, mx::StreamOrDevice stream) {
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  return mx::random::uniform(-bound, bound, shape, mx::float32, mx::random::key(seed), stream);
}

}  // namespace

mx::array gelu_tanh(const mx::array& activations, mx::StreamOrDevice stream) {
  const float sqrt_two_over_pi = std::sqrt(2.0f / static_cast<float>(M_PI));
  const mx::array cubed = mx::multiply(activations, mx::square(activations, stream), stream);
  const mx::array inner = mx::multiply(
      mx::array(sqrt_two_over_pi),
      mx::add(activations, mx::multiply(mx::array(0.044715f), cubed, stream), stream), stream);
  const mx::array half_activations = mx::multiply(mx::array(0.5f), activations, stream);
  return mx::multiply(half_activations, mx::add(mx::array(1.0f), mx::tanh(inner, stream), stream), stream);
}

SpectralGateParameters make_all_pass_gate_parameters(int head_count, int d_head, int gate_hidden_width,
                                                     int n_fft, unsigned seed, mx::StreamOrDevice stream) {
  if (head_count < 1 || d_head < 1 || gate_hidden_width < 1 || n_fft < 2) {
    throw std::invalid_argument("head_count, d_head and gate_hidden_width must be >= 1 and n_fft >= 2");
  }
  const int bin_count = n_fft / 2 + 1;
  const int output_width = 2 * bin_count;
  // Real parts at even indices are 1, imaginary parts at odd indices are 0 (trap 6).
  std::vector<float> all_pass_bias(output_width, 0.0f);
  for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
    all_pass_bias[2 * bin_index] = 1.0f;
  }
  const mx::array bias_row(all_pass_bias.begin(), mx::Shape{1, output_width}, mx::float32);
  return SpectralGateParameters{
      mx::ones({head_count, d_head}, mx::float32, stream),
      mx::zeros({head_count, d_head}, mx::float32, stream),
      uniform_fan_in({head_count, d_head, gate_hidden_width}, d_head, seed, stream),
      uniform_fan_in({head_count, gate_hidden_width}, d_head, seed + 1, stream),
      mx::zeros({head_count, gate_hidden_width, output_width}, mx::float32, stream),
      mx::broadcast_to(bias_row, {head_count, output_width}, stream),
      mx::zeros({head_count, bin_count}, mx::float32, stream),
  };
}

mx::array compute_gate_logits(const SpectralGateParameters& parameters, const mx::array& pooled_queries,
                              mx::StreamOrDevice stream) {
  validate_gate_inputs(parameters, pooled_queries);
  const mx::array normalized = layer_norm_per_head(parameters, pooled_queries, stream);
  const mx::array hidden_activations =
      gelu_tanh(head_linear(normalized, parameters.hidden_weight, parameters.hidden_bias, stream), stream);
  return head_linear(hidden_activations, parameters.output_weight, parameters.output_bias, stream);
}

mx::array compute_spectral_gate(const SpectralGateParameters& parameters, const mx::array& pooled_queries,
                                mx::StreamOrDevice stream) {
  const mx::array gate_logits = compute_gate_logits(parameters, pooled_queries, stream);  // (H, M, 2F)
  const int head_count = gate_logits.shape(0);
  const int row_count = gate_logits.shape(1);
  const int output_width = gate_logits.shape(2);
  const mx::array real_part =
      mx::slice(gate_logits, {0, 0, 0}, {head_count, row_count, output_width}, {1, 1, 2}, stream);
  const mx::array imaginary_part =
      mx::slice(gate_logits, {0, 0, 1}, {head_count, row_count, output_width}, {1, 1, 2}, stream);
  const mx::array magnitude_bias = mx::expand_dims(parameters.modrelu_bias, 1, stream);
  const ComplexParts gate = modrelu_parts(real_part, imaginary_part, magnitude_bias, stream);
  return make_complex(gate.real, gate.imaginary, stream);
}

}  // namespace spectre
