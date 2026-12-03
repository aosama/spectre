#include "mixbench/caracal/caracal_layer.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/affine.hpp"
#include "mixbench/caracal/blocked_causal_convolution.hpp"
#include "mixbench/caracal/direct_causal_convolution.hpp"
#include "mixbench/caracal/full_causal_convolution.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

// Same epsilon as GPT-2's own LayerNorms, so the inner norm sees the same scale of activations.
constexpr float kInnerNormEpsilon = 1e-5f;

void validate_forward_inputs(const CaracalLayerConfig& layer_config, const CaracalLayerParameters& parameters,
                             const mx::array& hidden_states) {
  validate_caracal_layer_config(layer_config);
  if (hidden_states.ndim() != 3 || hidden_states.shape(2) != layer_config.d_model) {
    throw std::invalid_argument("caracal expects hidden states of shape (B, n, d_model = " +
                                std::to_string(layer_config.d_model) + ")");
  }
  if (hidden_states.dtype() != mx::float32) {
    throw std::invalid_argument("caracal expects float32 hidden states");
  }
  if (parameters.gate_output_weight.shape() !=
      mx::Shape{layer_config.head_count, layer_config.head_width(), layer_config.head_width()}) {
    throw std::invalid_argument("gate_output_weight does not match the layer config");
  }
}

mx::array silu(const mx::array& activations, mx::StreamOrDevice stream) {
  return mx::multiply(activations, mx::sigmoid(activations, stream), stream);
}

// W_G2 applies one (head_width x head_width) block per head. Batching the heads
// as the leading matmul axis keeps this one op instead of a loop over heads.
mx::array block_diagonal_gate_projection(const mx::array& gate_hidden, const mx::array& gate_output_weight,
                                         const mx::array& gate_output_bias, mx::StreamOrDevice stream) {
  const int batch_size = gate_hidden.shape(0);
  const int sequence_length = gate_hidden.shape(1);
  const int head_count = gate_output_weight.shape(0);
  const int head_width = gate_output_weight.shape(1);
  const int token_count = batch_size * sequence_length;
  const mx::array token_major = mx::reshape(gate_hidden, {token_count, head_count, head_width}, stream);
  const mx::array head_major = mx::transpose(token_major, {1, 0, 2}, stream);
  const mx::array projected = mx::matmul(head_major, gate_output_weight, stream);  // (H, tokens, head_width)
  const mx::array back_to_tokens = mx::transpose(projected, {1, 0, 2}, stream);
  const mx::array gate_stream_without_bias = mx::reshape(back_to_tokens, {batch_size, sequence_length, head_count * head_width}, stream);
  return mx::add(gate_stream_without_bias, gate_output_bias, stream);
}

mx::array causal_mixing(CaracalConvolution convolution, const mx::array& value_stream, const mx::array& gate_stream,
                        mx::StreamOrDevice stream) {
  switch (convolution) {
    case CaracalConvolution::fft:
      return full_causal_convolution(value_stream, gate_stream, stream);
    case CaracalConvolution::direct:
      return direct_causal_convolution(value_stream, gate_stream, stream);
    case CaracalConvolution::blocked:
      break;
  }
  return blocked_causal_convolution(value_stream, gate_stream, stream);
}

}  // namespace

// Left-padding by (taps - 1) zeros is what makes the convolution causal: output
// t reads tokens t-2, t-1 and t, and the first two outputs see zeros for the
// positions before the sequence began.
mx::array causal_depthwise_convolution(const mx::array& hidden_states, const mx::array& tap_weights,
                                       mx::StreamOrDevice stream) {
  if (hidden_states.ndim() != 3 ||
      tap_weights.shape() != mx::Shape{hidden_states.shape(2), kPreConvolutionTapCount}) {
    throw std::invalid_argument("hidden states must be (B, n, d_model) and tap weights (d_model, 3)");
  }
  const int batch_size = hidden_states.shape(0);
  const int sequence_length = hidden_states.shape(1);
  const int d_model = hidden_states.shape(2);
  const mx::array zero_padded_history =
      mx::pad(hidden_states, {{0, 0}, {kPreConvolutionTapCount - 1, 0}, {0, 0}}, mx::array(0.0f), "constant", stream);
  // Three shifted slices times per-channel taps beat a generic convolution op:
  // the kernel is tiny and the slices let autodiff stay on plain elementwise ops.
  mx::array convolved = mx::zeros({batch_size, sequence_length, d_model}, mx::float32, stream);
  for (int tap_index = 0; tap_index < kPreConvolutionTapCount; ++tap_index) {
    const mx::array shifted = mx::slice(zero_padded_history, {0, tap_index, 0}, {batch_size, tap_index + sequence_length, d_model}, stream);
    const mx::array channel_taps = mx::slice(tap_weights, {0, tap_index}, {d_model, tap_index + 1}, stream);
    convolved = mx::add(convolved, mx::multiply(shifted, mx::reshape(channel_taps, {d_model}, stream), stream), stream);
  }
  return convolved;
}

mx::array caracal_layer_forward(const CaracalLayerConfig& layer_config, const CaracalLayerParameters& parameters,
                                const mx::array& hidden_states, mx::StreamOrDevice stream) {
  const mx::array mixed = caracal_mixed_channels(layer_config, parameters, hidden_states, stream);
  return affine(mixed, parameters.output_weight, parameters.output_bias, stream);
}

mx::array caracal_mixed_channels(const CaracalLayerConfig& layer_config, const CaracalLayerParameters& parameters,
                                 const mx::array& hidden_states, mx::StreamOrDevice stream) {
  validate_forward_inputs(layer_config, parameters, hidden_states);
  const mx::array convolved = causal_depthwise_convolution(hidden_states, parameters.pre_convolution_weight, stream);
  const mx::array normalized =
      mx::fast::layer_norm(convolved, parameters.inner_norm_weight, parameters.inner_norm_bias, kInnerNormEpsilon, stream);
  const mx::array value_stream = affine(normalized, parameters.value_weight, parameters.value_bias, stream);
  const mx::array gate_hidden = silu(mx::matmul(normalized, parameters.gate_input_weight, stream), stream);
  const mx::array gate_stream =
      block_diagonal_gate_projection(gate_hidden, parameters.gate_output_weight, parameters.gate_output_bias, stream);
  return causal_mixing(layer_config.convolution, value_stream, gate_stream, stream);
}

}  // namespace mixbench::caracal
