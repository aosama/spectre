#include "mixbench/caracal/caracal_parameters.hpp"

#include <vector>

#include "mixbench/parameter_initializers.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

// Taps are stored oldest first, so the last tap multiplies the current token.
// Identity start: the layer's first act is to leave its input unchanged.
mx::array identity_pre_convolution(int d_model, mx::StreamOrDevice stream) {
  std::vector<float> taps(static_cast<std::size_t>(d_model) * kPreConvolutionTapCount, 0.0f);
  for (int channel = 0; channel < d_model; ++channel) {
    taps[static_cast<std::size_t>(channel) * kPreConvolutionTapCount + (kPreConvolutionTapCount - 1)] = 1.0f;
  }
  return mx::copy(mx::array(taps.begin(), mx::Shape{d_model, kPreConvolutionTapCount}, mx::float32), stream);
}

mx::array small_normal(const mx::Shape& shape, float stddev, unsigned seed, mx::StreamOrDevice stream) {
  return mx::random::normal(shape, mx::float32, /*loc=*/0.0f, stddev, mx::random::key(seed), stream);
}

const mx::array& find_layer_tensor(const NamedParameters& named_parameters, const std::string& prefix, const char* name,
                      const mx::Shape& expected_shape) {
  return require_parameter(named_parameters, prefixed_name(prefix, name), expected_shape);
}

}  // namespace

NamedParameters to_named_parameters(const CaracalLayerParameters& parameters) {
  return {
      {"pre_convolution_weight", parameters.pre_convolution_weight},
      {"inner_norm_weight", parameters.inner_norm_weight},
      {"inner_norm_bias", parameters.inner_norm_bias},
      {"value_weight", parameters.value_weight},
      {"value_bias", parameters.value_bias},
      {"gate_input_weight", parameters.gate_input_weight},
      {"gate_output_weight", parameters.gate_output_weight},
      {"gate_output_bias", parameters.gate_output_bias},
      {"output_weight", parameters.output_weight},
      {"output_bias", parameters.output_bias},
  };
}

CaracalLayerParameters caracal_layer_parameters_from_named(const NamedParameters& named_parameters,
                                                           const std::string& prefix,
                                                           const CaracalLayerConfig& layer_config) {
  validate_caracal_layer_config(layer_config);
  const int d_model = layer_config.d_model;
  const int head_count = layer_config.head_count;
  const int head_width = layer_config.head_width();
  return CaracalLayerParameters{
      find_layer_tensor(named_parameters, prefix, "pre_convolution_weight", {d_model, kPreConvolutionTapCount}),
      find_layer_tensor(named_parameters, prefix, "inner_norm_weight", {d_model}),
      find_layer_tensor(named_parameters, prefix, "inner_norm_bias", {d_model}),
      find_layer_tensor(named_parameters, prefix, "value_weight", {d_model, d_model}),
      find_layer_tensor(named_parameters, prefix, "value_bias", {d_model}),
      find_layer_tensor(named_parameters, prefix, "gate_input_weight", {d_model, d_model}),
      find_layer_tensor(named_parameters, prefix, "gate_output_weight", {head_count, head_width, head_width}),
      find_layer_tensor(named_parameters, prefix, "gate_output_bias", {d_model}),
      find_layer_tensor(named_parameters, prefix, "output_weight", {d_model, d_model}),
      find_layer_tensor(named_parameters, prefix, "output_bias", {d_model}),
  };
}

CaracalLayerParameters make_caracal_layer_parameters(const CaracalLayerConfig& layer_config, unsigned seed,
                                                     mx::StreamOrDevice stream) {
  validate_caracal_layer_config(layer_config);
  const int d_model = layer_config.d_model;
  const int head_width = layer_config.head_width();
  const float stddev = layer_config.gate_init_stddev;
  return CaracalLayerParameters{
      identity_pre_convolution(d_model, stream),
      mx::ones({d_model}, mx::float32, stream),
      mx::zeros({d_model}, mx::float32, stream),
      fan_in_uniform({d_model, d_model}, d_model, seed, stream),
      mx::zeros({d_model}, mx::float32, stream),
      small_normal({d_model, d_model}, stddev, seed + 1000U, stream),
      small_normal({layer_config.head_count, head_width, head_width}, stddev, seed + 2000U, stream),
      mx::zeros({d_model}, mx::float32, stream),
      fan_in_uniform({d_model, d_model}, d_model, seed + 3000U, stream),
      mx::zeros({d_model}, mx::float32, stream),
  };
}

}  // namespace mixbench::caracal
