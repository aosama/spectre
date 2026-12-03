#include "mixbench/measured_layer.hpp"

namespace mx = mlx::core;

namespace mixbench {

mx::array scaled_normal(const mx::Shape& shape, float scale, std::uint64_t seed, mx::StreamOrDevice stream) {
  return mx::multiply(mx::random::normal(shape, mx::float32, 0.0f, 1.0f, mx::random::key(seed), stream),
                      mx::array(scale), stream);
}

NamedParameters measured_layer_parameters(const TokenMixer& mixer, const Gpt2Architecture& architecture,
                                          mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  // 1/d_model keeps the random projections' outputs O(1), like a trained block,
  // so no mixer sees saturated or vanishing activations in a timing run.
  const float projection_scale = 1.0f / static_cast<float>(d_model);
  NamedParameters parameters;
  parameters.emplace(block_parameter_name(kMeasuredLayerIndex, "mixer.qkv_weight"),
                     scaled_normal({d_model, 3 * d_model}, projection_scale, 1, stream));
  parameters.emplace(block_parameter_name(kMeasuredLayerIndex, "mixer.qkv_bias"),
                     mx::zeros({3 * d_model}, mx::float32, stream));
  parameters.emplace(block_parameter_name(kMeasuredLayerIndex, "mixer.output_weight"),
                     scaled_normal({d_model, d_model}, projection_scale, 2, stream));
  parameters.emplace(block_parameter_name(kMeasuredLayerIndex, "mixer.output_bias"),
                     mx::zeros({d_model}, mx::float32, stream));
  mixer.transplant_block(parameters, kMeasuredLayerIndex, architecture, stream);
  return parameters;
}

}  // namespace mixbench
