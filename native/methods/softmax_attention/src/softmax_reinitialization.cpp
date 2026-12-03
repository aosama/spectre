#include "mixbench/softmax_attention/softmax_reinitialization.hpp"

#include <cstdint>

namespace mx = mlx::core;

namespace mixbench::softmax_attention {

namespace {

// One distinct 64-bit key per (seed, layer, tensor): seed in the high half so changing the
// seed never collides with a neighbouring layer's tensor.
mx::array tensor_key(unsigned seed, int layer_index, int tensor_slot) {
  const std::uint64_t layer_and_tensor = static_cast<std::uint64_t>(layer_index) * 4U + static_cast<unsigned>(tensor_slot);
  return mx::random::key((static_cast<std::uint64_t>(seed) << 32U) | layer_and_tensor);
}

mx::array random_projection(const mx::Shape& shape, unsigned seed, int layer_index, int tensor_slot,
                            mx::StreamOrDevice stream) {
  return mx::random::normal(shape, mx::float32, 0.0f, kReinitializedProjectionStandardDeviation,
                            tensor_key(seed, layer_index, tensor_slot), stream);
}

// insert_or_assign: array has no default constructor and std::map::operator[] would need one.
void replace_block_tensor(NamedParameters& parameters, int layer_index, const char* leaf_name,
                          const mx::array& replacement) {
  parameters.insert_or_assign(block_parameter_name(layer_index, leaf_name), replacement);
}

}  // namespace

void reinitialize_attention_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                  unsigned seed, mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  replace_block_tensor(parameters, layer_index, "mixer.qkv_weight",
                       random_projection({d_model, 3 * d_model}, seed, layer_index, 0, stream));
  replace_block_tensor(parameters, layer_index, "mixer.qkv_bias", mx::zeros({3 * d_model}, mx::float32, stream));
  replace_block_tensor(parameters, layer_index, "mixer.output_weight",
                       random_projection({d_model, d_model}, seed, layer_index, 1, stream));
  replace_block_tensor(parameters, layer_index, "mixer.output_bias", mx::zeros({d_model}, mx::float32, stream));
}

}  // namespace mixbench::softmax_attention
