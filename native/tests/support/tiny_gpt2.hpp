#pragma once

// Synthetic Hugging Face GPT-2 tensors for unit tests. Small on purpose: a real
// GPT-2 forward is the fixture test, not these.
#include <cstdint>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench::testing {

struct TinyGpt2Shape {
  int vocabulary_size = 16;
  int context_length = 8;
  int d_model = 8;
  int layer_count = 1;
  int head_count = 2;
  int mlp_width = 16;
};

inline mx::array tiny_matrix(int rows, int columns, unsigned seed, const mx::Device& device) {
  return to_device_array(random_float_values(static_cast<std::size_t>(rows * columns), seed), {rows, columns}, device);
}

inline mx::array tiny_vector(int width, unsigned seed, const mx::Device& device) {
  return to_device_array(random_float_values(static_cast<std::size_t>(width), seed), {width}, device);
}

inline NamedParameters make_tiny_hugging_face_weights(const TinyGpt2Shape& shape, unsigned seed,
                                                      const mx::Device& device) {
  NamedParameters weights;
  weights.emplace("wte.weight", tiny_matrix(shape.vocabulary_size, shape.d_model, seed, device));
  weights.emplace("wpe.weight", tiny_matrix(shape.context_length, shape.d_model, seed + 1, device));
  weights.emplace("ln_f.weight", mx::ones({shape.d_model}, mx::float32));
  weights.emplace("ln_f.bias", mx::zeros({shape.d_model}, mx::float32));
  for (int layer_index = 0; layer_index < shape.layer_count; ++layer_index) {
    const std::string prefix = "h." + std::to_string(layer_index) + ".";
    const unsigned layer_seed = seed + 10U * static_cast<unsigned>(layer_index);
    weights.emplace(prefix + "ln_1.weight", mx::ones({shape.d_model}, mx::float32));
    weights.emplace(prefix + "ln_1.bias", mx::zeros({shape.d_model}, mx::float32));
    weights.emplace(prefix + "ln_2.weight", mx::ones({shape.d_model}, mx::float32));
    weights.emplace(prefix + "ln_2.bias", mx::zeros({shape.d_model}, mx::float32));
    weights.emplace(prefix + "attn.c_attn.weight",
                    tiny_matrix(shape.d_model, 3 * shape.d_model, layer_seed + 2, device));
    weights.emplace(prefix + "attn.c_attn.bias", tiny_vector(3 * shape.d_model, layer_seed + 3, device));
    weights.emplace(prefix + "attn.c_proj.weight", tiny_matrix(shape.d_model, shape.d_model, layer_seed + 4, device));
    weights.emplace(prefix + "attn.c_proj.bias", tiny_vector(shape.d_model, layer_seed + 5, device));
    weights.emplace(prefix + "attn.bias", mx::zeros({1, 1, 4, 4}, mx::float32));
    weights.emplace(prefix + "mlp.c_fc.weight", tiny_matrix(shape.d_model, shape.mlp_width, layer_seed + 6, device));
    weights.emplace(prefix + "mlp.c_fc.bias", tiny_vector(shape.mlp_width, layer_seed + 7, device));
    weights.emplace(prefix + "mlp.c_proj.weight", tiny_matrix(shape.mlp_width, shape.d_model, layer_seed + 8, device));
    weights.emplace(prefix + "mlp.c_proj.bias", tiny_vector(shape.d_model, layer_seed + 9, device));
  }
  return weights;
}

inline mx::array tiny_token_batch(int batch_size, int sequence_length, int vocabulary_size, unsigned seed,
                                  const mx::Device& device) {
  std::mt19937 generator(seed);
  std::uniform_int_distribution<int> token_id(0, vocabulary_size - 1);
  std::vector<int32_t> token_ids(static_cast<std::size_t>(batch_size * sequence_length));
  for (int32_t& token_id_value : token_ids) {
    token_id_value = static_cast<int32_t>(token_id(generator));
  }
  return mx::copy(mx::array(token_ids.begin(), {batch_size, sequence_length}, mx::int32), device);
}

}  // namespace mixbench::testing
