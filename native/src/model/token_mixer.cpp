#include "spectre/token_mixer.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "spectre/affine.hpp"
#include "spectre/dropout.hpp"

namespace mx = mlx::core;

namespace spectre {

namespace {

mx::array split_heads(const mx::array& projection, int head_count, mx::StreamOrDevice stream) {
  const int batch_size = projection.shape(0);
  const int sequence_length = projection.shape(1);
  const int width = projection.shape(2);
  const int head_width = width / head_count;
  const mx::array by_head = mx::reshape(projection, {batch_size, sequence_length, head_count, head_width}, stream);
  return mx::transpose(by_head, {0, 2, 1, 3}, stream);
}

mx::array merge_heads(const mx::array& head_states, mx::StreamOrDevice stream) {
  const int batch_size = head_states.shape(0);
  const int head_count = head_states.shape(1);
  const int sequence_length = head_states.shape(2);
  const int head_width = head_states.shape(3);
  const mx::array token_major = mx::transpose(head_states, {0, 2, 1, 3}, stream);
  return mx::reshape(token_major, {batch_size, sequence_length, head_count * head_width}, stream);
}

mx::array fused_causal_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                 float scale, mx::StreamOrDevice stream) {
  // window_size -1 is "no sliding window". The installed MLX puts that argument
  // before mask_mode; force_fused stays off so the CPU runs the reference kernel.
  return mx::fast::scaled_dot_product_attention(queries, keys, values, scale, /*window_size=*/-1, "causal",
                                                std::nullopt, std::nullopt, /*force_fused=*/false, stream);
}

mx::array manual_causal_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                  float scale, float attention_dropout_probability, bool is_training,
                                  mx::StreamOrDevice stream) {
  const int sequence_length = queries.shape(2);
  mx::array scores = mx::matmul(queries, mx::swapaxes(keys, -1, -2, stream), stream);
  scores = mx::multiply(scores, mx::array(scale), stream);
  const mx::array query_index = mx::reshape(mx::arange(sequence_length, stream), {sequence_length, 1});
  const mx::array key_index = mx::reshape(mx::arange(sequence_length, stream), {1, sequence_length});
  const mx::array can_attend = mx::greater_equal(query_index, key_index, stream);
  // finfo.min matches the MLX causal fallback. A hard -inf is a different softmax input.
  const float lowest = static_cast<float>(mx::finfo(scores.dtype()).min);
  scores = mx::where(can_attend, scores, mx::array(lowest), stream);
  mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream);
  weights = apply_dropout(weights, attention_dropout_probability, is_training, stream);
  return mx::matmul(weights, values, stream);
}

}  // namespace

mx::array softmax_causal_attention(const mx::array& query_key_value_weight, const mx::array& query_key_value_bias,
                                   const mx::array& output_weight, const mx::array& output_bias,
                                   const mx::array& normalized_hidden, int head_count,
                                   float attention_dropout_probability, bool is_training,
                                   mx::StreamOrDevice stream) {
  if (normalized_hidden.ndim() != 3) {
    throw std::invalid_argument("softmax attention expects normalized hidden states of rank 3");
  }
  const int d_model = normalized_hidden.shape(2);
  if (head_count < 1 || d_model % head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
  const mx::array query_key_value = affine(normalized_hidden, query_key_value_weight, query_key_value_bias, stream);
  const mx::array queries = split_heads(mx::slice(query_key_value, {0, 0, 0},
                                                  {query_key_value.shape(0), query_key_value.shape(1), d_model}, stream),
                                        head_count, stream);
  const mx::array keys = split_heads(
      mx::slice(query_key_value, {0, 0, d_model},
                {query_key_value.shape(0), query_key_value.shape(1), 2 * d_model}, stream),
      head_count, stream);
  const mx::array values = split_heads(
      mx::slice(query_key_value, {0, 0, 2 * d_model},
                {query_key_value.shape(0), query_key_value.shape(1), 3 * d_model}, stream),
      head_count, stream);
  const float scale = 1.0f / std::sqrt(static_cast<float>(d_model / head_count));
  const bool use_fused_attention = attention_dropout_probability == 0.0f;
  const mx::array mixed_heads = use_fused_attention
                                    ? fused_causal_attention(queries, keys, values, scale, stream)
                                    : manual_causal_attention(queries, keys, values, scale, attention_dropout_probability,
                                                              is_training, stream);
  return affine(merge_heads(mixed_heads, stream), output_weight, output_bias, stream);
}

}  // namespace spectre
