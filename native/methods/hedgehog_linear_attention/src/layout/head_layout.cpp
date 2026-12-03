#include "mixbench/hedgehog_linear_attention/head_layout.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

// Columns [begin, end) of the fused projection, split into heads and moved to (B, H, N, d).
mx::array head_columns(const mx::array& fused_projection, int column_begin, int column_end, int head_count,
                       mx::StreamOrDevice stream) {
  const int batch_size = fused_projection.shape(0);
  const int token_count = fused_projection.shape(1);
  const mx::array columns =
      mx::slice(fused_projection, {0, 0, column_begin}, {batch_size, token_count, column_end}, stream);
  const int head_width = (column_end - column_begin) / head_count;
  const mx::array by_head = mx::reshape(columns, {batch_size, token_count, head_count, head_width}, stream);
  return mx::transpose(by_head, {0, 2, 1, 3}, stream);
}

}  // namespace

SplitQueryKeyValue split_query_key_value(const mx::array& fused_projection, int head_count, mx::StreamOrDevice stream) {
  if (fused_projection.ndim() != 3 || head_count < 1 || fused_projection.shape(2) % 3 != 0 ||
      (fused_projection.shape(2) / 3) % head_count != 0) {
    throw std::invalid_argument("the fused projection must be (B, N, 3 * d_model) with head_count dividing d_model");
  }
  const int d_model = fused_projection.shape(2) / 3;
  return SplitQueryKeyValue{head_columns(fused_projection, 0, d_model, head_count, stream),
                            head_columns(fused_projection, d_model, 2 * d_model, head_count, stream),
                            head_columns(fused_projection, 2 * d_model, 3 * d_model, head_count, stream)};
}

mx::array merge_heads(const mx::array& head_states, mx::StreamOrDevice stream) {
  const mx::array token_major = mx::transpose(head_states, {0, 2, 1, 3}, stream);
  return mx::reshape(token_major,
                     {head_states.shape(0), head_states.shape(2), head_states.shape(1) * head_states.shape(3)}, stream);
}

}  // namespace mixbench::hedgehog_linear_attention
