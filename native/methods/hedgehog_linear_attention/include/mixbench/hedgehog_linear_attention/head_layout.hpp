#pragma once

#include <mlx/mlx.h>

namespace mixbench::hedgehog_linear_attention {

// (B, N, 3 * d_model) fused q|k|v projection -> three (B, H, N, d_model / H) arrays.
// The column order is GPT-2's c_attn: q, then k, then v.
struct SplitQueryKeyValue {
  mlx::core::array queries;
  mlx::core::array keys;
  mlx::core::array values;
};
SplitQueryKeyValue split_query_key_value(const mlx::core::array& fused_projection, int head_count,
                                         mlx::core::StreamOrDevice stream = {});

// (B, H, N, d) -> (B, N, H * d).
mlx::core::array merge_heads(const mlx::core::array& head_states, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::hedgehog_linear_attention
