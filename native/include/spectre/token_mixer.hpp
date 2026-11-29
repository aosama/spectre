#pragma once

#include <mlx/mlx.h>

namespace spectre {

// Causal softmax attention, the GPT-2 mixer.
// query_key_value_* is the fused c_attn projection, (d_model, 3 * d_model) and (3 * d_model).
// When attention dropout is 0, this calls MLX's fused causal attention. Dropout on the
// attention weights has no fused op, so a positive rate uses the explicit mask.
// Residual dropout is applied to the mixer output, matching GPT-2's attn residual drop.
// Throws std::invalid_argument when the head count does not divide d_model.
mlx::core::array softmax_causal_attention(const mlx::core::array& query_key_value_weight,
                                          const mlx::core::array& query_key_value_bias,
                                          const mlx::core::array& output_weight,
                                          const mlx::core::array& output_bias,
                                          const mlx::core::array& normalized_hidden, int head_count,
                                          float attention_dropout_probability, bool is_training,
                                          mlx::core::StreamOrDevice stream = {});

}  // namespace spectre
