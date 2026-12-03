#pragma once

#include <vector>

// Plain C++ double-precision reference for sliding-window attention (#25, E0.3). No MLX: it must not
// share a code path with what it checks. It is deliberately the obvious form: for every query, score the
// keys inside 0 <= query - key < window one by one and softmax them, with no tiles and no mask tensor.
// The tiled kernel under test builds neither picture, so a tile-arithmetic mistake cannot cancel out.
namespace sliding_window_oracle {

// Row-major (batch, heads, tokens, head_width) tensors.
struct HeadShape {
  int batch_size = 1;
  int head_count = 1;
  int token_count = 1;
  int head_width = 1;
};

std::vector<double> windowed_attention(const HeadShape& shape, const std::vector<double>& queries,
                                       const std::vector<double>& keys, const std::vector<double>& values,
                                       int window_size);

// The whole mixer in doubles: fused c_attn projection (d_model, 3 * d_model), head split, windowed
// attention, head merge, output projection (d_model, d_model). hidden is (batch, tokens, d_model).
struct MixerShape {
  int batch_size = 1;
  int token_count = 1;
  int d_model = 1;
  int head_count = 1;
};

struct MixerWeights {
  std::vector<double> query_key_value_weight;
  std::vector<double> query_key_value_bias;
  std::vector<double> output_weight;
  std::vector<double> output_bias;
};

std::vector<double> windowed_mixer(const MixerShape& shape, const MixerWeights& weights,
                                   const std::vector<double>& hidden, int window_size);

}  // namespace sliding_window_oracle
