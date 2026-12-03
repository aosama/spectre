#include "mixbench/gated_deltanet/gated_delta_decode_state.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

int require_positive(int dimension, const char* dimension_name) {
  if (dimension < 1) {
    throw std::invalid_argument(std::string("gated_delta decoding needs a positive ") + dimension_name);
  }
  return dimension;
}

// (B, H) -> (B, H, 1, 1), to scale each head's matrix or row.
mx::array per_head_scalar(const mx::array& per_head, mx::StreamOrDevice stream) {
  return mx::expand_dims(per_head, {-1, -2}, stream);
}

}  // namespace

GatedDeltaDecodeState::GatedDeltaDecodeState(int batch_size, int head_count, int key_width, int value_width,
                                             mx::StreamOrDevice stream)
    : batch_size_(require_positive(batch_size, "batch size")),
      head_count_(require_positive(head_count, "head count")),
      key_width_(require_positive(key_width, "key width")),
      value_width_(require_positive(value_width, "value width")),
      stream_(stream),
      state_(mx::zeros({batch_size, head_count, key_width, value_width}, mx::float32, stream)) {
  mx::eval(state_);
}

void GatedDeltaDecodeState::require_token_shapes(const DecodeTokenInputs& token) const {
  const mx::Shape key_shape{batch_size_, head_count_, key_width_};
  const mx::Shape gate_shape{batch_size_, head_count_};
  if (token.query.shape() != key_shape || token.key.shape() != key_shape ||
      token.value.shape() != mx::Shape{batch_size_, head_count_, value_width_} ||
      token.log_decay.shape() != gate_shape || token.write_strength.shape() != gate_shape) {
    throw std::invalid_argument("a gated_delta decode step takes (B, H, d) query, key, value and (B, H) gates");
  }
  if (token.level_weights.has_value()) {
    throw std::invalid_argument("a gated_delta decode state has one level, so it takes no level weights");
  }
}

mx::array GatedDeltaDecodeState::step(const DecodeTokenInputs& token) {
  require_token_shapes(token);
  require_valid_gate_values(token.log_decay, token.write_strength);
  const mx::array decay = per_head_scalar(mx::exp(token.log_decay, stream_), stream_);
  const mx::array write_strength = per_head_scalar(token.write_strength, stream_);
  const mx::array key_row = mx::expand_dims(token.key, 2, stream_);  // (B, H, 1, d_k)
  // What the decayed state currently returns for this key, alpha h^T k, as a row (B, H, 1, d_v).
  const mx::array recalled_value = mx::multiply(decay, mx::matmul(key_row, state_, stream_), stream_);
  const mx::array correction = mx::multiply(
      write_strength, mx::subtract(mx::expand_dims(token.value, 2, stream_), recalled_value, stream_), stream_);
  state_ = mx::add(mx::multiply(decay, state_, stream_),
                   mx::matmul(mx::swapaxes(key_row, -1, -2, stream_), correction, stream_), stream_);
  const mx::array output = mx::squeeze(mx::matmul(mx::expand_dims(token.query, 2, stream_), state_, stream_), 2, stream_);
  mx::eval(output, state_);
  ++tokens_seen_;
  return output;
}

}  // namespace mixbench::gated_deltanet
