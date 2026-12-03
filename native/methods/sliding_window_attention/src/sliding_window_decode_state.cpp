#include "mixbench/sliding_window_attention/sliding_window_decode_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

int validated_window_size(int window_size, int sink_token_count, int batch_size, int head_count, int head_width) {
  if (window_size < 1 || sink_token_count < 0) {
    throw std::invalid_argument("decoding needs a window >= 1 and a sink count >= 0, got window " +
                                std::to_string(window_size) + " and " + std::to_string(sink_token_count) + " sinks");
  }
  if (batch_size < 1 || head_count < 1 || head_width < 1) {
    throw std::invalid_argument("decoding needs a positive batch size, head count and head width");
  }
  return window_size;
}

// (B, H, d) -> (B, H, 1, d): the one-token "sequence" the matmuls expect.
mx::array as_single_token(const mx::array& head_vector, mx::StreamOrDevice stream) {
  return mx::expand_dims(head_vector, 2, stream);
}

mx::array first_rows(const mx::array& head_states, int row_count, mx::StreamOrDevice stream) {
  return mx::slice(head_states, {0, 0, 0, 0},
                   {head_states.shape(0), head_states.shape(1), row_count, head_states.shape(3)}, stream);
}

}  // namespace

SlidingWindowDecodeState::SlidingWindowDecodeState(int window_size, int sink_token_count, int batch_size,
                                                   int head_count, int head_width, mx::StreamOrDevice stream)
    : window_size_(validated_window_size(window_size, sink_token_count, batch_size, head_count, head_width)),
      sink_token_count_(sink_token_count),
      batch_size_(batch_size),
      head_count_(head_count),
      head_width_(head_width),
      stream_(stream),
      key_ring_(mx::zeros({batch_size, head_count, window_size, head_width}, mx::float32, stream)),
      value_ring_(mx::zeros({batch_size, head_count, window_size, head_width}, mx::float32, stream)),
      sink_keys_(mx::zeros({batch_size, head_count, sink_token_count, head_width}, mx::float32, stream)),
      sink_values_(mx::zeros({batch_size, head_count, sink_token_count, head_width}, mx::float32, stream)) {
  mx::eval(key_ring_, value_ring_, sink_keys_, sink_values_);
}

// Every token enters the ring, which evicts token n - w; a token among the first s is also copied
// into the sink rows, where it outlives its eviction.
void SlidingWindowDecodeState::store_token(const mx::array& key, const mx::array& value) {
  const int ring_slot = tokens_seen_ % window_size_;
  const mx::Shape ring_start{0, 0, ring_slot, 0};
  const mx::Shape ring_stop{batch_size_, head_count_, ring_slot + 1, head_width_};
  key_ring_ = mx::slice_update(key_ring_, as_single_token(key, stream_), ring_start, ring_stop, stream_);
  value_ring_ = mx::slice_update(value_ring_, as_single_token(value, stream_), ring_start, ring_stop, stream_);
  if (tokens_seen_ < sink_token_count_) {
    const mx::Shape sink_start{0, 0, tokens_seen_, 0};
    const mx::Shape sink_stop{batch_size_, head_count_, tokens_seen_ + 1, head_width_};
    sink_keys_ = mx::slice_update(sink_keys_, as_single_token(key, stream_), sink_start, sink_stop, stream_);
    sink_values_ = mx::slice_update(sink_values_, as_single_token(value, stream_), sink_start, sink_stop, stream_);
  }
  ++tokens_seen_;
}

// Token n = tokens_seen - 1 reads the filled ring slots (tokens max(0, n - w + 1)..n) and the sinks
// p <= n - w that the ring has already evicted. Softmax over a set ignores the order the ring keeps
// it in, so the ring is never unrolled.
mx::array SlidingWindowDecodeState::attend(const mx::array& query_row) const {
  const int filled_slots = std::min(tokens_seen_, window_size_);
  const int evicted_sink_count = std::clamp(tokens_seen_ - window_size_, 0, sink_token_count_);
  mx::array visible_keys = first_rows(key_ring_, filled_slots, stream_);
  mx::array visible_values = first_rows(value_ring_, filled_slots, stream_);
  if (evicted_sink_count > 0) {
    visible_keys = mx::concatenate({first_rows(sink_keys_, evicted_sink_count, stream_), visible_keys}, 2, stream_);
    visible_values =
        mx::concatenate({first_rows(sink_values_, evicted_sink_count, stream_), visible_values}, 2, stream_);
  }
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(head_width_));
  const mx::array scores = mx::multiply(mx::matmul(query_row, mx::swapaxes(visible_keys, -1, -2, stream_), stream_),
                                        mx::array(score_scaling_factor), stream_);
  const mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream_);
  return mx::matmul(weights, visible_values, stream_);
}

mx::array SlidingWindowDecodeState::step(const mx::array& query, const mx::array& key, const mx::array& value) {
  const mx::Shape expected_shape{batch_size_, head_count_, head_width_};
  if (query.shape() != expected_shape || key.shape() != expected_shape || value.shape() != expected_shape) {
    throw std::invalid_argument("a decode step takes query, key and value of shape (B, H, head_width)");
  }
  store_token(key, value);
  const mx::array output = mx::squeeze(attend(as_single_token(query, stream_)), 2, stream_);
  mx::eval(output, key_ring_, value_ring_, sink_keys_, sink_values_);
  return output;
}

}  // namespace mixbench::sliding_window_attention
