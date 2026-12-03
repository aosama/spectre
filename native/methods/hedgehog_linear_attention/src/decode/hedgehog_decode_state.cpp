#include "mixbench/hedgehog_linear_attention/hedgehog_decode_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

const HedgehogHeadParameters& validated_parameters(const HedgehogHeadParameters& head_parameters, int window_size,
                                                   int sink_token_count, int batch_size, int head_width) {
  if (window_size < 1 || batch_size < 1 || head_width < 1) {
    throw std::invalid_argument("decoding needs a positive window, batch size and head width");
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("decoding needs a sink count >= 0");
  }
  const mx::Shape& feature_map_shape = head_parameters.query_feature_map_weight.shape();
  if (feature_map_shape.size() != 3 || feature_map_shape[1] != head_width || feature_map_shape[2] != head_width ||
      head_parameters.key_feature_map_weight.shape() != feature_map_shape ||
      head_parameters.window_gate_logit.shape() != mx::Shape{feature_map_shape[0]}) {
    throw std::invalid_argument("the decode parameters must be (H, d, d) feature maps and an (H) gate logit");
  }
  return head_parameters;
}

// (B, H, d) -> (B, H, 1, d): the one-token "sequence" the feature map and matmuls expect.
mx::array as_single_token(const mx::array& head_vector, mx::StreamOrDevice stream) {
  return mx::expand_dims(head_vector, 2, stream);
}

mx::array first_rows(const mx::array& head_states, int row_count, mx::StreamOrDevice stream) {
  return mx::slice(head_states, {0, 0, 0, 0},
                   {head_states.shape(0), head_states.shape(1), row_count, head_states.shape(3)}, stream);
}

}  // namespace

HedgehogDecodeState::HedgehogDecodeState(const HedgehogHeadParameters& head_parameters, int window_size,
                                         int sink_token_count, int batch_size, int head_width,
                                         mx::StreamOrDevice stream)
    : head_parameters_(validated_parameters(head_parameters, window_size, sink_token_count, batch_size, head_width)),
      window_size_(window_size),
      sink_token_count_(sink_token_count),
      batch_size_(batch_size),
      head_count_(head_parameters.window_gate_logit.shape(0)),
      head_width_(head_width),
      stream_(stream),
      key_ring_(mx::zeros({batch_size, head_count_, window_size, head_width}, mx::float32, stream)),
      value_ring_(mx::zeros({batch_size, head_count_, window_size, head_width}, mx::float32, stream)),
      linear_state_(mx::zeros({batch_size, head_count_, 2 * head_width, head_width}, mx::float32, stream)),
      linear_norm_(mx::zeros({batch_size, head_count_, 2 * head_width}, mx::float32, stream)),
      sink_keys_(mx::zeros({batch_size, head_count_, sink_token_count, head_width}, mx::float32, stream)),
      sink_values_(mx::zeros({batch_size, head_count_, sink_token_count, head_width}, mx::float32, stream)) {
  mx::eval(key_ring_, value_ring_, linear_state_, linear_norm_, sink_keys_, sink_values_);
}

// The key leaving the window is the one in slot n mod w: tokens n-w..n-1 occupy the
// ring, and token n is about to overwrite the oldest of them, token n - w.
void HedgehogDecodeState::evict_oldest_into_linear_state(int ring_slot) {
  const mx::Shape slot_start{0, 0, ring_slot, 0};
  const mx::Shape slot_stop{batch_size_, head_count_, ring_slot + 1, head_width_};
  const mx::array leaving_key = mx::slice(key_ring_, slot_start, slot_stop, stream_);
  const mx::array leaving_value = mx::slice(value_ring_, slot_start, slot_stop, stream_);
  const mx::array leaving_features =
      hedgehog_feature_map(leaving_key, head_parameters_.key_feature_map_weight, stream_);  // (B, H, 1, d_phi)
  const mx::array outer_product = mx::matmul(mx::swapaxes(leaving_features, -1, -2, stream_), leaving_value, stream_);
  linear_state_ = mx::add(linear_state_, outer_product, stream_);
  linear_norm_ = mx::add(linear_norm_, mx::squeeze(leaving_features, 2, stream_), stream_);
}

// Token n enters ring slot n mod w; the token it overwrites, n - w, joins the linear state unless it
// is a sink, which stays in the softmax set through its own copy below.
void HedgehogDecodeState::store_token(const mx::array& key, const mx::array& value) {
  const int ring_slot = tokens_seen_ % window_size_;
  const int leaving_token = tokens_seen_ - window_size_;
  if (leaving_token >= sink_token_count_) {
    evict_oldest_into_linear_state(ring_slot);
  }
  const mx::Shape slot_start{0, 0, ring_slot, 0};
  const mx::Shape slot_stop{batch_size_, head_count_, ring_slot + 1, head_width_};
  key_ring_ = mx::slice_update(key_ring_, as_single_token(key, stream_), slot_start, slot_stop, stream_);
  value_ring_ = mx::slice_update(value_ring_, as_single_token(value, stream_), slot_start, slot_stop, stream_);
  if (tokens_seen_ < sink_token_count_) {
    const mx::Shape sink_start{0, 0, tokens_seen_, 0};
    const mx::Shape sink_stop{batch_size_, head_count_, tokens_seen_ + 1, head_width_};
    sink_keys_ = mx::slice_update(sink_keys_, as_single_token(key, stream_), sink_start, sink_stop, stream_);
    sink_values_ = mx::slice_update(sink_values_, as_single_token(value, stream_), sink_start, sink_stop, stream_);
  }
  ++tokens_seen_;
}

mx::array HedgehogDecodeState::step(const mx::array& query, const mx::array& key, const mx::array& value) {
  const mx::Shape expected_shape{batch_size_, head_count_, head_width_};
  if (query.shape() != expected_shape || key.shape() != expected_shape || value.shape() != expected_shape) {
    throw std::invalid_argument("a decode step takes query, key and value of shape (B, H, head_width)");
  }
  // The same rule as the forward: gamma is used only once the linear set {s..n-w} is non-empty.
  const bool has_linear_keys = tokens_seen_ >= window_size_ + sink_token_count_;
  store_token(key, value);
  const mx::array query_row = as_single_token(query, stream_);
  const WindowSums window = window_sums(query_row);
  const mx::array query_features = hedgehog_feature_map(query_row, head_parameters_.query_feature_map_weight, stream_);
  const mx::array gamma = mx::reshape(mx::sigmoid(head_parameters_.window_gate_logit, stream_),
                                      {1, head_count_, 1, 1}, stream_);
  const mx::array window_gate = has_linear_keys ? gamma : mx::ones_like(gamma, stream_);
  const mx::array numerator = mx::add(mx::multiply(window_gate, window.numerator, stream_),
                                      mx::matmul(query_features, linear_state_, stream_), stream_);
  const mx::array denominator =
      mx::add(mx::multiply(window_gate, window.denominator, stream_),
              mx::matmul(query_features, mx::expand_dims(linear_norm_, -1, stream_), stream_), stream_);
  const mx::array output = mx::squeeze(mx::divide(numerator, denominator, stream_), 2, stream_);
  mx::eval(output, key_ring_, value_ring_, linear_state_, linear_norm_, sink_keys_, sink_values_);
  return output;
}

HedgehogDecodeState::WindowSums HedgehogDecodeState::window_sums(const mx::array& query_row) const {
  // Slots 0..min(n+1, w)-1 are filled, plus the sinks p <= n - w the ring has evicted. Softmax over a
  // set does not care about the order the ring stores it in, so no unrolling of the ring is needed.
  const int filled_slots = std::min(tokens_seen_, window_size_);
  const int evicted_sink_count = std::clamp(tokens_seen_ - window_size_, 0, sink_token_count_);
  mx::array window_keys = first_rows(key_ring_, filled_slots, stream_);
  mx::array window_values = first_rows(value_ring_, filled_slots, stream_);
  if (evicted_sink_count > 0) {
    window_keys = mx::concatenate({first_rows(sink_keys_, evicted_sink_count, stream_), window_keys}, 2, stream_);
    window_values = mx::concatenate({first_rows(sink_values_, evicted_sink_count, stream_), window_values}, 2, stream_);
  }
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(head_width_));
  const mx::array logits = mx::multiply(mx::matmul(query_row, mx::swapaxes(window_keys, -1, -2, stream_), stream_),
                                        mx::array(window_logit_scale), stream_);
  const mx::array weights =
      mx::exp(mx::subtract(logits, mx::max(logits, -1, /*keepdims=*/true, stream_), stream_), stream_);
  return WindowSums{mx::matmul(weights, window_values, stream_), mx::sum(weights, -1, true, stream_)};
}

}  // namespace mixbench::hedgehog_linear_attention
