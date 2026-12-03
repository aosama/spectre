#include "mixbench/hedgehog_linear_attention/hedgehog_decode_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

const HedgehogHeadParameters& validated_parameters(const HedgehogHeadParameters& head_parameters, int window_size,
                                                   int batch_size, int head_width) {
  if (window_size < 1 || batch_size < 1 || head_width < 1) {
    throw std::invalid_argument("decoding needs a positive window, batch size and head width");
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

}  // namespace

HedgehogDecodeState::HedgehogDecodeState(const HedgehogHeadParameters& head_parameters, int window_size,
                                         int batch_size, int head_width, mx::StreamOrDevice stream)
    : head_parameters_(validated_parameters(head_parameters, window_size, batch_size, head_width)),
      window_size_(window_size),
      batch_size_(batch_size),
      head_count_(head_parameters.window_gate_logit.shape(0)),
      head_width_(head_width),
      stream_(stream),
      key_ring_(mx::zeros({batch_size, head_count_, window_size, head_width}, mx::float32, stream)),
      value_ring_(mx::zeros({batch_size, head_count_, window_size, head_width}, mx::float32, stream)),
      linear_state_(mx::zeros({batch_size, head_count_, 2 * head_width, head_width}, mx::float32, stream)),
      linear_norm_(mx::zeros({batch_size, head_count_, 2 * head_width}, mx::float32, stream)) {
  mx::eval(key_ring_, value_ring_, linear_state_, linear_norm_);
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

mx::array HedgehogDecodeState::step(const mx::array& query, const mx::array& key, const mx::array& value) {
  const mx::Shape expected_shape{batch_size_, head_count_, head_width_};
  if (query.shape() != expected_shape || key.shape() != expected_shape || value.shape() != expected_shape) {
    throw std::invalid_argument("a decode step takes query, key and value of shape (B, H, head_width)");
  }
  const int ring_slot = tokens_seen_ % window_size_;
  const bool window_was_full = tokens_seen_ >= window_size_;
  if (window_was_full) {
    evict_oldest_into_linear_state(ring_slot);
  }
  const mx::Shape slot_start{0, 0, ring_slot, 0};
  const mx::Shape slot_stop{batch_size_, head_count_, ring_slot + 1, head_width_};
  key_ring_ = mx::slice_update(key_ring_, as_single_token(key, stream_), slot_start, slot_stop, stream_);
  value_ring_ = mx::slice_update(value_ring_, as_single_token(value, stream_), slot_start, slot_stop, stream_);
  ++tokens_seen_;
  const mx::array query_row = as_single_token(query, stream_);
  const WindowSums window = window_sums(query_row);
  const mx::array query_features = hedgehog_feature_map(query_row, head_parameters_.query_feature_map_weight, stream_);
  // The same rule as the forward: gamma is used only once the linear set is non-empty.
  const mx::array gamma = mx::reshape(mx::sigmoid(head_parameters_.window_gate_logit, stream_),
                                      {1, head_count_, 1, 1}, stream_);
  const mx::array window_gate = window_was_full ? gamma : mx::ones_like(gamma, stream_);
  const mx::array numerator = mx::add(mx::multiply(window_gate, window.numerator, stream_),
                                      mx::matmul(query_features, linear_state_, stream_), stream_);
  const mx::array denominator =
      mx::add(mx::multiply(window_gate, window.denominator, stream_),
              mx::matmul(query_features, mx::expand_dims(linear_norm_, -1, stream_), stream_), stream_);
  const mx::array output = mx::squeeze(mx::divide(numerator, denominator, stream_), 2, stream_);
  mx::eval(output, key_ring_, value_ring_, linear_state_, linear_norm_);
  return output;
}

HedgehogDecodeState::WindowSums HedgehogDecodeState::window_sums(const mx::array& query_row) const {
  // Slots 0..min(n+1, w)-1 are filled. Softmax over a set does not care about the order
  // the ring stores it in, so no unrolling of the ring is needed.
  const int filled_slots = std::min(tokens_seen_, window_size_);
  const mx::Shape filled_stop{batch_size_, head_count_, filled_slots, head_width_};
  const mx::array window_keys = mx::slice(key_ring_, {0, 0, 0, 0}, filled_stop, stream_);
  const mx::array window_values = mx::slice(value_ring_, {0, 0, 0, 0}, filled_stop, stream_);
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(head_width_));
  const mx::array logits = mx::multiply(mx::matmul(query_row, mx::swapaxes(window_keys, -1, -2, stream_), stream_),
                                        mx::array(window_logit_scale), stream_);
  const mx::array weights =
      mx::exp(mx::subtract(logits, mx::max(logits, -1, /*keepdims=*/true, stream_), stream_), stream_);
  return WindowSums{mx::matmul(weights, window_values, stream_), mx::sum(weights, -1, true, stream_)};
}

}  // namespace mixbench::hedgehog_linear_attention
