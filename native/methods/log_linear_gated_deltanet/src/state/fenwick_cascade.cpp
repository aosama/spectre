#include "mixbench/log_linear_gated_deltanet/fenwick_cascade.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

// Levels [first, last) of the stack, keeping the level axis.
mx::array level_range(const mx::array& stacked_levels, int first_level, int last_level, mx::StreamOrDevice stream) {
  mx::Shape starts(stacked_levels.ndim(), 0);
  mx::Shape stops = stacked_levels.shape();
  starts[2] = first_level;
  stops[2] = last_level;
  return mx::slice(stacked_levels, starts, stops, stream);
}

}  // namespace

mx::array cascade_levels(const mx::array& stacked_levels, int lowest_set_bit_of_step, mx::StreamOrDevice stream) {
  if (stacked_levels.ndim() < 3) {
    throw std::invalid_argument("cascade_levels expects (B, H, levels, ...) states");
  }
  const int level_slots = stacked_levels.shape(2);
  const int receiving_level = lowest_set_bit_of_step + 1;
  if (lowest_set_bit_of_step < 0 || receiving_level >= level_slots) {
    throw std::invalid_argument("a Fenwick cascade into level " + std::to_string(receiving_level) + " needs more than " +
                                std::to_string(level_slots) + " level slots");
  }
  mx::Shape emptied_shape = stacked_levels.shape();
  emptied_shape[2] = receiving_level;
  std::vector<mx::array> new_levels{
      mx::zeros(emptied_shape, stacked_levels.dtype(), stream),
      mx::sum(level_range(stacked_levels, 0, receiving_level + 1, stream), 2, /*keepdims=*/true, stream)};
  if (receiving_level + 1 < level_slots) {
    new_levels.push_back(level_range(stacked_levels, receiving_level + 1, level_slots, stream));
  }
  return mx::concatenate(new_levels, 2, stream);
}

}  // namespace mixbench::log_linear_gated_deltanet
