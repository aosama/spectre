#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"

#include <bit>
#include <stdexcept>
#include <string>

namespace mixbench::log_linear_gated_deltanet {

int bit_length(int value) {
  if (value < 0) {
    throw std::invalid_argument("bit_length needs a non-negative value, got " + std::to_string(value));
  }
  return static_cast<int>(std::bit_width(static_cast<unsigned>(value)));
}

int lowest_set_bit(int value) {
  if (value <= 0) {
    throw std::invalid_argument("lowest_set_bit needs a positive value, got " + std::to_string(value));
  }
  return std::countr_zero(static_cast<unsigned>(value));
}

int fenwick_level(int query_position, int source_position) {
  if (source_position < 0 || source_position > query_position) {
    throw std::invalid_argument("a Fenwick level needs 0 <= source <= query, got source " +
                                std::to_string(source_position) + " and query " + std::to_string(query_position));
  }
  return bit_length(query_position ^ source_position);
}

int level_count_for_length(int token_count) {
  if (token_count < 1) {
    throw std::invalid_argument("a Fenwick level count needs at least one token");
  }
  return bit_length(token_count - 1) + 1;
}

bool is_power_of_two(int value) { return value > 0 && std::has_single_bit(static_cast<unsigned>(value)); }

int log2_of_power_of_two(int value) {
  if (!is_power_of_two(value)) {
    throw std::invalid_argument(std::to_string(value) + " is not a positive power of two");
  }
  return lowest_set_bit(value);
}

}  // namespace mixbench::log_linear_gated_deltanet
