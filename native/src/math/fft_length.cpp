#include "mixbench/fft_length.hpp"

#include <stdexcept>
#include <string>

namespace mixbench {

namespace {

// 2^30 is the largest power of two an int holds; doubling past it overflows
// (undefined behaviour) instead of terminating the search.
constexpr int kLargestIntPowerOfTwo = 1 << 30;

}  // namespace

int next_power_of_two(int minimum_length) {
  if (minimum_length > kLargestIntPowerOfTwo) {
    throw std::invalid_argument("no int power of two is >= " + std::to_string(minimum_length));
  }
  int candidate_length = 1;
  while (candidate_length < minimum_length) {
    candidate_length *= 2;
  }
  return candidate_length;
}

}  // namespace mixbench
