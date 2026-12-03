#include "mixbench/fft_length.hpp"

namespace mixbench {

int next_power_of_two(int minimum_length) {
  int candidate_length = 1;
  while (candidate_length < minimum_length) {
    candidate_length *= 2;
  }
  return candidate_length;
}

}  // namespace mixbench
