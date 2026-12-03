#pragma once

namespace mixbench {

// Smallest power of two >= minimum_length (1 for any minimum_length <= 1).
// The bench's default FFT lengths are sized with it: MLX's Metal FFT is fastest
// at powers of two and falls onto a slower Bluestein path otherwise (Issue #5,
// trap 13). A longer transform never changes a linear convolution that already
// fits, so callers ask only for the length their convolution needs. (Caracal's
// explicit-length overload accepts other lengths, but only for its tests.)
// Throws std::invalid_argument above 2^30, where the answer would not fit an int.
int next_power_of_two(int minimum_length);

}  // namespace mixbench
