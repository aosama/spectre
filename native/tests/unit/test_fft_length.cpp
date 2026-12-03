#include "mixbench/fft_length.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace {

TEST(FftLength, should_return_one_for_lengths_of_one_and_below) {
  EXPECT_EQ(mixbench::next_power_of_two(1), 1);
  EXPECT_EQ(mixbench::next_power_of_two(0), 1);
  EXPECT_EQ(mixbench::next_power_of_two(-5), 1);
}

TEST(FftLength, should_return_a_power_of_two_unchanged) {
  for (int exponent = 1; exponent <= 30; ++exponent) {
    EXPECT_EQ(mixbench::next_power_of_two(1 << exponent), 1 << exponent) << "2^" << exponent;
  }
}

TEST(FftLength, should_round_up_one_above_and_stay_one_below_a_power_of_two) {
  EXPECT_EQ(mixbench::next_power_of_two(3), 4);
  for (int exponent = 2; exponent <= 29; ++exponent) {
    const int power = 1 << exponent;
    EXPECT_EQ(mixbench::next_power_of_two(power + 1), 2 * power) << "2^" << exponent << " + 1";
    EXPECT_EQ(mixbench::next_power_of_two(power - 1), power) << "2^" << exponent << " - 1";
  }
}

TEST(FftLength, should_reject_a_length_whose_power_of_two_would_overflow_an_int) {
  EXPECT_THROW(mixbench::next_power_of_two((1 << 30) + 1), std::invalid_argument);
}

}  // namespace
