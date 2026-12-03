#include "mixbench/elapsed_time.hpp"

#include <gtest/gtest.h>

#include <chrono>

TEST(ElapsedTime, should_count_seconds_since_a_past_instant) {
  const auto ninety_seconds_ago = std::chrono::steady_clock::now() - std::chrono::seconds(90);
  const double elapsed_seconds = mixbench::seconds_since(ninety_seconds_ago);
  EXPECT_GE(elapsed_seconds, 90.0);
  EXPECT_LT(elapsed_seconds, 120.0) << "the call itself must not take half a minute";
}

TEST(ElapsedTime, should_be_near_zero_for_now_and_negative_for_a_future_instant) {
  EXPECT_GE(mixbench::seconds_since(std::chrono::steady_clock::now()), 0.0) << "the steady clock never goes back";
  const auto one_minute_ahead = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  EXPECT_LT(mixbench::seconds_since(one_minute_ahead), 0.0) << "a future start is reported, not clamped";
}
