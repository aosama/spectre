#include <gtest/gtest.h>

#include <stdexcept>

#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"
#include "mixbench/sliding_window_attention/sliding_window_settings.hpp"

namespace sliding_window = mixbench::sliding_window_attention;

TEST(SlidingWindowSettings, should_read_the_window_size) {
  EXPECT_EQ(sliding_window::parse_sliding_window_section("window_size: 128\n").window_size, 128);
}

TEST(SlidingWindowSettings, should_accept_the_smallest_window_of_one_token) {
  EXPECT_EQ(sliding_window::parse_sliding_window_section("window_size: 1\n").window_size, 1);
}

TEST(SlidingWindowSettings, should_reject_a_missing_window_size) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("{}"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_reject_a_non_positive_window_size) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: 0\n"), std::invalid_argument);
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: -64\n"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_reject_a_window_size_that_is_not_an_integer) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: wide\n"), std::invalid_argument);
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: [1, 2]\n"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_reject_an_unknown_key_so_a_typo_cannot_pick_a_default) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: 64\nwindow: 128\n"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_reject_a_section_that_is_not_a_mapping) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("128"), std::invalid_argument);
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: [unterminated"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_default_to_no_sinks_when_sink_tokens_is_absent) {
  EXPECT_EQ(sliding_window::parse_sliding_window_section("window_size: 64\n").sink_token_count, 0);
}

TEST(SlidingWindowSettings, should_read_sink_tokens_including_zero) {
  const sliding_window::SlidingWindowSettings settings =
      sliding_window::parse_sliding_window_section("window_size: 64\nsink_tokens: 4\n");
  EXPECT_EQ(settings.window_size, 64);
  EXPECT_EQ(settings.sink_token_count, 4);
  EXPECT_EQ(sliding_window::parse_sliding_window_section("window_size: 64\nsink_tokens: 0\n").sink_token_count, 0);
}

TEST(SlidingWindowSettings, should_reject_a_negative_or_non_integer_sink_count) {
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: 64\nsink_tokens: -1\n"), std::invalid_argument);
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: 64\nsink_tokens: four\n"), std::invalid_argument);
  EXPECT_THROW(sliding_window::parse_sliding_window_section("window_size: 64\nsink_tokens: 1.5\n"), std::invalid_argument);
}

TEST(SlidingWindowSettings, should_name_the_registered_mixer_sliding_window_and_require_its_section) {
  const auto mixer = sliding_window::make_sliding_window_mixer({{"sliding_window", "window_size: 4\n"}});
  EXPECT_EQ(mixer->name(), "sliding_window");
  EXPECT_THROW(sliding_window::make_sliding_window_mixer({}), std::invalid_argument);
  const auto sink_mixer = sliding_window::make_sliding_window_mixer({{"sliding_window", "window_size: 4\nsink_tokens: 2\n"}});
  EXPECT_EQ(dynamic_cast<const sliding_window::SlidingWindowAttentionMixer&>(*sink_mixer).settings().sink_token_count, 2);
}
