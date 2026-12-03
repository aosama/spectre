#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_settings.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace log_linear = mixbench::log_linear_gated_deltanet;

TEST(LogLinearGatedDeltaSettings, should_default_to_the_e2_gates_and_eleven_levels_for_gpt2_context) {
  const log_linear::LogLinearGatedDeltaSettings settings = log_linear::parse_log_linear_gated_delta_method_section("{}");
  EXPECT_EQ(settings.gated_delta.chunk_size, 64);
  EXPECT_DOUBLE_EQ(settings.gated_delta.longest_half_life_tokens, 1024.0);
  EXPECT_EQ(settings.max_sequence_length, 1024);
  EXPECT_EQ(log_linear::level_count(settings), 11);
}

TEST(LogLinearGatedDeltaSettings, should_read_every_key_including_a_quoted_length_from_the_scaling_template) {
  const log_linear::LogLinearGatedDeltaSettings settings = log_linear::parse_log_linear_gated_delta_method_section(
      "chunk_size: 16\nshortest_half_life_tokens: 8\nlongest_half_life_tokens: 512\ninitial_write_strength: 0.25\n"
      "initial_readout_scale: 2.0\nmax_sequence_length: \"65536\"\n");
  EXPECT_EQ(settings.gated_delta.chunk_size, 16);
  EXPECT_DOUBLE_EQ(settings.gated_delta.initial_write_strength, 0.25);
  EXPECT_EQ(settings.max_sequence_length, 65536);
  EXPECT_EQ(log_linear::level_count(settings), 17);
  EXPECT_EQ(log_linear::level_count(log_linear::parse_log_linear_gated_delta_method_section("max_sequence_length: 1\n")), 1);
}

TEST(LogLinearGatedDeltaSettings, should_reject_a_chunk_that_is_not_a_power_of_two_and_bad_keys_or_values) {
  for (const char* bad_section : {"chunk_size: 48\n", "chunk_size: 0\n", "max_sequence_length: 0\n",
                                  "max_sequence_length: long\n", "initial_write_strength: 1.0\n", "window: 3\n",
                                  "chunk_size: [1]\n", "- 1\n"}) {
    EXPECT_THROW(log_linear::parse_log_linear_gated_delta_method_section(bad_section), std::invalid_argument) << bad_section;
  }
  try {
    log_linear::parse_log_linear_gated_delta_method_section("initial_readout_scale: -1\n");
    FAIL() << "a negative readout scale must be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("log_linear_gated_delta"), std::string::npos) << error.what();
  }
}
